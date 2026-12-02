"""Lightweight ONNX Runtime inference engine for desklib/ai-text-detector-v1.01."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from detective.chunker import TextChunk, build_chunks, build_document_windows
from detective.config import (
    DEFAULT_THRESHOLD,
    MAX_SEQ_LENGTH,
    get_cache_dir,
    get_model_path,
    get_tokenizer_path,
)
from detective.formats import FormatSpec, extract_prose


@dataclass(frozen=True)
class ChunkScore:
    chunk: TextChunk
    probability: float
    is_ai: bool


@dataclass(frozen=True)
class DocumentReport:
    overall_probability: float
    is_ai: bool
    threshold: float
    total_words: int
    total_tokens: int
    window_count: int
    chunks: list[ChunkScore]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class AIDetector:
    """ONNX Runtime wrapper for desklib/ai-text-detector-v1.01."""

    def __init__(
        self,
        variant: str = "int8",
        cache_dir: Path | None = None,
        threads: int | None = None,
    ) -> None:
        self.cache_dir = cache_dir or get_cache_dir()
        self.variant = variant
        self.model_path = get_model_path(variant, self.cache_dir)
        self.tokenizer_path = get_tokenizer_path(self.cache_dir)

        if not self.model_path.exists() or not self.tokenizer_path.exists():
            raise FileNotFoundError(
                f"Model artifacts not found in {self.cache_dir}.\n"
                f"Run one-time export first:\n"
                f"  detective --export"
            )

        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.tokenizer.enable_truncation(max_length=MAX_SEQ_LENGTH)
        self.tokenizer.no_padding()

        ort.set_default_logger_severity(3)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads is not None and threads > 0:
            sess_opts.intra_op_num_threads = threads

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def score_text(self, text: str) -> float:
        """Return AI probability in [0, 1] for a single text sequence (<= 768 tokens)."""
        enc = self.tokenizer.encode(text)
        input_ids = np.array([enc.ids], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask], dtype=np.int64)
        logits = self.session.run(
            ["logits"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0]
        return float(_sigmoid(logits).squeeze())

    def analyze(
        self,
        text: str,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        fmt: FormatSpec | None = None,
        include_paragraphs: bool = True,
        min_paragraph_words: int = 8,
    ) -> DocumentReport:
        """Analyze a full document and optionally score each paragraph/chunk."""
        windows = build_document_windows(
            text,
            self.tokenizer,
            max_tokens=MAX_SEQ_LENGTH,
            fmt=fmt,
        )
        if not windows:
            return DocumentReport(
                overall_probability=0.0,
                is_ai=False,
                threshold=threshold,
                total_words=0,
                total_tokens=0,
                window_count=0,
                chunks=[],
            )

        # Length-weighted average across full-document windows
        window_probs: list[float] = []
        window_weights: list[int] = []
        total_tokens = 0
        for win in windows:
            tok_len = len(self.tokenizer.encode(win, add_special_tokens=True).ids)
            total_tokens += tok_len
            window_probs.append(self.score_text(win))
            window_weights.append(max(tok_len, 1))

        overall_prob = float(np.average(window_probs, weights=window_weights))

        chunk_scores: list[ChunkScore] = []
        if include_paragraphs:
            chunks = build_chunks(
                text,
                self.tokenizer,
                max_tokens=MAX_SEQ_LENGTH,
                fmt=fmt,
                min_words=min_paragraph_words,
            )
            # If there is only 1 chunk and 1 window, reuse the overall score to avoid duplicate inference
            if len(chunks) == 1 and len(windows) == 1:
                chunk_scores.append(
                    ChunkScore(
                        chunk=chunks[0],
                        probability=overall_prob,
                        is_ai=overall_prob >= threshold,
                    )
                )
            else:
                for chunk in chunks:
                    prob = self.score_text(chunk.text)
                    chunk_scores.append(
                        ChunkScore(
                            chunk=chunk,
                            probability=prob,
                            is_ai=prob >= threshold,
                        )
                    )

        prose_words = len(extract_prose(text, fmt).split())
        return DocumentReport(
            overall_probability=overall_prob,
            is_ai=overall_prob >= threshold,
            threshold=threshold,
            total_words=prose_words,
            total_tokens=total_tokens,
            window_count=len(windows),
            chunks=chunk_scores,
        )
