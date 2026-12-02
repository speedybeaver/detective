"""Text preprocessing and paragraph/chunk splitting for AI detection."""

from __future__ import annotations

import re
from dataclasses import dataclass

from tokenizers import Tokenizer

from detective.config import MAX_SEQ_LENGTH
from detective.formats import FormatSpec, extract_prose

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class TextChunk:
    """A scored unit of text (paragraph or sub-chunk of a long paragraph)."""

    index: int
    text: str
    token_count: int
    word_count: int
    start_line: int
    end_line: int


def _split_paragraphs_with_lines(text: str) -> list[tuple[str, int, int]]:
    """Split text into non-empty paragraphs along with 1-based (start_line, end_line)."""
    lines = text.splitlines()
    paragraphs: list[tuple[str, int, int]] = []
    buf: list[str] = []
    start_line = 1

    for idx, line in enumerate(lines, start=1):
        if line.strip():
            if not buf:
                start_line = idx
            buf.append(line.strip())
        else:
            if buf:
                paragraphs.append((" ".join(buf), start_line, idx - 1))
                buf = []

    if buf:
        paragraphs.append((" ".join(buf), start_line, len(lines)))

    return paragraphs


def _split_oversized_text(
    text: str,
    tokenizer: Tokenizer,
    max_tokens: int,
    start_line: int,
    end_line: int,
) -> list[tuple[str, int, int, int]]:
    """Split a paragraph exceeding max_tokens along sentence boundaries."""
    budget = max_tokens - 2
    sentences = _SENTENCE_SPLIT_RE.split(text)

    chunks: list[tuple[str, int, int, int]] = []
    current_sents: list[str] = []

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        candidate = " ".join(current_sents + [sent]) if current_sents else sent
        tok_len = len(tokenizer.encode(candidate, add_special_tokens=False).ids)
        if tok_len <= budget:
            current_sents.append(sent)
        else:
            if current_sents:
                joined = " ".join(current_sents)
                joined_len = len(tokenizer.encode(joined, add_special_tokens=True).ids)
                chunks.append((joined, joined_len, start_line, end_line))
                current_sents = [sent]
            else:
                enc = tokenizer.encode(sent, add_special_tokens=False)
                for offset in range(0, len(enc.ids), budget):
                    sub_ids = enc.ids[offset : offset + budget]
                    sub_text = tokenizer.decode(sub_ids).strip()
                    if sub_text:
                        chunks.append((sub_text, len(sub_ids) + 2, start_line, end_line))
                current_sents = []

    if current_sents:
        joined = " ".join(current_sents)
        joined_len = len(tokenizer.encode(joined, add_special_tokens=True).ids)
        chunks.append((joined, joined_len, start_line, end_line))

    return chunks


def build_chunks(
    text: str,
    tokenizer: Tokenizer,
    *,
    max_tokens: int = MAX_SEQ_LENGTH,
    fmt: FormatSpec | None = None,
    min_words: int = 8,
) -> list[TextChunk]:
    """Split input text into paragraph-aligned chunks within max_tokens."""
    processed = extract_prose(text, fmt)
    raw_paragraphs = _split_paragraphs_with_lines(processed)

    chunks: list[TextChunk] = []
    for para_text, start_line, end_line in raw_paragraphs:
        words = para_text.split()
        if len(words) < min_words:
            continue

        tok_len = len(tokenizer.encode(para_text, add_special_tokens=True).ids)
        if tok_len <= max_tokens:
            chunks.append(
                TextChunk(
                    index=len(chunks) + 1,
                    text=para_text,
                    token_count=tok_len,
                    word_count=len(words),
                    start_line=start_line,
                    end_line=end_line,
                )
            )
        else:
            for sub_text, sub_toks, s_line, e_line in _split_oversized_text(
                para_text, tokenizer, max_tokens, start_line, end_line
            ):
                chunks.append(
                    TextChunk(
                        index=len(chunks) + 1,
                        text=sub_text,
                        token_count=sub_toks,
                        word_count=len(sub_text.split()),
                        start_line=s_line,
                        end_line=e_line,
                    )
                )

    return chunks


def build_document_windows(
    text: str,
    tokenizer: Tokenizer,
    *,
    max_tokens: int = MAX_SEQ_LENGTH,
    fmt: FormatSpec | None = None,
) -> list[str]:
    """Build full-document windows (single window if <= max_tokens, else packed paragraph windows)."""
    processed = extract_prose(text, fmt)
    stripped = processed.strip()
    if not stripped:
        return []

    tok_len = len(tokenizer.encode(stripped, add_special_tokens=True).ids)
    if tok_len <= max_tokens:
        return [stripped]

    chunks = build_chunks(
        text,
        tokenizer,
        max_tokens=max_tokens,
        fmt=fmt,
        min_words=1,
    )
    windows: list[str] = []
    buf: list[str] = []
    for chunk in chunks:
        candidate = "\n\n".join(buf + [chunk.text]) if buf else chunk.text
        if len(tokenizer.encode(candidate, add_special_tokens=True).ids) <= max_tokens:
            buf.append(chunk.text)
        else:
            if buf:
                windows.append("\n\n".join(buf))
            buf = [chunk.text]
    if buf:
        windows.append("\n\n".join(buf))
    return windows
