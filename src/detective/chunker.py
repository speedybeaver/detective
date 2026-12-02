"""Text preprocessing and paragraph/chunk splitting for AI detection."""

from __future__ import annotations

import re
from dataclasses import dataclass

from tokenizers import Tokenizer

from detective.config import MAX_SEQ_LENGTH

# Matches fenced code blocks so we don't score raw code as prose by default
_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_)(.*?)\1")
_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?", re.MULTILINE)
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+", re.MULTILINE)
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


def strip_markdown(text: str) -> str:
    """Strip common Markdown formatting while keeping readable prose and original line numbers."""
    cleaned = _FENCED_CODE_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    cleaned = _IMAGE_RE.sub(r"\1", cleaned)
    cleaned = _LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BLOCKQUOTE_RE.sub("", cleaned)
    cleaned = _LIST_MARKER_RE.sub("", cleaned)
    cleaned = _EMPHASIS_RE.sub(r"\2", cleaned)
    return cleaned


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
    # Reserve 2 tokens for [CLS] and [SEP]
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
                # Single sentence longer than budget — hard-truncate on tokens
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
    clean_markdown: bool = False,
    min_words: int = 8,
) -> list[TextChunk]:
    """Split input text into paragraph-aligned chunks within max_tokens."""
    processed = strip_markdown(text) if clean_markdown else text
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
    clean_markdown: bool = False,
) -> list[str]:
    """Build full-document windows (single window if <= max_tokens, else packed paragraph windows)."""
    processed = strip_markdown(text) if clean_markdown else text
    stripped = processed.strip()
    if not stripped:
        return []

    tok_len = len(tokenizer.encode(stripped, add_special_tokens=True).ids)
    if tok_len <= max_tokens:
        return [stripped]

    # Pack paragraphs greedily into <= max_tokens windows so long documents aren't truncated
    chunks = build_chunks(
        text,
        tokenizer,
        max_tokens=max_tokens,
        clean_markdown=clean_markdown,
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
