"""Typst (.typ) prose extractor (preserves original line numbers)."""

from __future__ import annotations

import re

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"(?<!:)//[^\n]*")
_RAW_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_RAW_RE = re.compile(r"`([^`]+)`")
_MATH_RE = re.compile(r"\$.*?\$", re.DOTALL)
# Top-level Typst directives: #set, #show, #import, #let, #include, #pagebreak, #v, #h, #align, #bibliography
_DIRECTIVE_LINE_RE = re.compile(
    r"^[ \t]*#(?:set|show|import|let|include|pagebreak|bibliography|outline|v|h|colbreak)\b[^\n]*$",
    re.MULTILINE,
)
# Labels like <sec:intro> and citations/references like @smith2024 or #cite(<smith2024>)
_CITE_FUNC_RE = re.compile(r"#(?:cite|ref|footnote)\s*\([^)]*\)")
_LABEL_RE = re.compile(r"<[A-Za-z0-9_.:-]+>")
_AT_REF_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.:-]+")
# Common inline wrapper functions like #emph[text], #strong[text], #text(...)[text], #link(...)[text]
_CONTENT_FUNC_RE = re.compile(r"#[A-Za-z_][A-Za-z0-9_-]*(?:\([^)]*\))?\[([^\[\]]*)\]")
# Standalone function calls without content brackets like #figure(...) or #image(...)
_SIMPLE_FUNC_RE = re.compile(r"#[A-Za-z_][A-Za-z0-9_-]*\([^()]*\)")
# Typst headings (=, ==, ===), bullet/numbered lists (-, +), and bold/italic (*text*, _text_)
_HEADING_RE = re.compile(r"^[ \t]*=+[ \t]+", re.MULTILINE)
_LIST_MARKER_RE = re.compile(r"^[ \t]*(?:[-+]|\d+\.)[ \t]+", re.MULTILINE)
_EMPHASIS_RE = re.compile(r"(\*|_)(.*?)\1")


def _preserve_newlines(match: re.Match[str]) -> str:
    return "\n" * match.group(0).count("\n")


def _strip_multiline_directives(text: str) -> str:
    """Remove multi-line #set/#show/#let/#figure(...) blocks while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    directive_start = re.compile(r"#(?:set|show|import|let|include|figure|table|grid|box|block|align|place)\b")

    while i < n:
        # Check if a directive starts at the beginning of a line (ignoring leading spaces)
        if text[i] == "#":
            m = directive_start.match(text, i)
            if m and (i == 0 or text[i - 1] in "\n \t"):
                # Walk forward tracking balanced (), [], {}
                j = m.end()
                depth_paren = 0
                depth_brace = 0
                depth_bracket = 0
                started_delim = False
                while j < n:
                    ch = text[j]
                    if ch == "(":
                        depth_paren += 1
                        started_delim = True
                    elif ch == ")":
                        depth_paren = max(0, depth_paren - 1)
                    elif ch == "{":
                        depth_brace += 1
                        started_delim = True
                    elif ch == "}":
                        depth_brace = max(0, depth_brace - 1)
                    elif ch == "[":
                        depth_bracket += 1
                        started_delim = True
                    elif ch == "]":
                        depth_bracket = max(0, depth_bracket - 1)
                    elif ch == "\n" and depth_paren == 0 and depth_brace == 0 and depth_bracket == 0:
                        break
                    j += 1
                    if started_delim and depth_paren == 0 and depth_brace == 0 and depth_bracket == 0:
                        # If next non-space char is `[` or `{` (e.g. `#align(center)[...]`), continue consuming
                        k = j
                        while k < n and text[k] in " \t":
                            k += 1
                        if k < n and text[k] in "[{":
                            continue
                        break
                segment = text[i:j]
                out.append("\n" * segment.count("\n"))
                i = j
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def extract(text: str) -> str:
    """Strip Typst syntax, directives, comments, math, and raw blocks while preserving line numbers."""
    cleaned = _BLOCK_COMMENT_RE.sub(_preserve_newlines, text)
    cleaned = _RAW_BLOCK_RE.sub(_preserve_newlines, cleaned)
    cleaned = _LINE_COMMENT_RE.sub("", cleaned)
    cleaned = _strip_multiline_directives(cleaned)
    cleaned = _DIRECTIVE_LINE_RE.sub("", cleaned)
    cleaned = _MATH_RE.sub(_preserve_newlines, cleaned)
    cleaned = _CITE_FUNC_RE.sub("", cleaned)
    cleaned = _LABEL_RE.sub("", cleaned)
    cleaned = _AT_REF_RE.sub("", cleaned)
    # Unwrap nested content functions like #strong[#emph[word]]
    for _ in range(3):
        next_cleaned = _CONTENT_FUNC_RE.sub(r"\1", cleaned)
        if next_cleaned == cleaned:
            break
        cleaned = next_cleaned
    cleaned = _SIMPLE_FUNC_RE.sub(_preserve_newlines, cleaned)
    cleaned = _INLINE_RAW_RE.sub(r"\1", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _LIST_MARKER_RE.sub("", cleaned)
    cleaned = _EMPHASIS_RE.sub(r"\2", cleaned)
    return cleaned
