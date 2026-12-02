"""LaTeX (.tex) prose extractor (preserves original line numbers)."""

from __future__ import annotations

import re

_LINE_COMMENT_RE = re.compile(r"(?<!\\)%[^\n]*")
# Environments whose contents are non-prose (math, code, figures, tables)
_SKIP_ENV_RE = re.compile(
    r"\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|verbatim|lstlisting|minted|tikzpicture|tabular\*?|array)\}"
    r".*?"
    r"\\end\{\1\}",
    re.DOTALL,
)
_DISPLAY_MATH_BRACKET_RE = re.compile(r"\\\[.*?\\\]", re.DOTALL)
_DISPLAY_MATH_DOLLAR_RE = re.compile(r"\$\$.*?\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$[^$\n]+\$")
_BEGIN_END_RE = re.compile(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?")
# Commands that carry no readable prose
_DROP_CMD_RE = re.compile(
    r"\\(?:documentclass|usepackage|usetikzlibrary|bibliography|bibliographystyle|label|ref|eqref|pageref|cite[a-z]*|includegraphics|vspace|hspace|newcommand|renewcommand|def|input|include)\*?(?:\[[^\]]*\])?(?:\{[^}]*\})*"
)
# Commands whose brace argument IS readable prose (sections, emphasis, footnotes, etc.)
_UNWRAP_CMD_RE = re.compile(
    r"\\(?:part|chapter|section|subsection|subsubsection|paragraph|subparagraph|title|caption|textbf|textit|texttt|emph|underline|text|mbox|footnote)\*?(?:\[[^\]]*\])?\{([^{}]*)\}"
)
_ITEM_RE = re.compile(r"^[ \t]*\\item(?:\[[^\]]*\])?[ \t]*", re.MULTILINE)
_REMAINING_CMD_RE = re.compile(r"\\[A-Za-z@]+\*?(?:\[[^\]]*\])?")


def _preserve_newlines(match: re.Match[str]) -> str:
    return "\n" * match.group(0).count("\n")


def extract(text: str) -> str:
    """Strip LaTeX preamble, comments, commands, and math while preserving line numbers."""
    cleaned = _LINE_COMMENT_RE.sub("", text)

    # If \begin{document} exists, blank out the preamble while preserving line numbers
    doc_start = re.search(r"\\begin\{document\}", cleaned)
    if doc_start:
        preamble = cleaned[: doc_start.end()]
        cleaned = ("\n" * preamble.count("\n")) + cleaned[doc_start.end() :]
    doc_end = re.search(r"\\end\{document\}", cleaned)
    if doc_end:
        cleaned = cleaned[: doc_end.start()]

    cleaned = _SKIP_ENV_RE.sub(_preserve_newlines, cleaned)
    cleaned = _DISPLAY_MATH_BRACKET_RE.sub(_preserve_newlines, cleaned)
    cleaned = _DISPLAY_MATH_DOLLAR_RE.sub(_preserve_newlines, cleaned)
    cleaned = _INLINE_MATH_RE.sub("", cleaned)
    cleaned = _DROP_CMD_RE.sub("", cleaned)
    cleaned = _BEGIN_END_RE.sub("", cleaned)
    cleaned = _ITEM_RE.sub("", cleaned)

    for _ in range(3):
        next_cleaned = _UNWRAP_CMD_RE.sub(r"\1", cleaned)
        if next_cleaned == cleaned:
            break
        cleaned = next_cleaned

    cleaned = _REMAINING_CMD_RE.sub("", cleaned)
    cleaned = cleaned.replace("{", "").replace("}", "")
    return cleaned
