"""Pluggable file-format prose extractors for detective.

To add a new file format:
1. Create a module in ``src/detective/formats/<name>.py`` implementing
   ``extract(text: str) -> str`` (preserving line count so reported line
   numbers stay accurate).
2. Register it in ``_BUILTIN_FORMATS`` below with its file extensions.
3. Add tests in ``tests/test_formats.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from detective.formats import latex, markdown, typst

ExtractorFn = Callable[[str], str]


@dataclass(frozen=True)
class FormatSpec:
    """Metadata and prose-extraction function for a supported file format."""

    name: str
    extensions: tuple[str, ...]
    description: str
    extract: ExtractorFn


_REGISTRY: dict[str, FormatSpec] = {}
_EXT_INDEX: dict[str, FormatSpec] = {}


def register_format(spec: FormatSpec) -> None:
    """Register a format extractor and index its lowercase file extensions."""
    key = spec.name.lower()
    _REGISTRY[key] = spec
    for ext in spec.extensions:
        norm = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        _EXT_INDEX[norm] = spec


def get_format(name: str) -> FormatSpec | None:
    """Look up a registered format by name."""
    return _REGISTRY.get(name.lower())


def detect_format(path: Path) -> FormatSpec | None:
    """Return the matching FormatSpec for a file path's extension, or None."""
    return _EXT_INDEX.get(path.suffix.lower())


def list_formats() -> list[FormatSpec]:
    """Return all registered format specs sorted by name."""
    return sorted(_REGISTRY.values(), key=lambda s: s.name)


def extract_prose(text: str, fmt: FormatSpec | None) -> str:
    """Apply the format's prose extractor if provided, else return text unchanged."""
    if fmt is None:
        return text
    return fmt.extract(text)


# Register built-in extractors
register_format(
    FormatSpec(
        name="markdown",
        extensions=(".md", ".markdown", ".mdx"),
        description="Markdown documents (strips fenced code, links, and inline syntax)",
        extract=markdown.extract,
    )
)
register_format(
    FormatSpec(
        name="typst",
        extensions=(".typ",),
        description="Typst documents (strips directives, comments, math, and code blocks)",
        extract=typst.extract,
    )
)
register_format(
    FormatSpec(
        name="latex",
        extensions=(".tex", ".latex"),
        description="LaTeX documents (strips preamble, commands, comments, and math)",
        extract=latex.extract,
    )
)
