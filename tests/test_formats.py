"""Unit tests for pluggable file-format prose extractors."""

from pathlib import Path

from detective.chunker import _split_paragraphs_with_lines
from detective.formats import detect_format, extract_prose, get_format, list_formats


def test_registry_detects_extensions():
    assert detect_format(Path("paper.typ")).name == "typst"
    assert detect_format(Path("notes.MD")).name == "markdown"
    assert detect_format(Path("thesis.tex")).name == "latex"
    assert detect_format(Path("plain.txt")) is None
    assert [f.name for f in list_formats()] == ["latex", "markdown", "typst"]


def test_markdown_extractor_preserves_line_numbers():
    md = (
        "# Title Heading\n"
        "\n"
        "This has **bold**, *italic*, and a [link](https://example.com) with `inline`.\n"
        "\n"
        "```python\n"
        "print('ignore me')\n"
        "```\n"
        "\n"
        "> Quoted prose on line nine.\n"
    )
    cleaned = extract_prose(md, get_format("markdown"))
    assert "print('ignore me')" not in cleaned
    assert "https://example.com" not in cleaned
    paras = _split_paragraphs_with_lines(cleaned)
    assert paras[-1] == ("Quoted prose on line nine.", 9, 9)


def test_typst_extractor_strips_syntax_and_preserves_lines():
    typ = (
        '#set page(paper: "us-letter", margin: 1in)\n'
        '#set text(font: "New Computer Modern", size: 11pt)\n'
        "#import \"@preview/cetz:0.2.2\": canvas\n"
        "\n"
        "= Introduction <sec:intro>\n"
        "\n"
        "/* block comment\n"
        "   spanning two lines */\n"
        "\n"
        "We evaluated the *lightweight* model using #emph[ONNX Runtime] @smith2024.\n"
        "// trailing comment should disappear\n"
        "The equation $E = m c^2$ is ignored.\n"
        "\n"
        "```rust\n"
        "fn main() {}\n"
        "```\n"
        "\n"
        "Final paragraph starts on line eighteen.\n"
    )
    cleaned = extract_prose(typ, get_format("typst"))
    assert "#set" not in cleaned
    assert "#import" not in cleaned
    assert "block comment" not in cleaned
    assert "trailing comment" not in cleaned
    assert "fn main()" not in cleaned
    assert "@smith2024" not in cleaned
    assert "<sec:intro>" not in cleaned
    assert "E = m c^2" not in cleaned
    assert "ONNX Runtime" in cleaned
    assert "lightweight" in cleaned
    paras = _split_paragraphs_with_lines(cleaned)
    assert paras[-1] == ("Final paragraph starts on line eighteen.", 18, 18)


def test_latex_extractor_strips_preamble_and_preserves_lines():
    tex = (
        "\\documentclass{article}\n"
        "\\usepackage{amsmath}\n"
        "\\begin{document}\n"
        "\n"
        "\\section{Background}\\label{sec:bg}\n"
        "\n"
        "% comment line\n"
        "This uses \\textbf{bold} text and cites \\cite{doe2025} with $x^2 + y^2$.\n"
        "\n"
        "\\begin{equation}\n"
        "a^2 + b^2 = c^2\n"
        "\\end{equation}\n"
        "\n"
        "Closing paragraph on line fourteen.\n"
        "\\end{document}\n"
    )
    cleaned = extract_prose(tex, get_format("latex"))
    assert "documentclass" not in cleaned
    assert "usepackage" not in cleaned
    assert "comment line" not in cleaned
    assert "a^2 + b^2" not in cleaned
    assert "doe2025" not in cleaned
    assert "bold" in cleaned
    assert "Background" in cleaned
    paras = _split_paragraphs_with_lines(cleaned)
    assert paras[-1] == ("Closing paragraph on line fourteen.", 14, 14)
