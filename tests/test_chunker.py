"""Unit tests for text chunking and Markdown stripping."""

from detective.chunker import _split_paragraphs_with_lines, strip_markdown


def test_strip_markdown_removes_code_and_formatting():
    md = (
        "# Title Heading\n\n"
        "This has **bold**, *italic*, and a [link](https://example.com) with `inline`.\n\n"
        "```python\nprint('ignore me')\n```\n\n"
        "> Quoted prose here.\n"
    )
    cleaned = strip_markdown(md)
    assert "print('ignore me')" not in cleaned
    assert "Title Heading" in cleaned
    assert "bold" in cleaned and "**" not in cleaned
    assert "https://example.com" not in cleaned
    assert "link" in cleaned
    assert "Quoted prose here." in cleaned


def test_split_paragraphs_with_lines():
    text = "Line one\nline two.\n\nSecond paragraph.\n\n\nThird\nparagraph."
    paras = _split_paragraphs_with_lines(text)
    assert paras == [
        ("Line one line two.", 1, 2),
        ("Second paragraph.", 4, 4),
        ("Third paragraph.", 7, 8),
    ]
