"""Unit tests for paragraph splitting."""

from detective.chunker import _split_paragraphs_with_lines


def test_split_paragraphs_with_lines():
    text = "Line one\nline two.\n\nSecond paragraph.\n\n\nThird\nparagraph."
    paras = _split_paragraphs_with_lines(text)
    assert paras == [
        ("Line one line two.", 1, 2),
        ("Second paragraph.", 4, 4),
        ("Third paragraph.", 7, 8),
    ]
