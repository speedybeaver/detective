# Contributing to `detective`

Contributions are welcome — especially new **file-format prose extractors** (e.g. reStructuredText `.rst`, Org-mode `.org`, AsciiDoc `.adoc`, HTML `.html`, DOCX/PDF, etc.)!

## Adding a New File Format

`detective` automatically detects supported file extensions and extracts readable prose before scoring (unless the user passes `-r` / `--raw`).

Format extractors live in [`src/detective/formats/`](src/detective/formats/) and follow a simple 3-step pattern:

### 1. Create `src/detective/formats/<format_name>.py`

Implement a single `extract(text: str) -> str` function.

**Important rule:** Preserve the number of `\n` characters when removing multi-line blocks (code blocks, comments, math environments, preambles) so paragraph line numbers (`L12-18`) still match the user's original source file:

```python
import re

def _preserve_newlines(match: re.Match[str]) -> str:
    return "\n" * match.group(0).count("\n")

def extract(text: str) -> str:
    ...
```

### 2. Register it in `src/detective/formats/__init__.py`

Import your module and call `register_format(FormatSpec(...))`:

```python
register_format(
    FormatSpec(
        name="rst",
        extensions=(".rst",),
        description="reStructuredText documents (strips directives and code blocks)",
        extract=rst.extract,
    )
)
```

Once registered, it automatically works with:
- Extension auto-detection (`detective doc.rst`)
- `--format rst` (for stdin or non-standard extensions)
- `--list-formats`
- `-r` / `--raw` bypass

### 3. Add tests & run `pytest`

Add unit tests in `tests/test_formats.py` verifying both syntax stripping and line-number preservation, then run:

```bash
uv sync --python 3.12 --extra dev
uv run pytest -v
```
