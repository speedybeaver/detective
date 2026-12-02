# detective

Lightweight local CLI AI text detector powered by [`desklib/ai-text-detector-v1.01`](https://huggingface.co/desklib/ai-text-detector-v1.01) running via **ONNX Runtime** (no PyTorch required at runtime).

## Features

- **Fast & lightweight:** Runs a quantized INT8 ONNX export (~986 MB on disk) with `onnxruntime` + Rust `tokenizers` — no PyTorch or `transformers` loaded at runtime.
- **Paragraph-level breakdown:** Scores the whole document (handling >768-token files without truncation) *and* shows per-paragraph AI probability with exact source line numbers so you can see which sections trigger the detector.
- **Live `--watch` mode:** Keep the model warm in memory and re-score automatically every time you save a draft.
- **Format-aware prose extraction:** Automatically detects `.md`, `.typ` (Typst), and `.tex` (LaTeX) files and strips non-prose syntax (directives, comments, math, fenced code) while preserving original line numbers. Pass `-r` / `--raw` anytime to score the raw file verbatim.
- **Scriptable:** Supports `stdin` (`pbpaste | detective`) and `--json` output.

## Supported Formats

| Format | Extensions | Behavior |
| :--- | :--- | :--- |
| `markdown` | `.md`, `.markdown`, `.mdx` | Strips fenced code blocks, links, inline code, and formatting markers |
| `typst` | `.typ` | Strips `#set`/`#show`/`#import`/`#let` directives, comments, math, citations, and raw blocks |
| `latex` | `.tex`, `.latex` | Strips preamble, comments, math/code environments, and commands while unwrapping prose |
| *other / `-r`* | any | Scored verbatim as plain text |

Want to add support for `.rst`, `.org`, `.adoc`, `.html`, or another format? See [CONTRIBUTING.md](CONTRIBUTING.md).

## Setup

Requires Python 3.11–3.13 and [`uv`](https://docs.astral.sh/uv/).

### 1. One-time ONNX export

Export `desklib/ai-text-detector-v1.01` from Hugging Face to `~/.cache/detective/desklib-v1.01/model_int8.onnx` and verify accuracy against the PyTorch reference:

```bash
uv sync --python 3.12 --extra export
uv run detective --export
```

### 2. Install `detective` globally (lightweight runtime only)

```bash
uv tool install --python 3.12 --editable .
```

Now `detective` is available anywhere on your `PATH` without PyTorch or `transformers`.

## Usage

```bash
# Score a Typst, LaTeX, Markdown, or plain-text file (auto-detects format)
detective paper.typ

# Score the raw source verbatim without stripping syntax
detective --raw paper.typ

# Watch a file and re-score live on every save
detective --watch paper.typ

# Score clipboard or piped text (optionally specify --format)
pbpaste | detective
pbpaste | detective --format typst

# Only show paragraphs above the threshold
detective --flagged-only paper.typ

# Machine-readable JSON output
detective --json paper.typ

# List all registered file formats
detective --list-formats
```

### Options

| Flag | Description |
| :--- | :--- |
| `-w, --watch` | Watch a single file and re-score live on save |
| `-r, --raw` | Disable format-aware syntax stripping and score raw text |
| `-f, --format NAME` | Force a specific format extractor (`markdown`, `typst`, `latex`) |
| `--list-formats` | List all supported file formats and extensions |
| `-t, --threshold FLOAT` | AI classification threshold (default: `0.5`) |
| `--no-paragraphs` | Only show the overall document score |
| `--flagged-only` | Only list paragraphs at or above the threshold |
| `--min-words INT` | Minimum words for a paragraph to be scored individually (default: `8`) |
| `--json` | Output JSON |
| `--variant {int8,fp16,fp32}` | ONNX precision variant (default: `int8`) |
| `--export` | Run one-time PyTorch → ONNX export |

## License

[MIT](LICENSE)
