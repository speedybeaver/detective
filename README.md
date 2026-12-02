# detective (`detect-llm`)

Lightweight local CLI AI text detector powered by [`desklib/ai-text-detector-v1.01`](https://huggingface.co/desklib/ai-text-detector-v1.01) running via **ONNX Runtime** (no PyTorch required at runtime).

## Features

- **Fast & lightweight:** Runs a quantized INT8 ONNX export (~986 MB on disk) with `onnxruntime` + Rust `tokenizers` — no PyTorch or `transformers` loaded at runtime.
- **Paragraph-level breakdown:** Scores the whole document (handling >768-token files without truncation) *and* shows per-paragraph AI probability with line numbers so you can see exactly which sections trigger the detector.
- **Live `--watch` mode:** Keep the model warm in memory and re-score automatically every time you save a draft.
- **Markdown-aware:** Automatically strips Markdown syntax and fenced code blocks for `.md` files (or pass `--markdown` for stdin).
- **Scriptable:** Supports `stdin` (`pbpaste | detect-llm`) and `--json` output.

## Setup

Requires Python 3.11–3.13 and [`uv`](https://docs.astral.sh/uv/).

### 1. One-time ONNX export

Export `desklib/ai-text-detector-v1.01` from Hugging Face to `~/.cache/detective/desklib-v1.01/model_int8.onnx` and verify accuracy against the PyTorch reference:

```bash
uv sync --python 3.12 --extra export
uv run detect-llm --export
```

### 2. Install `detect-llm` globally (lightweight runtime only)

```bash
uv tool install --python 3.12 --editable .
```

Now `detect-llm` is available anywhere on your `PATH` without PyTorch or `transformers`.

## Usage

```bash
# Score a file (overall + per-paragraph breakdown)
detect-llm draft.md

# Watch a file and re-score live on every save
detect-llm --watch draft.md

# Score clipboard or piped text
pbpaste | detect-llm

# Only show paragraphs above the threshold
detect-llm --flagged-only draft.md

# Machine-readable JSON output
detect-llm --json draft.md
```

### Options

| Flag | Description |
| :--- | :--- |
| `-w, --watch` | Watch a single file and re-score on save |
| `-t, --threshold FLOAT` | AI classification threshold (default: `0.5`) |
| `--no-paragraphs` | Only show the overall document score |
| `--flagged-only` | Only list paragraphs at or above the threshold |
| `--markdown` | Strip Markdown syntax & fenced code blocks |
| `--min-words INT` | Minimum words for a paragraph to be scored individually (default: `8`) |
| `--json` | Output JSON |
| `--variant {int8,fp16,fp32}` | ONNX precision variant (default: `int8`) |
| `--export` | Run one-time PyTorch → ONNX export |
