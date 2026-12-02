"""Configuration and default paths for detective."""

from __future__ import annotations

import os
from pathlib import Path

MODEL_REPO_ID = "desklib/ai-text-detector-v1.01"
MAX_SEQ_LENGTH = 768
DEFAULT_THRESHOLD = 0.5


def get_cache_dir() -> Path:
    """Return the model cache directory (override via DETECTIVE_CACHE_DIR)."""
    env_dir = os.environ.get("DETECTIVE_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "detective" / "desklib-v1.01"


def get_model_path(variant: str = "int8", cache_dir: Path | None = None) -> Path:
    """Return the ONNX model file path for the requested precision variant."""
    base = cache_dir or get_cache_dir()
    mapping = {
        "int8": "model_int8.onnx",
        "fp16": "model_fp16.onnx",
        "fp32": "model_fp32.onnx",
    }
    if variant not in mapping:
        raise ValueError(f"Unknown model variant {variant!r}. Choose from: {', '.join(mapping)}")
    return base / mapping[variant]


def get_tokenizer_path(cache_dir: Path | None = None) -> Path:
    """Return the saved fast tokenizer JSON path."""
    base = cache_dir or get_cache_dir()
    return base / "tokenizer.json"
