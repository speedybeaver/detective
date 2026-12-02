"""One-time export of desklib/ai-text-detector-v1.01 from PyTorch to ONNX."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

from detective.config import MAX_SEQ_LENGTH, MODEL_REPO_ID, get_cache_dir, get_model_path, get_tokenizer_path

BENCHMARK_SAMPLES = [
    (
        "ai_formal",
        (
            "Artificial intelligence has fundamentally transformed modern workflows across "
            "numerous industries. By leveraging advanced machine learning algorithms and "
            "large-scale neural networks, organizations can streamline complex operations, "
            "enhance decision-making capabilities, and unlock unprecedented levels of "
            "efficiency. Furthermore, as these technologies continue to evolve, it is "
            "essential for stakeholders to balance innovation with ethical considerations "
            "and robust governance frameworks."
        ),
    ),
    (
        "human_casual",
        (
            "I tried fixing the leaky sink under the kitchen counter on Saturday morning "
            "and ended up soaking half the cabinet because I forgot to shut the hot water "
            "valve all the way. My neighbor lent me a basin wrench that looked like it was "
            "from 1974, and somehow that finally got the rusted nut loose. Still smells a "
            "bit like damp wood in there, though."
        ),
    ),
    (
        "mixed_technical",
        (
            "We switched our CLI from PyTorch to ONNX Runtime last week because cold starts "
            "were taking three seconds every time someone saved a file. Quantizing the linear "
            "weights to INT8 cut the model down to under 500 MB, and the scores stayed within "
            "a couple percent of the FP32 baseline on our test essays."
        ),
    ),
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def export_model(
    cache_dir: Path | None = None,
    variants: tuple[str, ...] = ("int8",),
    verify: bool = True,
) -> dict[str, Path]:
    """Download desklib/ai-text-detector-v1.01, export to ONNX, quantize, and verify."""
    try:
        import onnxruntime as ort
        import torch
        import torch.nn as nn
        from huggingface_hub import hf_hub_download
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from safetensors.torch import load_file as load_safetensors
        from tokenizers import Tokenizer
        from transformers import AutoConfig, AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Export dependencies are not installed. Run:\n"
            "  uv sync --extra export\n"
            "  uv run detect-llm --export"
        ) from exc

    class DesklibAIDetectionModel(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.model = AutoModel.from_config(config)
            self.classifier = nn.Linear(config.hidden_size, 1)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden_state = outputs[0]
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled_output = sum_embeddings / sum_mask
            return self.classifier(pooled_output)

    out_dir = cache_dir or get_cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer and PyTorch weights from {MODEL_REPO_ID}...")
    hf_tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO_ID)
    config = AutoConfig.from_pretrained(MODEL_REPO_ID)
    weights_path = hf_hub_download(repo_id=MODEL_REPO_ID, filename="model.safetensors")
    model = DesklibAIDetectionModel(config)
    state_dict = load_safetensors(weights_path)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Save fast tokenizer.json so runtime needs only `tokenizers` (no `transformers`).
    tokenizer_path = get_tokenizer_path(out_dir)
    hf_tokenizer.save_pretrained(str(out_dir))
    if not tokenizer_path.exists():
        raise RuntimeError(f"Expected fast tokenizer at {tokenizer_path}, but it was not generated.")
    # Keep only tokenizer.json from save_pretrained artifacts to stay tidy
    for extra in out_dir.iterdir():
        if extra.name not in {
            "tokenizer.json",
            "model_int8.onnx",
            "model_fp16.onnx",
            "model_fp32.onnx",
            "model_fp32.onnx.data",
            "model_fp16.onnx.data",
        }:
            if extra.is_file():
                extra.unlink()

    # Verify standalone Rust tokenizer parity with HF AutoTokenizer
    fast_tok = Tokenizer.from_file(str(tokenizer_path))
    fast_tok.enable_truncation(max_length=MAX_SEQ_LENGTH)
    fast_tok.no_padding()

    sample_text = BENCHMARK_SAMPLES[0][1]
    hf_enc = hf_tokenizer(sample_text, truncation=True, max_length=MAX_SEQ_LENGTH)
    rust_enc = fast_tok.encode(sample_text)
    if list(hf_enc["input_ids"]) != list(rust_enc.ids):
        raise RuntimeError(
            "Tokenizer mismatch between HuggingFace AutoTokenizer and standalone tokenizer.json!"
        )
    print("Verified standalone tokenizer.json matches HuggingFace AutoTokenizer exactly.")

    # Compute PyTorch reference scores before freeing model
    pt_scores: dict[str, float] = {}
    if verify:
        with torch.no_grad():
            for name, text in BENCHMARK_SAMPLES:
                enc = hf_tokenizer(
                    text,
                    truncation=True,
                    max_length=MAX_SEQ_LENGTH,
                    return_tensors="pt",
                )
                logit = model(enc["input_ids"], enc["attention_mask"]).squeeze().item()
                pt_scores[name] = float(torch.sigmoid(torch.tensor(logit)).item())

    # Export to FP32 ONNX in a temp directory first
    exported: dict[str, Path] = {}
    with tempfile.TemporaryDirectory(prefix="detective-onnx-") as tmp:
        tmp_dir = Path(tmp)
        fp32_tmp = tmp_dir / "model_fp32.onnx"

        dummy = hf_tokenizer(
            "Sample text for ONNX export.",
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt",
        )
        print("Exporting PyTorch model to ONNX (FP32)...")
        export_kwargs = dict(
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "logits": {0: "batch_size"},
            },
            opset_version=17,
            do_constant_folding=True,
        )
        try:
            torch.onnx.export(
                model,
                (dummy["input_ids"], dummy["attention_mask"]),
                str(fp32_tmp),
                dynamo=False,
                **export_kwargs,
            )
        except TypeError:
            torch.onnx.export(
                model,
                (dummy["input_ids"], dummy["attention_mask"]),
                str(fp32_tmp),
                **export_kwargs,
            )

        # Free PyTorch model memory before quantization
        del model

        if "fp32" in variants:
            dest = get_model_path("fp32", out_dir)
            shutil.copy2(fp32_tmp, dest)
            for data_file in tmp_dir.glob("*.data"):
                shutil.copy2(data_file, out_dir / data_file.name)
            exported["fp32"] = dest

        if "int8" in variants:
            dest = get_model_path("int8", out_dir)
            print("Quantizing ONNX model to dynamic INT8...")
            quantize_dynamic(
                model_input=str(fp32_tmp),
                model_output=str(dest),
                weight_type=QuantType.QInt8,
                op_types_to_quantize=["MatMul", "Gemm"],
            )
            exported["int8"] = dest

        if "fp16" in variants:
            import onnx
            from onnxconverter_common import float16

            dest = get_model_path("fp16", out_dir)
            print("Converting ONNX model to FP16...")
            onnx_model = onnx.load(str(fp32_tmp))
            fp16_model = float16.convert_float_to_float16(onnx_model, keep_io_types=True)
            onnx.save(fp16_model, str(dest))
            exported["fp16"] = dest

    # Verify ONNX outputs against PyTorch reference
    if verify:
        print("\nVerification against PyTorch FP32 reference:")
        for variant, path in exported.items():
            size_mb = path.stat().st_size / (1024 * 1024)
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
            max_delta = 0.0
            print(f"\n  [{variant}] {path} ({size_mb:.1f} MB)")
            for name, text in BENCHMARK_SAMPLES:
                enc = fast_tok.encode(text)
                input_ids = np.array([enc.ids], dtype=np.int64)
                attention_mask = np.array([enc.attention_mask], dtype=np.int64)
                logits = sess.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0]
                prob = float(_sigmoid(logits).squeeze())
                ref = pt_scores[name]
                delta = abs(prob - ref)
                max_delta = max(max_delta, delta)
                print(f"    {name:16s}  pytorch={ref:.4f}  onnx={prob:.4f}  delta={delta:.4f}")
            print(f"    max_delta = {max_delta:.4f}")

    return exported
