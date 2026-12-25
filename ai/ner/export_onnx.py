"""Export fine-tuned PhoBERT-NER checkpoint to single-file dynamic ONNX + tokenizer.json.

Guarantees all `streaming/ner.py:OnnxEngine` requirements:
- Dynamic batch & sequence dimensions (`tensor(int64)` inputs `input_ids`, `attention_mask`)
- Single-file `model.onnx` (no `.onnx.data` external weights)
- Output tensor named `logits` with shape `(batch, seq_len, num_labels)`
- Parity-verified `tokenizer.json` and ONNX vs PyTorch numerical check
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.ner.constants import DEFAULT_LOGITS_NAME, DEFAULT_MODEL_NAME, LABELS  # noqa: E402
from ai.ner.phobert_tokenizer import convert_phobert_tokenizer, verify_tokenizer_parity  # noqa: E402

LOG = logging.getLogger(__name__)


def _ensure_single_onnx_file(model_path: Path) -> None:
    """Inline any external weight data into `model_path` and remove sidecar `.data` files."""
    import onnx  # noqa: PLC0415

    sidecars = [
        p for p in model_path.parent.iterdir()
        if p.is_file() and p.name != model_path.name and p.name.startswith(model_path.name)
    ]
    if not sidecars:
        onnx.checker.check_model(str(model_path))
        return

    LOG.info("Inlining external ONNX weight data from %s into %s", [s.name for s in sidecars], model_path.name)
    model_proto = onnx.load(str(model_path), load_external_data=True)
    tmp = model_path.with_name(f"{model_path.name}.inline.tmp")
    onnx.save_model(model_proto, str(tmp), save_as_external_data=False)
    tmp.replace(model_path)
    for sc in sidecars:
        sc.unlink(missing_ok=True)
    onnx.checker.check_model(str(model_path))


def export_model(
    *,
    checkpoint_dir: Path,
    out_dir: Path,
    base_model_name: str = DEFAULT_MODEL_NAME,
    opset: int = 17,
    quantize_int8: bool = False,
) -> dict[str, Any]:
    import numpy as np  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from tokenizers import Tokenizer  # noqa: PLC0415
    from transformers import AutoModelForTokenClassification  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    tok_json_path = out_dir / "tokenizer.json"

    class _LogitsWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    model = AutoModelForTokenClassification.from_pretrained(str(checkpoint_dir)).cpu().eval()
    num_labels = int(model.config.num_labels)
    if num_labels < 3:
        raise ValueError(f"Expected >= 3 NER labels, found {num_labels}")

    wrapper = _LogitsWrapper(model).eval()
    dummy_ids = torch.tensor([[0, 10, 20, 30, 2], [0, 40, 50, 1, 1]], dtype=torch.long)
    dummy_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.long)

    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": [DEFAULT_LOGITS_NAME],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            DEFAULT_LOGITS_NAME: {0: "batch_size", 1: "sequence_length"},
        },
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(onnx_path),
            **export_kwargs,
        )

    _ensure_single_onnx_file(onnx_path)

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: PLC0415

        fp32_tmp = out_dir / "model.fp32.tmp.onnx"
        onnx_path.replace(fp32_tmp)
        quantize_dynamic(str(fp32_tmp), str(onnx_path), weight_type=QuantType.QInt8)
        fp32_tmp.unlink(missing_ok=True)
        _ensure_single_onnx_file(onnx_path)

    # Reuse checkpoint tokenizer.json if present; otherwise build fresh from base PhoBERT
    existing_tok = checkpoint_dir / "tokenizer.json"
    if existing_tok.is_file():
        tok_json_path.write_text(existing_tok.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        convert_phobert_tokenizer(base_model_name, tok_json_path)

    fast_tok = Tokenizer.from_file(str(tok_json_path))
    if fast_tok.get_vocab_size() > int(model.config.vocab_size):
        raise ValueError(
            f"tokenizer.json vocab ({fast_tok.get_vocab_size()}) exceeds model embedding size ({model.config.vocab_size})"
        )

    parity = verify_tokenizer_parity(
        tok_json_path,
        base_model_name,
        [
            "Viên_uống Collagen Thủy_Phân hộp 60 viên .",
            "Bổ_sung Vitamin_C 1000mg và Kẽm giúp tăng sức đề_kháng .",
        ],
    )

    # Verify ONNX dynamic batch/sequence shapes and numerical parity against PyTorch
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_opts, providers=["CPUExecutionProvider"])

    for item in session.get_inputs():
        if any(isinstance(dim, int) for dim in item.shape) or len(item.shape) != 2:
            raise ValueError(f"ONNX input {item.name} must have 2 dynamic axes, got {item.shape}")

    vocab_limit = int(model.config.vocab_size)
    max_diff = 0.0
    for batch_n, seq_len in ((1, 7), (3, 19)):
        ids = torch.randint(4, min(1000, vocab_limit), (batch_n, seq_len), dtype=torch.long)
        ids[:, 0] = 0
        ids[:, 1] = vocab_limit - 1
        ids[:, -1] = 2
        mask = torch.ones((batch_n, seq_len), dtype=torch.long)
        with torch.no_grad():
            pt_logits = wrapper(ids, mask).numpy()
        ort_logits, = session.run([DEFAULT_LOGITS_NAME], {"input_ids": ids.numpy(), "attention_mask": mask.numpy()})
        if ort_logits.shape != (batch_n, seq_len, num_labels):
            raise ValueError(f"Unexpected logits shape {ort_logits.shape}")
        if not np.isfinite(ort_logits).all():
            raise ValueError("Non-finite values detected in ONNX logits")
        max_diff = max(max_diff, float(np.max(np.abs(pt_logits - ort_logits))))

    report = {
        "model_onnx": str(onnx_path),
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "quantized_int8": quantize_int8,
        "labels": list(LABELS[:num_labels]),
        "max_abs_logits_diff": round(max_diff, 6),
        "tokenizer_parity": parity,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Export PhoBERT-NER checkpoint to ONNX + tokenizer.json.")
    ap.add_argument("--checkpoint-dir", required=True, type=Path, help="Trained HF checkpoint directory")
    ap.add_argument("--out-dir", required=True, type=Path, help="Directory to write model.onnx and tokenizer.json")
    ap.add_argument("--base-model", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--quantize-int8", action="store_true", help="Apply ONNX Runtime dynamic INT8 quantization")
    args = ap.parse_args(argv)

    report = export_model(
        checkpoint_dir=args.checkpoint_dir,
        out_dir=args.out_dir,
        base_model_name=args.base_model,
        opset=args.opset,
        quantize_int8=args.quantize_int8,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
