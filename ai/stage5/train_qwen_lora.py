"""QLoRA fine-tuning of Qwen2.5-7B-Instruct for the Tier-B verdict, on one GPU.

Data comes from ai.stage5.build_qwen_sft. The adapter is scored on dev before training and after every epoch; the epoch
with the best macro-F1 is copied to <out-dir>/best. Running the same command again resumes from the last finished epoch.

    CUDA_VISIBLE_DEVICES=1 python -m ai.stage5.train_qwen_lora --data-dir ai/outputs/qwen_sft --out-dir ai/checkpoints/qwen_lora
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

MAIN_LABELS = ("HOP_LE", "NHU_THUOC", "MUON_UY_TIN", "PHONG_DAI")  # the other two are too rare for a stable F1
NO_LAW = ("HOP_LE", "THIEU_CAN_CU")
REPEAT = {"MUON_UY_TIN": 2, "PHONG_DAI": 2, "THIEU_CAN_CU": 3, "SAI_HO_SO": 3}  # oversampling of rare labels
IGNORE = -100


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_answer(text: str, n_laws: int) -> tuple[str, list[int]]:
    """Return (label, law numbers); a violation citing no listed law becomes THIEU_CAN_CU, like the guardrail does."""
    m = re.search(r"\{.*?\}", text, re.S)
    try:
        ans = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        ans = {}
    label, laws = str(ans.get("nhan") or ""), ans.get("dieu_luat")
    laws = [i for i in laws if isinstance(i, int) and 1 <= i <= n_laws] if isinstance(laws, list) else []
    if label in NO_LAW:
        return label, []
    return (label, laws) if label and laws else ("THIEU_CAN_CU", [])


def score(samples: list[dict[str, Any]], answers: list[str]) -> dict[str, Any]:
    preds = [parse_answer(a, len(s["law_ids"])) for s, a in zip(samples, answers, strict=True)]
    gold, pred = [s["label"] for s in samples], [p[0] for p in preds]
    f1 = {}
    for lb in MAIN_LABELS:
        tp = sum(g == p == lb for g, p in zip(gold, pred))
        f1[lb] = round(2 * tp / max(1, gold.count(lb) + pred.count(lb)), 4)
    viol = [i for i, g in enumerate(gold) if g not in NO_LAW]
    return {
        "n": len(gold),
        "accuracy": round(sum(g == p for g, p in zip(gold, pred)) / len(gold), 4),
        "macro_f1_4": round(sum(f1.values()) / len(f1), 4),
        "f1": f1,
        "violations_flagged": [sum(pred[i] not in NO_LAW for i in viol), len(viol)],
        "false_alarms": [sum(g == "HOP_LE" and p not in NO_LAW for g, p in zip(gold, pred)), gold.count("HOP_LE")],
        "cites_reference_law": [
            sum(any(samples[i]["law_ids"][n - 1] in samples[i]["gold_laws"] for n in preds[i][1]) for i in viol), len(viol)
        ],
    }


def encode(tok: Any, sample: dict[str, Any], max_len: int) -> dict[str, list[int]] | None:
    """Loss covers only the answer. Too-long samples are dropped: cutting them would remove the answer."""
    *prompt, answer = sample["messages"]
    text = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    p = tok(text, add_special_tokens=False)["input_ids"]
    a = tok(answer["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    return {"input_ids": p + a, "labels": [IGNORE] * len(p) + a} if len(p) + len(a) <= max_len else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="Use only the first N samples of each split, for a smoke test.")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    if torch.cuda.device_count() != 1:
        raise SystemExit(f"Expected exactly 1 visible GPU, got {torch.cuda.device_count()}. Set CUDA_VISIBLE_DEVICES.")
    free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
    print(f"{torch.cuda.get_device_name()}: {free:.1f}/{total:.1f} GB free", flush=True)

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    train_rows = read_jsonl(args.data_dir / "train.jsonl")[: args.limit]
    dev_rows = read_jsonl(args.data_dir / "dev.jsonl")[: args.limit]
    encoded = [(s, encode(tok, s, args.max_len)) for s in train_rows]
    train = [e for s, e in encoded if e for _ in range(REPEAT.get(s["label"], 1))]
    print(f"train {len(train_rows)} claims -> {len(train)} samples, {sum(e is None for _, e in encoded)} too long; dev {len(dev_rows)}")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map={"": 0},
        use_kernels=False,  # by default transformers 5 downloads and runs extra kernels from the Hub
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype
        ),
    )
    model = prepare_model_for_kbit_training(model, activation_checkpointing_kwargs={"use_reentrant": False})
    # Attention and MLP projections only: vLLM cannot serve an adapter that touches embeddings or lm_head by default.
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        # Left padding puts every answer at the end, so logits are needed only there; full-length logits over the
        # 152k-token vocabulary would take several GB. One extra position predicts the first answer token.
        width = max(len(b["input_ids"]) for b in batch)
        keep = 1 + max(sum(t != IGNORE for t in b["labels"]) for b in batch)
        pad = lambda xs, v: torch.tensor([[v] * (width - len(x)) + x for x in xs])  # noqa: E731
        return {
            "input_ids": pad([b["input_ids"] for b in batch], tok.pad_token_id),
            "attention_mask": pad([[1] * len(b["input_ids"]) for b in batch], 0),
            "labels": pad([b["labels"] for b in batch], IGNORE)[:, -keep:],
            "logits_to_keep": keep,
        }

    @torch.inference_mode()
    def evaluate(name: str) -> dict[str, Any]:
        model.eval()
        texts = [tok.apply_chat_template(s["messages"][:-1], tokenize=False, add_generation_prompt=True) for s in dev_rows]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        answers = [""] * len(texts)
        for k in range(0, len(order), 8):
            idx = order[k : k + 8]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False).to(0)
            with torch.autocast("cuda", dtype=dtype):
                out = model.generate(**enc, max_new_tokens=48, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            for i, ans in zip(idx, tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)):
                answers[i] = ans
        model.train()
        result = score(dev_rows, answers)
        (args.out_dir / f"dev_{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        with (args.out_dir / f"dev_{name}_answers.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps({"id": s["id"], "label": s["label"], "answer": a}, ensure_ascii=False) + "\n" for s, a in zip(dev_rows, answers))
        print(name, json.dumps(result, ensure_ascii=False), flush=True)
        return result

    class ScoreEachEpoch(TrainerCallback):
        def on_epoch_end(self, targs, state, control, **kwargs):
            name = f"epoch{round(state.epoch)}"
            model.save_pretrained(args.out_dir / name)
            evaluate(name)

    steps = max(1, len(train) // (args.batch_size * args.grad_accum)) * args.epochs
    trainer = Trainer(
        model=model,
        train_dataset=train,
        data_collator=collate,
        callbacks=[ScoreEachEpoch()],
        args=TrainingArguments(
            output_dir=str(args.out_dir / "trainer"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=max(1, steps // 20),
            max_grad_norm=0.3,
            optim="adamw_torch",
            bf16=dtype == torch.bfloat16,
            fp16=dtype == torch.float16,
            activation_checkpointing=True,
            activation_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=10,
            save_strategy="epoch",
            save_total_limit=1,
            remove_unused_columns=False,
            report_to="none",
            seed=args.seed,
        ),
    )

    if not (args.out_dir / "dev_epoch0.json").exists():
        evaluate("epoch0")
    resume = any((args.out_dir / "trainer").glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume)
    (args.out_dir / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")

    results = {e: json.loads((args.out_dir / f"dev_epoch{e}.json").read_text(encoding="utf-8")) for e in range(args.epochs + 1)}
    best = max(range(1, args.epochs + 1), key=lambda e: results[e]["macro_f1_4"])
    shutil.copytree(args.out_dir / f"epoch{best}", args.out_dir / "best", dirs_exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    summary = {"best_epoch": best, "config": config, "repeat": REPEAT, "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), "dev": results}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"best epoch {best}; before training {results[0]['macro_f1_4']}, after {results[best]['macro_f1_4']}; peak VRAM {summary['peak_vram_gb']} GB")


if __name__ == "__main__":
    main()
