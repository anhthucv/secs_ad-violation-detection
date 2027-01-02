"""Build chat data to fine-tune Qwen for the Tier-B verdict: claim + numbered law passages -> label + law numbers.

Each claim goes through the same first step as TIER_B_RAG_MODE=behavior (base Qwen names the behaviour, then laws are
looked up), so training sees the contexts it will get at inference. As in RAFT, a violation whose lookup missed the right
law gets that law in place of a distractor. Test posts are never read into the output.

Run where both the RAG service and the vLLM server are reachable:
    TIER_B_RAG_MODE=behavior python -m ai.stage5.build_qwen_sft --gold G.csv --law-refs L.csv --splits split_ids.json \
        --rag-url http://127.0.0.1:8010 --vllm-base-url http://127.0.0.1:8001/v1
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ai.rag.hybrid_retriever import HybridLegalRetriever
from ai.stage5.tier_b_agent import LABEL_CODES, NO_LAW, TierBAgent, build_messages

anonymize = importlib.import_module("dataset.scripts.4_anonymize").anonymize


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select_rows(gold: list[dict[str, str]], splits: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Unique valid claims per split; train drops texts also found outside train and texts labelled two ways."""
    train_posts, dev_posts = set(splits["train"]), set(splits["dev"])
    valid = [r for r in gold if r["annotator"] in LABEL_CODES and r["claim_text"].strip()]
    labels = defaultdict(set)
    for r in valid:
        labels[_norm(r["claim_text"])].add(r["annotator"])
    outside = {_norm(r["claim_text"]) for r in gold if r["post_id"] not in train_posts}
    train, dev = {}, {}
    for r in valid:
        key = _norm(r["claim_text"])
        if r["post_id"] in train_posts and key not in outside and len(labels[key]) == 1:
            train.setdefault(key, r)
        elif r["post_id"] in dev_posts:
            dev.setdefault(key, r)
    return {"train": list(train.values()), "dev": list(dev.values())}


def make_sample(
    row: dict[str, str], evidence_ids: list[str], codes: list[str], gold_laws: list[str], law_text: dict[str, str], *, train: bool
) -> dict[str, Any] | None:
    code = LABEL_CODES[row["annotator"]]
    ids = list(evidence_ids)
    rng = random.Random(f"{row['post_id']}|{row['claim_id']}")
    if train and code not in NO_LAW:
        if not gold_laws:
            return None  # a violation without a known law would teach uncited verdicts
        if not set(ids) & set(gold_laws):
            ids[-1:] = [gold_laws[0]]
    if train:
        rng.shuffle(ids)
    cited = [] if code in NO_LAW else [i for i, d in enumerate(ids, 1) if d in gold_laws]
    claim = anonymize(row["claim_text"].strip())[0]
    messages = build_messages(claim, row["product_category"], codes, [law_text[d] for d in ids])
    messages.append({"role": "assistant", "content": json.dumps({"nhan": code, "dieu_luat": cited})})
    return {
        "id": f"{row['post_id']}|{row['claim_id']}",
        "label": code,
        "law_ids": ids,
        "gold_laws": [] if code in NO_LAW else gold_laws,
        "messages": messages,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--law-refs", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--rag-url", required=True)
    ap.add_argument("--vllm-base-url", required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("ai/outputs/qwen_sft"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    agent = TierBAgent(
        retriever=HybridLegalRetriever(), rag_url=args.rag_url, vllm_base_url=args.vllm_base_url, max_tokens=512, reasoning_effort="off"
    )
    if agent.rag_mode != "behavior":
        raise SystemExit("Set TIER_B_RAG_MODE=behavior before running.")
    law_text = {i: c["index_text"] for i, c in agent._law_by_id.items()}
    refs = {(r["post_id"], r["claim_id"]): [x for x in r["law_refs"].split("; ") if x] for r in _read_csv(args.law_refs)}
    rows = select_rows(_read_csv(args.gold), json.loads(args.splits.read_text(encoding="utf-8")))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "lookup_cache.jsonl"  # lets an interrupted run continue
    cache = {}
    if cache_path.exists():
        cache = {x["id"]: x for x in map(json.loads, cache_path.read_text(encoding="utf-8").splitlines())}

    def lookup(row: dict[str, str]) -> dict[str, Any]:
        key = f"{row['post_id']}|{row['claim_id']}"
        if key in cache:
            return cache[key]
        claim = anonymize(row["claim_text"].strip())[0]
        rag, found, _ = agent._lookup_by_behavior(row, claim)
        return {"id": key, "laws": [e["doc_id"] for e in rag["evidences"]], "codes": found["hanh_vi"]}

    todo = [r for split in rows.values() for r in split]
    with cache_path.open("a", encoding="utf-8", newline="\n") as f, ThreadPoolExecutor(args.workers) as pool:
        for n, hit in enumerate(pool.map(lookup, todo), 1):
            if hit["id"] not in cache:
                cache[hit["id"]] = hit
                f.write(json.dumps(hit, ensure_ascii=False) + "\n")
                f.flush()
            if n % 200 == 0:
                print(f"{n}/{len(todo)}", flush=True)

    for split, items in rows.items():
        samples = []
        for r in items:
            hit, key = cache[f"{r['post_id']}|{r['claim_id']}"], (r["post_id"], r["claim_id"])
            samples.append(make_sample(r, hit["laws"], hit["codes"], refs.get(key, []), law_text, train=split == "train"))
        kept = [s for s in samples if s]
        with (args.out_dir / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in kept)
        print(split, len(kept), "skipped", len(samples) - len(kept), dict(Counter(s["label"] for s in kept)))


if __name__ == "__main__":
    main()
