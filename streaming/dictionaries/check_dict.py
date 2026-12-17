"""Run the pipeline's own validators + matcher over a JSONL. Usage (from repo root):
check_dict.py <posts.jsonl>                  # stats
check_dict.py <posts.jsonl> <phrase_id>      # 20 random contexts of one phrase
check_dict.py <posts.jsonl> sample           # 30 random candidates + 30 non-candidates"""
import collections, json, random, sys
from pathlib import Path

sys.path.insert(0, ".")
from streaming.dictionary import file_payload, parse_snapshot
from streaming.normalization import normalize, obfuscated
from streaming.phrases import match_phrases

sys.stdout.reconfigure(encoding="utf-8")
snap = parse_snapshot(file_payload(Path("streaming/dictionaries/dictionary-v1.json")))
ids = {p.id for p, _ in snap.phrases}
rule = set(json.loads(Path("streaming/dictionaries/candidate-rule-v1.json").read_text("utf-8"))["phrase_ids"])
assert rule <= ids, f"rule IDs missing from dictionary: {rule - ids}"

hits, cand, dotted, n, rows = collections.Counter(), 0, 0, 0, []
for line in open(sys.argv[1], encoding="utf-8"):
    n += 1
    post = json.loads(line)
    text = normalize(post.get("post_text") or "", snap.replacements)
    matches = match_phrases(text, snap.phrases)
    found = {m["phrase_id"] for m in matches}
    hits.update(found)
    dotted += obfuscated(text)
    picked = bool(found & rule) or obfuscated(text)  # same routing as streaming/candidates.py
    cand += picked
    rows.append((post["post_id"], text, matches, picked))


def show(post_id, text, matches, limit=3):
    print(f"--- {post_id}")
    for m in matches[:limit]:
        context = text[max(0, m["start"] - 80):m["end"] + 80].replace("\n", " ")
        print(f"  [{m['phrase_id']}] ...{context}...".replace(m["text"], f"<<{m['text']}>>", 1))
    if not matches:
        print("  " + text[:300].replace("\n", " "))


random.seed(0)  # same sample every run, so a reviewer can re-open it
if len(sys.argv) > 2 and sys.argv[2] == "sample":
    for label, picked in (("CANDIDATE", True), ("NOT CANDIDATE", False)):
        print(f"\n===== {label} =====")
        pool = [r for r in rows if r[3] == picked]
        for post_id, text, matches, _ in random.sample(pool, min(30, len(pool))):
            show(post_id, text, [m for m in matches if m["phrase_id"] in rule] or matches)
    sys.exit()
if len(sys.argv) > 2:
    pool = [r for r in rows if any(m["phrase_id"] == sys.argv[2] for m in r[2])]
    for post_id, text, matches, _ in random.sample(pool, min(20, len(pool))):
        show(post_id, text, [m for m in matches if m["phrase_id"] == sys.argv[2]], 1)
    sys.exit(f"{len(pool)} posts match {sys.argv[2]}" if pool else f"no post matches {sys.argv[2]}")
print(f"phrases={len(ids)} rule={len(rule)} candidate={cand}/{n} = {cand / n:.1%} (obfuscated={dotted})")
for pid, c in hits.most_common(25):
    print(f"{c:5} {pid}{'' if pid in rule else '  (not in rule)'}")
print("never matched:", len(ids - hits.keys()))
