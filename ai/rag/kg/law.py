"""T16 source validation, extraction and review state."""
import csv
import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.request import Request
from uuid import uuid4
import fcntl

from .http import fetch_json

LAW_PATH = Path(__file__).resolve().parents[1] / "data/law_chunks.jsonl"
SCOPES = ("chung", "thuc_pham", "my_pham")
RELATIONS = ("PROHIBITS", "REQUIRES", "PERMITS_IF")
FIELDS = ("subject", "relation", "object", "condition", "exception", "quote")
MARKER = re.compile(r"(?<!\w)(\d+)\.(?=[^\W\d_]|\()")
MERGED_LIST = ("nd-342-2025", "3")  # T15's intentionally consolidated catalogue


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(value, out, ensure_ascii=False, indent=2)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def read_chunks(path, *, mock=False):
    rows = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            for field in ("chunk_id", "doc_id", "so_hieu", "kind", "dieu", "dieu_title",
                          "product_scope", "effective_from", "citation", "text", "index_text"):
                if not nonblank(row[field]):
                    raise ValueError(f"invalid {field}")
            kinds = ("fixture",) if mock else ("luat", "nghi_dinh", "xu_phat", "thong_tu")
            if row["kind"] not in kinds:
                raise ValueError("source kind incompatible with workspace")
            article, clause, point = row["dieu"], row["khoan"], row["diem"]
            if not re.fullmatch(r"[0-9]+[a-z]?", article):
                raise ValueError("invalid article")
            if clause is not None and (not isinstance(clause, str) or not re.fullmatch(r"[0-9]+", clause)):
                raise ValueError("invalid clause")
            if point is not None and (not clause or not isinstance(point, str) or not re.fullmatch(r"[a-zđ]", point)):
                raise ValueError("invalid point")
            identifier = f"{row['doc_id']}:d{article}"
            citation = f"Điều {article}"
            if clause:
                identifier += f":k{clause}"
                citation += f" khoản {clause}"
            if point:
                identifier += f":{point}"
                citation += f" điểm {point}"
            if identifier != row["chunk_id"] or identifier in rows or citation != row["citation"]:
                raise ValueError("duplicate ID or inconsistent citation")
            if (row["product_scope"] not in SCOPES or not isinstance(row["amended_by"], list)
                    or not all(nonblank(item) for item in row["amended_by"])):
                raise ValueError("invalid law metadata")
            date.fromisoformat(row["effective_from"])
            rows[identifier] = row
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError(f"{path}: empty law input")
    return rows


def quarantine(rows):
    issues = {}
    for identifier, row in rows.items():
        if (row["doc_id"], row["dieu"]) == MERGED_LIST and row["khoan"] is None:
            continue
        reasons = [
            f"possible embedded clause at offset {match.start()}: {match.group()}"
            for match in MARKER.finditer(row["text"])
            if match.start() == 0 or row["text"][:match.start()].rstrip().endswith((".", ";", ":", "!", "?"))
        ]
        if reasons:
            issues[identifier] = reasons
    return issues


def source_hash(row):
    return digest({key: value for key, value in row.items() if key != "index_text"})


def validate_triple(triple, row):
    if (not isinstance(triple, dict) or set(triple) != set(FIELDS)
            or not all(isinstance(value, str) for value in triple.values())):
        raise ValueError("triple must contain exactly the six string fields")
    if triple["subject"] not in SCOPES or triple["relation"] not in RELATIONS:
        raise ValueError("invalid product scope or relation")
    if row["product_scope"] != "chung" and triple["subject"] != row["product_scope"]:
        raise ValueError("scope conflicts with T15 metadata")
    if not all(nonblank(triple[key]) for key in ("object", "quote")) or triple["quote"] not in row["text"]:
        raise ValueError("empty object or quote absent from source")
    for key in ("condition", "exception"):
        if triple[key] and (not nonblank(triple[key]) or triple[key] not in triple["quote"]):
            raise ValueError(f"{key} must be quoted within evidence")
    if triple["relation"] == "PERMITS_IF" and not triple["condition"]:
        raise ValueError("conditional permission requires a condition")
    return triple


def parse_completion(content, row):
    payload = json.loads(content)
    if not isinstance(payload, dict) or set(payload) != {"triples"} or not isinstance(payload["triples"], list):
        raise ValueError("expected an object containing triples[]")
    unique = {}
    for item in payload["triples"]:
        triple = validate_triple(item, row)
        unique[digest(triple)] = triple
    return list(unique.values())


def vllm_client(fields=FIELDS, enums=None, prompt_file="legal_prompt.txt",
                input_fields=("text", "dieu_title", "product_scope"), schema_name="legal_triples"):
    base, model = (os.environ.get(name, "").strip() for name in ("VLLM_BASE_URL", "VLLM_MODEL"))
    if not base or not model:
        raise ValueError("VLLM_BASE_URL and VLLM_MODEL are required")
    timeout = float(os.environ.get("VLLM_TIMEOUT", "60"))
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    models = fetch_json(Request(base.rstrip("/") + "/models", headers=headers), min(10, timeout))
    if model not in [item.get("id") for item in models.get("data", [])]:
        raise ValueError("configured model is absent from /models")
    properties = {key: {"type": "string"} for key in fields}
    for key, values in (enums or {"subject": SCOPES, "relation": RELATIONS}).items():
        properties[key]["enum"] = list(values)
    schema = {"type": "object", "additionalProperties": False, "required": ["triples"],
              "properties": {"triples": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False, "required": list(fields),
                  "properties": properties}}}}
    prompt = Path(__file__).with_name(prompt_file).read_text(encoding="utf-8")

    def extract(row):
        payload = {"model": model, "temperature": 0, "max_tokens": 1024,
                   "messages": [{"role": "system", "content": prompt},
                                {"role": "user", "content": json.dumps({
                                    key: row[key] for key in input_fields
                                }, ensure_ascii=False)}],
                   "response_format": {"type": "json_schema", "json_schema": {
                       "name": schema_name, "strict": True, "schema": schema}}}
        reply = fetch_json(Request(base.rstrip("/") + "/chat/completions",
                                   json.dumps(payload).encode(), headers), timeout)
        choice = reply["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("vLLM response incomplete")
        return choice["message"]["content"]
    return extract


@contextmanager
def workspace(path, mode):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state_path = path / "state.json"
        state = (json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists()
                 else {"mode": mode, "chunks": {}, "retired": []})
        if state["mode"] != mode:
            raise ValueError("workspace mode mismatch")
        yield state, lambda: atomic_json(state_path, state)


def extract_chunks(rows, issues, state, save, client, limit=None, removals=(), parse=parse_completion):
    current = state["chunks"]
    if any(identifier not in current or identifier in rows for identifier in removals):
        raise ValueError("each removal must be tracked and absent from the supplied snapshot")
    for identifier in removals:
        retired = current.pop(identifier)
        state["retired"].append(retired)
    counts = {"quarantined": len(issues), "unchanged": 0, "extracted": 0, "errors": {}}
    for identifier, row in rows.items():
        checksum = source_hash(row)
        entry = current.get(identifier)
        blocked = identifier in issues
        if entry and (entry["content_hash"] != checksum or entry["blocked"] != blocked):
            state["retired"].append(entry)
            del current[identifier]
            entry = None
        if entry is None:
            current[identifier] = {"source": row, "content_hash": checksum, "blocked": blocked,
                                   "revision": uuid4().hex, "proposals": None}
    save()
    attempted = 0
    for identifier in rows:
        entry = current[identifier]
        if entry["blocked"]:
            continue
        if entry["proposals"] is not None:
            counts["unchanged"] += 1
            continue
        if limit is not None and attempted >= limit:
            continue
        attempted += 1
        try:
            triples = parse(client(entry["source"]), entry["source"])
        except (ValueError, OSError, IndexError, KeyError, TypeError, RuntimeError) as exc:
            counts["errors"][identifier] = str(exc)
            continue
        entry["proposals"] = {digest([entry["revision"], triple]): {"original": triple, "history": []}
                              for triple in triples}
        counts["extracted"] += 1
        save()
    return counts


def current_entries(rows, state, issues=None):
    if issues is None:
        issues = quarantine(rows)
    for identifier, entry in state["chunks"].items():
        if (identifier in rows and identifier not in issues and not entry["blocked"]
                and source_hash(rows[identifier]) == entry["content_hash"]):
            yield entry


REVIEW_COLUMNS = ("proposal_id", "review_version", "doc_id", "chunk_id", "citation", "source_text", *FIELDS,
                  "status", "reviewer", "note")


def review_columns(fields):
    return (*REVIEW_COLUMNS[:6], *fields, *REVIEW_COLUMNS[-3:])


def spreadsheet_text(value):
    return "'" + value if value.startswith("'") or value.lstrip().startswith(("=", "+", "-", "@")) else value


def spreadsheet_value(value):
    if value.startswith("'") and spreadsheet_text(value[1:]) == value:
        return value[1:]
    return value


def export_reviews(path, entries, fields=FIELDS):
    columns = review_columns(fields)
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, columns)
        writer.writeheader()
        for entry in entries:
            row = entry["source"]
            for proposal_id, proposal in (entry["proposals"] or {}).items():
                latest = proposal["history"][-1] if proposal["history"] else {}
                writer.writerow({"proposal_id": proposal_id, "review_version": len(proposal["history"]),
                                 **{key: row[key] for key in ("doc_id", "chunk_id", "citation")},
                                 "source_text": spreadsheet_text(row["text"]),
                                 **{key: spreadsheet_text(value) for key, value in
                                    latest.get("triple", proposal["original"]).items()},
                                 "status": latest.get("status", "PENDING"),
                                 "reviewer": spreadsheet_text(latest.get("reviewer", "")),
                                 "note": spreadsheet_text(latest.get("note", ""))})


def apply_reviews(path, entries, fields=FIELDS, validate=validate_triple):
    columns = review_columns(fields)
    proposals = {proposal_id: (entry["source"], proposal)
                 for entry in entries for proposal_id, proposal in (entry["proposals"] or {}).items()}
    updates = []
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(columns):
            raise ValueError("unexpected review CSV columns")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"incomplete review CSV row at line {reader.line_num}")
            identifier = row["proposal_id"]
            if identifier in seen or identifier not in proposals:
                raise ValueError(f"duplicate, stale or unknown proposal: {identifier}")
            seen.add(identifier)
            chunk, proposal = proposals[identifier]
            if any(row[key] != chunk[key] for key in ("doc_id", "chunk_id", "citation")):
                raise ValueError("review source metadata has been edited")
            status = row["status"].strip().upper()
            if status == "PENDING":
                continue
            if status not in ("APPROVED", "REJECTED") or not row["reviewer"].strip():
                raise ValueError("decision requires APPROVED or REJECTED and a reviewer")
            triple = {key: spreadsheet_value(row[key]) for key in fields}
            if status == "APPROVED":
                validate(triple, chunk)
            decision = {"status": status, "triple": triple, "reviewer": spreadsheet_value(row["reviewer"]).strip(),
                        "note": spreadsheet_value(row["note"]).strip()}
            history = proposal["history"]
            if not history or any(history[-1][key] != value for key, value in decision.items()):
                if row["review_version"] != str(len(history)):
                    raise ValueError(f"stale review decision: {identifier}. Export a fresh CSV")
                updates.append((history, {**decision, "reviewed_at": timestamp()}))
    for history, decision in updates:
        history.append(decision)
    return len(updates)
