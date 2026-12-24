"""T16 source validation, extraction and review state."""
import csv
import hashlib
import json
import math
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
LEGAL_INPUT_FIELDS = ("text", "doc_id", "so_hieu", "kind", "citation", "dieu_title", "product_scope")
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
    if not nonblank(triple["object"]):
        raise ValueError("empty object")
    if not nonblank(triple["quote"]):
        raise ValueError("empty quote")
    if triple["quote"] not in row["text"]:
        raise ValueError("quote absent from source")
    for key in ("condition", "exception"):
        if triple[key] and (not nonblank(triple[key]) or triple[key] not in triple["quote"]):
            raise ValueError(f"{key} must be quoted within evidence")
    if triple["relation"] == "PERMITS_IF" and not triple["condition"]:
        raise ValueError("conditional permission requires a condition")
    return triple


def parse_completion(content, row):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"JSON parse: duplicate key {key!r}")
            result[key] = value
        return result

    if not isinstance(content, str):
        raise ValueError("JSON parse: expected text content")
    try:
        payload = json.loads(content, object_pairs_hook=unique_keys)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON parse: {exc}") from exc
    if not isinstance(payload, dict) or set(payload) != {"triples"} or not isinstance(payload["triples"], list):
        raise ValueError("JSON schema: expected an object containing triples[]")
    unique = {}
    for index, item in enumerate(payload["triples"]):
        try:
            triple = validate_triple(item, row)
        except ValueError as exc:
            raise ValueError(f"validate triples[{index}]: {exc}") from exc
        unique[digest(triple)] = triple
    return list(unique.values())


def vllm_client(fields=FIELDS, enums=None, prompt_file="legal_prompt.txt",
                input_fields=LEGAL_INPUT_FIELDS, schema_name="legal_triples"):
    legal = schema_name == "legal_triples"
    base, model = (os.environ.get(name, "").strip() for name in ("VLLM_BASE_URL", "VLLM_MODEL"))
    if not base or not model:
        raise ValueError("VLLM_BASE_URL and VLLM_MODEL are required")
    timeout = float(os.environ.get("VLLM_TIMEOUT", "60"))
    fetch_options = {}
    if legal:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("VLLM_TIMEOUT must be positive and finite")
        token_cap = int(os.environ.get("VLLM_LEGAL_MAX_TOKENS", "4096"))
        if token_cap < 1:
            raise ValueError("VLLM_LEGAL_MAX_TOKENS must be positive")
        fetch_options = {"retry_incomplete": True, "include_error_detail": True}
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    models = fetch_json(Request(base.rstrip("/") + "/models", headers=headers), min(10, timeout), **fetch_options)
    model_info = next((item for item in models.get("data", []) if item.get("id") == model), None)
    if model_info is None:
        raise ValueError("configured model is absent from /models")
    if legal:
        context_limit = legal_context_limit(model_info)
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
        def request_completion():
            return fetch_json(Request(base.rstrip("/") + "/chat/completions",
                                      json.dumps(payload).encode(), headers), timeout, **fetch_options)

        if legal:
            return legal_completion(payload, request_completion, token_cap, context_limit)
        reply = request_completion()
        choice = reply["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("vLLM response incomplete")
        return choice["message"]["content"]
    return extract


def legal_context_limit(model_info):
    """Use only a context length reported by the server or configured by its operator."""
    limits = []
    advertised = model_info.get("max_model_len")
    if type(advertised) is int and advertised > 1:
        limits.append(advertised)
    configured = os.environ.get("VLLM_MAX_MODEL_LEN", "").strip()
    if configured:
        value = int(configured)
        if value < 2:
            raise ValueError("VLLM_MAX_MODEL_LEN must leave room for prompt and output")
        limits.append(value)
    return min(limits) if limits else None


def legal_completion(payload, request_completion, token_cap, context_limit=None):
    if context_limit is not None:
        token_cap = min(token_cap, context_limit - 1)
    payload["max_tokens"] = min(payload["max_tokens"], token_cap)
    while True:
        try:
            reply = request_completion()
        except (ValueError, OSError, RuntimeError) as exc:
            raise RuntimeError(f"vLLM completion request (max_tokens={payload['max_tokens']}): {exc}") from exc
        try:
            choice = reply["choices"][0]
            reason = choice["finish_reason"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("vLLM response: missing choice or finish_reason") from exc
        if reason == "length":
            usage = reply.get("usage")
            prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
            if context_limit is not None and type(prompt_tokens) is int and prompt_tokens > 0:
                token_cap = min(token_cap, context_limit - prompt_tokens)
            if payload["max_tokens"] < token_cap:
                payload["max_tokens"] = min(payload["max_tokens"] * 2, token_cap)
                continue
            raise ValueError(f"vLLM response: finish_reason='length', max_tokens={payload['max_tokens']}, "
                             f"context_limit={context_limit}, prompt_tokens={prompt_tokens}")
        if reason != "stop":
            raise ValueError(f"vLLM response: finish_reason={reason!r}, max_tokens={payload['max_tokens']}")
        try:
            content = choice["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ValueError("vLLM response: missing message content") from exc
        if not nonblank(content):
            raise ValueError("vLLM response: empty or non-text message content")
        return content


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


def extract_chunks(rows, issues, state, save, client, limit=None, removals=(), parse=parse_completion,
                   *, record_errors=False):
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
        content = None
        try:
            content = client(entry["source"])
            triples = parse(content, entry["source"])
        except (ValueError, OSError, IndexError, KeyError, TypeError, RuntimeError) as exc:
            counts["errors"][identifier] = str(exc)
            if record_errors:
                error = {"message": str(exc), "type": type(exc).__name__, "at": timestamp()}
                if isinstance(content, str):
                    error["response_content"] = content
                entry["last_extraction_error"] = error
                save()
            continue
        entry["proposals"] = {digest([entry["revision"], triple]): {"original": triple, "history": []}
                              for triple in triples}
        if record_errors:
            entry.pop("last_extraction_error", None)
        counts["extracted"] += 1
        save()
    return counts


def legal_outcomes(rows, issues, state, errors):
    outcomes = {}
    for identifier in rows:
        entry = state["chunks"][identifier]
        proposals = entry["proposals"]
        if identifier in issues:
            outcomes[identifier] = {"status": "QUARANTINED", "reasons": issues[identifier]}
        elif identifier in errors:
            error = entry["last_extraction_error"]
            outcomes[identifier] = {"status": "ERROR", **{key: error[key] for key in ("message", "type", "at")},
                                    "response_saved": "response_content" in error}
        elif proposals is None:
            outcomes[identifier] = {"status": "NOT_ATTEMPTED"}
        else:
            outcomes[identifier] = {"status": "PROPOSALS" if proposals else "NO_PROPOSALS",
                                    "proposal_count": len(proposals)}
    return outcomes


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
            if fields == FIELDS and spreadsheet_value(row["source_text"]) != chunk["text"]:
                raise ValueError("review source_text has been edited")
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
