"""Study evidence and human-proposed applicability, with independent reviews."""
import json
import re

from . import law
from .substance import name_key

STANCES = ("SUPPORTS", "REFUTES", "INSUFFICIENT")
STUDY_FIELDS = ("unii", "mention", "use", "stance", "quote", "context")
CLAIM_FIELDS = ("use", "advertised_claim", "scope", "condition", "exception", "quote")
MAPPING_FIELDS = ("pmid", "text", "chunk_id", "doc_id", "version", "withdrawn")


def read_pubmed(path, mapping_path):
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if (not isinstance(mapping, dict) or set(mapping) - set(MAPPING_FIELDS) or not {"pmid", "text"} <= mapping.keys()
            or not all(law.nonblank(value) for value in mapping.values())):
        raise ValueError("invalid field mapping; pmid and text are required")
    rows = {}
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                item = {}
                for field, dotted in mapping.items():
                    value = raw
                    for key in dotted.split("."):
                        value = value[key]
                    item[field] = value
                pmid = str(item["pmid"])
                if not re.fullmatch(r"[1-9][0-9]*", pmid) or not law.nonblank(item["text"]):
                    raise ValueError("invalid PMID or source text")
                if type(item.get("withdrawn", False)) is not bool:
                    raise ValueError("withdrawn must be boolean")
                identifier = item.get("chunk_id", pmid)
                doc = item.get("doc_id", pmid)
                version = item.get("version")
                if (not law.nonblank(identifier) or not law.nonblank(doc) or identifier in rows
                        or (version is not None and type(version) not in (str, int))):
                    raise ValueError("invalid or duplicate source identifier/version")
                rows[identifier] = {"pmid": pmid, "chunk_id": identifier, "doc_id": doc,
                                    "citation": f"PMID {pmid}", "text": item["text"],
                                    "version": str(version) if version is not None else law.digest(item["text"]),
                                    "withdrawn": item.get("withdrawn", False)}
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not rows:
        raise ValueError("empty PubMed export")
    return rows


def study_issues(rows):
    return {key: "withdrawn" for key, row in rows.items() if row["withdrawn"]}


def study_validator(ingredients):
    by_name = {}
    for item in ingredients:
        for name in item["name_keys"]:
            by_name.setdefault(name, set()).add(item["unii"])

    def validate(item, row):
        validate_fields(item, STUDY_FIELDS, row, ("unii", "mention", "use"))
        if item["stance"] not in STANCES:
            raise ValueError("invalid study stance")
        mention = name_key(item["mention"])
        if by_name.get(mention) != {item["unii"]} or item["mention"] not in item["quote"]:
            raise ValueError("ingredient mention lacks a unique known UNII or is absent from quote")
        if item["context"] and item["context"] not in row["text"]:
            raise ValueError("study context must be quoted from source")
        return item
    return validate


def validate_fields(item, fields, row, required):
    if (not isinstance(item, dict) or set(item) != set(fields)
            or not all(isinstance(value, str) for value in item.values())
            or not all(law.nonblank(item[k]) for k in (*required, "quote"))
            or item["quote"] not in row["text"]):
        raise ValueError("invalid evidence fields or non-verbatim quote")


def study_parser(validate):
    def parse(content, row):
        payload = json.loads(content)
        if not isinstance(payload, dict) or set(payload) != {"triples"} or not isinstance(payload["triples"], list):
            raise ValueError("expected triples[]")
        proposals = [validate(item, row) for item in payload["triples"]]
        return list({law.digest(item): item for item in proposals}.values())
    return parse


def study_input(row, ingredients):
    # Give the model only exact alias candidates found in the source.
    text = name_key(row["text"])
    candidates = {}
    for item in ingredients:
        names = sorted(name for name in item["name_keys"]
                       if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text))
        if names:
            candidates[item["unii"]] = names
    return {**row, "candidates": candidates}


def validate_claim(item, row):
    validate_fields(item, CLAIM_FIELDS, row, ("use", "advertised_claim", "scope"))
    if item["scope"] not in law.SCOPES or (row["scope"] != "chung" and item["scope"] != row["scope"]):
        raise ValueError("claim scope is incompatible with approved law")
    for key in ("condition", "exception", "quote"):
        if item[key] != row[key]:
            raise ValueError(f"{key} must match the approved legal assertion")
    return item


def legal_sources(legal_plan):
    return {item["id"]: item for _, batch in legal_plan for item in batch}


def add_claims(path, proposals, approved_law):
    pending = {}
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if set(item) != {"assertion_id", "use", "advertised_claim", "scope"}:
                    raise ValueError("invalid claim fields")
                assertion_id = item.pop("assertion_id")
                law_item = approved_law[assertion_id]
                chunk, assertion = law_item["chunk"], law_item["assertion"]
                row = {key: chunk[key] for key in ("doc_id", "chunk_id", "citation", "text")}
                row.update(scope=law_item["scope"], assertion_id=assertion_id)
                row.update({key: assertion[key] for key in ("condition", "exception", "quote")})
                triple = validate_claim({**item, **{key: row[key] for key in ("quote", "condition", "exception")}}, row)
                identifier = law.digest([assertion_id, triple])
                pending[identifier] = {"source": row, "proposals": {identifier: {"original": triple, "history": []}}}
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: invalid claim or inactive legal assertion: {exc}") from exc
    before = len(proposals)
    for key, entry in pending.items():
        proposals.setdefault(key, entry)
    return len(proposals) - before


def current_claims(proposals, approved_law):
    return [entry for entry in proposals.values() if entry["source"]["assertion_id"] in approved_law]


def approved(entries, validate):
    for entry in entries:
        for proposal in (entry["proposals"] or {}).values():
            if not proposal["history"] or proposal["history"][-1]["status"] != "APPROVED":
                continue
            decision = proposal["history"][-1]
            if not law.nonblank(decision["reviewer"]) or not law.nonblank(decision["reviewed_at"]):
                raise ValueError("approval lacks review metadata")
            yield entry, validate(decision["triple"], entry["source"]), decision


def plan(studies, claims, validate):
    research, applicability = {}, {}
    for entry, triple, decision in approved(studies, validate):
        row = entry["source"]
        use_key = name_key(triple["use"])
        identifier = law.digest([row["chunk_id"], entry["content_hash"], triple])
        research[identifier] = {"id": identifier, "use_key": use_key, **triple,
                                **{key: row[key] for key in ("pmid", "doc_id", "chunk_id", "version", "text")},
                                "content_hash": entry["content_hash"], **approval(decision)}
    for entry, triple, decision in approved(claims, validate_claim):
        assertion_id = entry["source"]["assertion_id"]
        identifier = law.digest([assertion_id, triple])
        applicability[identifier] = {"id": identifier, "use_key": name_key(triple["use"]),
                                     "assertion_id": assertion_id, **triple, **approval(decision)}
    return list(research.values()), list(applicability.values())


def approval(decision):
    return {key: decision[key] for key in ("status", "reviewer", "reviewed_at", "note")}
