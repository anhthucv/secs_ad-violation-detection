"""Lookup and normalize only the requested openFDA Substance records."""
import json
import os
import re
import unicodedata
from urllib.parse import urlencode
from urllib.request import Request

from .http import fetch_json
from .law import atomic_json, digest, nonblank, timestamp

ENDPOINT = "https://api.fda.gov/other/substance.json"
UNII = re.compile(r"[A-Z0-9]{10}")


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).split())


def name_key(value):
    return normalize(value).casefold()


def parse_record(record, envelope, query):
    if not isinstance(record, dict):
        return None
    unii = record.get("unii")
    if not isinstance(unii, str) or not UNII.fullmatch(unii.upper()):
        return None
    names = record.get("names")
    if not isinstance(names, list):
        return None
    name_rows = [item for item in names if isinstance(item, dict) and nonblank(item.get("name"))]
    if not name_rows:
        return None
    name_rows.sort(key=lambda item: (item.get("display_name") is not True,
                                    item.get("preferred") is not True, name_key(item["name"])))
    primary = normalize(name_rows[0]["name"])
    aliases = {}
    for item in name_rows:
        value = normalize(item["name"])
        if name_key(value) != name_key(primary):
            aliases.setdefault(name_key(value), value)
    return {"unii": unii.upper(), "name": primary, "aliases": sorted(aliases.values()),
            "name_keys": sorted({name_key(primary), *aliases}),
            "source": {"id": digest(record), "provider": "openFDA Substance",
                       "url": ENDPOINT + "?" + urlencode({"search": f'unii:"{unii.upper()}"'}),
                       "uuid": record.get("uuid") if nonblank(record.get("uuid")) else None,
                       "version": str(record["version"]) if isinstance(record.get("version"), (str, int)) else None,
                       "last_updated": envelope["meta"].get("last_updated"),
                       "retrieved_at": envelope["retrieved_at"], "query": query}}


def variants(name):
    if name.startswith("UNII:"):
        code = name.removeprefix("UNII:").upper()
        if not UNII.fullmatch(code):
            raise ValueError("invalid UNII query")
        return [f'unii:"{code}"']
    return [f'names.name:"{value}"' for value in dict.fromkeys((name, name.upper(), name.title(), name.lower()))]


def response(search, cache_dir, refresh):
    # Expression-sensitive cache. Legacy name-casefold 404s are never reused.
    path = cache_dir / (digest(["openfda-v2", search]) + ".json")
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    params = {"search": search, "limit": 100}
    if key := os.environ.get("OPENFDA_API_KEY"):
        params["api_key"] = key
    try:
        result = fetch_json(Request(ENDPOINT + "?" + urlencode(params)))
    except RuntimeError as exc:
        if str(exc) == "HTTP 404":
            return {"meta": {"results": {"total": 0}}, "results": []}
        raise
    if not isinstance(result.get("results"), list) or not isinstance(result.get("meta"), dict):
        raise ValueError("invalid openFDA response")
    envelope = {**result, "retrieved_at": timestamp()}
    atomic_json(path, envelope)
    return envelope


def lookup(names, cache_dir, refresh=False):
    names = list(dict.fromkeys(normalize(item) for item in names if nonblank(item)))
    report, substances, responses = {}, {}, {}
    for name in names:
        if len(name) > 200 or any(char in name for char in ('"', "\\")):
            raise ValueError(f"invalid substance lookup name: {name!r}")
        matches, unresolved, incomplete = {}, False, False
        searches = variants(name)
        try:
            for search in searches:
                if search not in responses:
                    responses[search] = response(search, cache_dir, refresh)
                envelope = responses[search]
                records = envelope["results"]
                total = envelope["meta"].get("results", {}).get("total")
                incomplete |= type(total) is not int or total != len(records)
                for record in records:
                    parsed = parse_record(record, envelope, name)
                    if parsed is None:
                        unresolved = True
                        continue
                    unii = parsed["unii"]
                    exact = (name.removeprefix("UNII:").upper() == unii if name.startswith("UNII:")
                             else name_key(name) in parsed["name_keys"])
                    if exact:
                        # A conflicting source snapshot for the same UNII requires inspection.
                        if unii in matches and matches[unii]["source"]["id"] != parsed["source"]["id"]:
                            unresolved = True
                        matches[unii] = parsed
        except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
            code = "RATE_LIMITED" if str(exc).startswith("HTTP 429") else "API_ERROR"
            report[name] = {"status": code, "detail": str(exc)}
            if code == "RATE_LIMITED":
                break
            continue
        if len(matches) == 1 and not unresolved and not incomplete:
            unii, item = next(iter(matches.items()))
            substances.setdefault(unii, item)
            report[name] = {"status": "MATCHED", "unii": unii}
        else:
            status = ("INCOMPLETE" if incomplete else "AMBIGUOUS" if len(matches) > 1
                      else "UNRESOLVED" if unresolved else "NOT_FOUND")
            report[name] = {"status": status, "candidates": sorted(matches)}
    for name in names:
        report.setdefault(name, {"status": "RATE_LIMITED", "detail": "lookup deferred after rate limit"})
    return {"queries": report, "substances": list(substances.values())}


def load_report(path):
    items = json.loads(path.read_text(encoding="utf-8"))["substances"]
    if not isinstance(items, list):
        raise ValueError("substances must be a list")
    seen = set()
    for item in items:
        unii = item["unii"]
        name, aliases, keys, source = (item[k] for k in ("name", "aliases", "name_keys", "source"))
        if (not isinstance(unii, str) or not UNII.fullmatch(unii) or unii in seen
                or not nonblank(name) or not isinstance(aliases, list) or not all(map(nonblank, aliases))
                or keys != sorted({name_key(n) for n in [name, *aliases]})):
            raise ValueError("invalid or duplicate substance data")
        expected_url = ENDPOINT + "?" + urlencode({"search": f'unii:"{unii}"'})
        if (set(source) != {"id", "provider", "url", "uuid", "version", "last_updated", "retrieved_at", "query"}
                or source["url"] != expected_url or source["provider"] != "openFDA Substance"
                or not isinstance(source["id"], str) or not re.fullmatch(r"[0-9a-f]{64}", source["id"])
                or not all(nonblank(source[k]) for k in ("retrieved_at", "query"))
                or any(source[k] is not None and not isinstance(source[k], str)
                       for k in ("uuid", "version", "last_updated"))):
            raise ValueError("invalid openFDA source metadata")
        seen.add(unii)
    return items
