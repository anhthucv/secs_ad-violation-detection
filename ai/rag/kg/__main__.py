"""Run the T16 workflow from the repository root."""
import argparse
import json
import sys
from pathlib import Path

from . import evidence, law, neo4j_loader, substance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--chunks", type=Path)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--pubmed", type=Path, help="local PubMed JSONL export")
    parser.add_argument("--mapping", type=Path, help="T16 field mapping for --pubmed")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    extract = commands.add_parser("extract")
    extract.add_argument("--limit", type=int)
    extract.add_argument("--chunk-id", action="append", default=[], metavar="CHUNK_ID",
                         help="extract only selected chunk IDs; repeat for multiple IDs")
    extract.add_argument("--remove", action="append", default=[], metavar="CHUNK_ID")
    commands.add_parser("review-export").add_argument("csv", type=Path)
    commands.add_parser("review-apply").add_argument("csv", type=Path)
    lookup = commands.add_parser("substances")
    lookup.add_argument("names", type=Path, help="UTF-8 input, one substance name per line")
    lookup.add_argument("--refresh", action="store_true")
    ner = commands.add_parser("ner-substances")
    ner.add_argument("parquet", type=Path)
    ner.add_argument("--refresh", action="store_true")
    study = commands.add_parser("study-extract")
    study.add_argument("--limit", type=int)
    for name in ("study-review-export", "study-review-apply", "claim-review-export", "claim-review-apply"):
        commands.add_parser(name).add_argument("csv", type=Path)
    commands.add_parser("claim-propose").add_argument("claims", type=Path)
    commands.add_parser("snapshot")
    load = commands.add_parser("load")
    load.add_argument("--dry-run", action="store_true")
    load.add_argument("--with-substances", action="store_true")
    load.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args(argv)
    if bool(args.pubmed) != bool(args.mapping):
        parser.error("--pubmed and --mapping must be used together")
    if args.mock and (args.chunks is not None or args.pubmed is not None
                      or args.command not in {"audit", "extract", "review-export", "review-apply", "load", "snapshot"}
                      or (args.command == "load" and (not args.dry_run or args.with_substances))):
        parser.error("mock uses its own fixture and supports dry-run only")
    if args.command in ("extract", "study-extract") and args.limit is not None:
        if args.limit < 0 or getattr(args, "remove", []):
            parser.error("--limit must be nonnegative and cannot be combined with --remove")
    if args.command == "extract" and args.chunk_id and args.remove:
        parser.error("--chunk-id cannot be combined with --remove")

    try:
        result = run(args)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f"T16: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result.get("errors")))


def run(args):
    mode = "mock" if args.mock else "real"
    path = mock_source() if args.mock else args.chunks or law.LAW_PATH
    with law.workspace(args.workdir, mode) as (state, save):
        report_path = args.workdir / "substances.json"
        if args.command in ("substances", "ner-substances"):
            if args.command == "ner-substances":
                from .ner_input import read_mentions
                mentions = read_mentions(args.parquet)
                names = list(mentions)
            else:
                mentions = {}
                names = args.names.read_text(encoding="utf-8-sig").splitlines()
            result = substance.lookup(names, args.workdir / "openfda-cache", args.refresh)
            # Accumulate identified substances across local batches.
            existing = substance.load_report(report_path) if report_path.exists() else []
            items = {item["unii"]: item for item in [*existing, *result["substances"]]}
            result["substances"] = list(items.values())
            if args.command == "ner-substances":
                result["mentions"] = mentions
                law.atomic_json(args.workdir / "ner-substances.json", result)
            law.atomic_json(report_path, result)
            save()
            errors = {name: item["status"] for name, item in result["queries"].items()
                      if item["status"] in ("RATE_LIMITED", "API_ERROR")}
            return {**result, "errors": errors}
        rows = law.read_chunks(path, mock=args.mock)
        issues = law.quarantine(rows)
        if args.command in ("audit", "extract"):
            report = {"mode": mode, "total": len(rows), "quarantined": issues,
                      "absent_tracked_ids": sorted(set(state["chunks"]) - rows.keys())}
            law.atomic_json(args.workdir / "law-audit.json", report)
            if args.command == "audit":
                save()
                return report
            if args.chunk_id:
                unknown = set(args.chunk_id) - rows.keys()
                if unknown:
                    raise ValueError(f"unknown chunk IDs: {', '.join(sorted(unknown))}")
                selected = {identifier: rows[identifier] for identifier in dict.fromkeys(args.chunk_id)}
            else:
                selected = rows
            selected_issues = {identifier: issues[identifier] for identifier in selected if identifier in issues}
            report = law.extract_chunks(selected, selected_issues, state, save,
                                         mock_extract if args.mock else lazy_vllm(),
                                         args.limit, set(args.remove), record_errors=True)
            report["selected"] = len(selected)
            report["outcomes"] = law.legal_outcomes(selected, selected_issues, state, report["errors"])
            law.atomic_json(args.workdir / "law-extraction.json", report)
            return report
        if args.command == "review-export":
            law.export_reviews(args.csv, law.current_entries(rows, state))
            return {"csv": str(args.csv)}
        if args.command == "review-apply":
            count = law.apply_reviews(args.csv, law.current_entries(rows, state))
            save()
            return {"decisions": count}
        retired, legal, summary = neo4j_loader.plan(rows, state)
        approved_law = evidence.legal_sources(legal)
        if args.command.startswith("claim-"):
            claims = state.setdefault("claim_proposals", {})
            if args.command == "claim-propose":
                result = {"proposed": evidence.add_claims(args.claims, claims, approved_law)}
            else:
                entries = evidence.current_claims(claims, approved_law)
                result = review_evidence(args, entries, evidence.CLAIM_FIELDS, evidence.validate_claim)
            save()
            return result

        science = state.get("science", {"chunks": {}, "retired": []})
        if args.pubmed:
            studies = evidence.read_pubmed(args.pubmed, args.mapping)
        elif args.command.startswith("study-") or science["chunks"]:
            raise ValueError("supply the current --pubmed export and --mapping")
        else:
            studies = {}
        with_substances = getattr(args, "with_substances", False)
        ingredients = substance.load_report(report_path) if (with_substances or studies) else []
        validate_study = evidence.study_validator(ingredients)
        blocked = evidence.study_issues(studies)
        if args.command == "study-extract":
            state["science"] = science
            client = lazy_vllm(fields=evidence.STUDY_FIELDS, enums={"stance": evidence.STANCES},
                               prompt_file="study_prompt.txt", input_fields=("text", "candidates"),
                               schema_name="study_findings")
            extracted_signatures = {}

            def extract(row):
                source = evidence.study_input(row, ingredients)
                extracted_signatures[row["chunk_id"]] = law.digest(source["candidates"])
                return client(source) if source["candidates"] else '{"triples":[]}'

            # Alias catalogue changes can surface previously missed candidates.
            # The source version and review remain valid until the study itself changes.
            for key, entry in science["chunks"].items():
                if key in studies and entry["proposals"] == {}:
                    signature = law.digest(evidence.study_input(studies[key], ingredients)["candidates"])
                    if entry.get("candidate_signature") != signature:
                        entry["proposals"] = None

            def save_studies():
                for key, signature in extracted_signatures.items():
                    entry = science["chunks"][key]
                    if entry["proposals"] == {}:
                        entry["candidate_signature"] = signature
                extracted_signatures.clear()
                save()
            return law.extract_chunks(studies, blocked, science, save_studies, extract, args.limit,
                                      parse=evidence.study_parser(validate_study))
        entries = list(law.current_entries(studies, science, blocked))
        if args.command.startswith("study-review"):
            result = review_evidence(args, entries, evidence.STUDY_FIELDS, validate_study)
            save()
            return result
        claims = evidence.current_claims(state.get("claim_proposals", {}), approved_law)
        research, applicability = evidence.plan(entries, claims, validate_study)
        snapshot = neo4j_loader.publication_token(rows, studies, legal, research, applicability)
        summary.update(snapshot=snapshot, studies=len(research), applicability=len(applicability))
        if args.command == "snapshot":
            return {"snapshot": snapshot}
        if args.batch_size < 1:
            raise ValueError("batch size must be positive")
        if not args.dry_run:
            neo4j_loader.write_graph(retired, legal, ingredients, batch_size=args.batch_size,
                                     research=research, claims=applicability, snapshot=snapshot)
        return {**summary, "substances": len(ingredients), "mode": mode, "dry_run": args.dry_run}


def review_evidence(args, entries, fields, validate):
    if args.command.endswith("-export"):
        law.export_reviews(args.csv, entries, fields)
        return {"csv": str(args.csv)}
    return {"decisions": law.apply_reviews(args.csv, entries, fields, validate)}


def lazy_vllm(**options):
    client = None
    setup_error = None

    def extract(row):
        nonlocal client, setup_error
        if setup_error is not None:
            raise RuntimeError(setup_error)
        if client is None:
            try:
                client = law.vllm_client(**options)
            except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
                setup_error = str(exc)
                raise RuntimeError(setup_error) from None
        return client(row)
    return extract


def mock_source():
    return Path(__file__).with_name("mock_law.jsonl")


def mock_extract(row):
    return json.dumps({"triples": [{"subject": "my_pham", "relation": "REQUIRES",
                                    "object": "hiển thị mã thử nghiệm", "condition": "",
                                    "exception": "", "quote": row["text"]}]})


if __name__ == "__main__":
    sys.exit(main())
