"""Versioned provisional candidate routing. Every record remains in the sink."""

import json
from dataclasses import dataclass
from pathlib import Path

from pyspark.sql import functions as F


@dataclass(frozen=True)
class CandidateRule:
    version: str
    phrase_ids: tuple[str, ...]
    require_ner: bool


def load_rule(path: Path) -> CandidateRule:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("candidate rule must be an object")
    version, phrases, require_ner = data.get("version"), data.get("phrase_ids"), data.get("require_ner")
    if not isinstance(version, str) or not version.strip() or type(require_ner) is not bool:
        raise ValueError("candidate rule needs version and boolean require_ner")
    if not isinstance(phrases, list) or not phrases or any(not isinstance(p, str) or not p.strip() for p in phrases):
        raise ValueError("candidate rule needs at least one phrase ID")
    return CandidateRule(version, tuple(sorted(set(phrases))), require_ner)


def route_candidates(data, rule):
    hits = F.exists("phrase_matches", lambda match: match["phrase_id"].isin(*rule.phrase_ids))
    ner_status = F.col("ner_status")
    ner_count = F.coalesce(F.size("entities"), F.lit(-1))
    phrase_status = F.col("phrase_status")
    phrase_count = F.coalesce(F.size("phrase_matches"), F.lit(-1))
    ner_ready = ((ner_status == "success") & (ner_count > 0)) | ((ner_status == "no_match") & (ner_count == 0))
    ner_optional_skip = (ner_status == "skipped") & F.lit(not rule.require_ner)
    phrase_ready = ((phrase_status == "success") & (phrase_count > 0) & hits.isNotNull()) | (
        (phrase_status == "no_match") & (phrase_count == 0)
    )
    reason = (
        F.when(F.col("status") == "invalid", "invalid_record")
        .when(~F.coalesce(F.col("status") == "valid", F.lit(False)), "input_status_unavailable")
        .when(F.col("normalized_text").isNull(), "normalization_unavailable")
        .when(~F.col("normalized_text").rlike(r"(?U)\S"), "empty_text")
        .when(ner_status == "error", "ner_error")
        .when(~F.coalesce(ner_ready | ner_optional_skip, F.lit(False)), "ner_unavailable")
        .when(~F.coalesce(phrase_ready, F.lit(False)), "phrase_unavailable")
        .when((phrase_status == "success") & hits, "configured_phrase_match")
        .when(F.coalesce(F.col("obfuscated"), F.lit(False)), "obfuscated_text")
        .otherwise("no_configured_phrase")
    )
    selected = F.col("candidate_reason").isin("configured_phrase_match", "obfuscated_text")
    route = (F.when(F.col("candidate_reason") == "invalid_record", "invalid")
             .when(selected, "candidate")
             .when(F.col("candidate_reason").isin("input_status_unavailable", "normalization_unavailable",
                                                  "ner_error", "ner_unavailable", "phrase_unavailable"), "review")
             .otherwise("not_candidate"))
    return (data.withColumn("candidate_reason", reason)
            .withColumn("is_candidate", selected)
            .withColumn("candidate_rule_version", F.lit(rule.version))
            .withColumn("route", route))
