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
    reason = (
        F.when(F.col("status") != "valid", "invalid_record")
        .when(~F.coalesce(F.col("normalized_text").rlike(r"(?U)\S"), F.lit(False)), "empty_text")
        .when(F.col("ner_status") == "error", "ner_error")
        .when(F.lit(rule.require_ner) & ~F.coalesce(F.col("ner_status").isin("success", "no_match"), F.lit(False)),
              "ner_unavailable")
        .when(~F.coalesce(F.col("phrase_status").isin("success", "no_match"), F.lit(False))
              | F.col("phrase_matches").isNull(), "phrase_unavailable")
        .when((F.col("phrase_status") == "success") & hits, "configured_phrase_match")
        .otherwise("no_configured_phrase")
    )
    selected = F.col("candidate_reason") == "configured_phrase_match"
    route = (F.when(F.col("candidate_reason") == "invalid_record", "invalid")
             .when(selected, "candidate")
             .when(F.col("candidate_reason").isin("ner_error", "ner_unavailable", "phrase_unavailable"), "review")
             .otherwise("not_candidate"))
    return (data.withColumn("candidate_reason", reason)
            .withColumn("is_candidate", selected)
            .withColumn("candidate_rule_version", F.lit(rule.version))
            .withColumn("route", route))
