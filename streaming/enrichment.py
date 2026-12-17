"""SPARK-02 stateless transform using a driver-loaded snapshot."""

from pyspark.sql import functions as F, types as T

from streaming.normalization import normalize, obfuscated
from streaming.phrases import match_phrases

MATCH = T.StructType([
    T.StructField("phrase_id", T.StringType(), False),
    T.StructField("text", T.StringType(), False),
    T.StructField("start", T.IntegerType(), False),
    T.StructField("end", T.IntegerType(), False),
])
ENRICHMENT = T.StructType([
    T.StructField("normalized_text", T.StringType()),
    T.StructField("phrase_status", T.StringType(), False),
    T.StructField("phrase_matches", T.ArrayType(MATCH, False)),
    T.StructField("dictionary_version", T.StringType(), False),
    T.StructField("obfuscated", T.BooleanType()),
])


def enrich_phrases(data, snapshot):
    def process(status, text):
        if status != "valid" or text is None:
            return None, "skipped", None, snapshot.version, None
        normalized = normalize(text, snapshot.replacements)
        if not normalized.strip():
            return normalized, "skipped", None, snapshot.version, None
        dotted = obfuscated(normalized)
        try:
            matches = match_phrases(normalized, snapshot.phrases)
        except ValueError:
            return normalized, "error", None, snapshot.version, dotted
        return normalized, "success" if matches else "no_match", matches, snapshot.version, dotted

    apply = F.udf(process, ENRICHMENT, useArrow=False)
    return data.withColumn("_phrases", apply("status", "crawler.post_text")).select(
        *data.columns, "_phrases.*",
    )
