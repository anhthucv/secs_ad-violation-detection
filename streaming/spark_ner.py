"""Batch NER integration. A missing or failed model is explicit in the schema."""

import json
from functools import lru_cache
from typing import Iterator

from pyspark.sql import functions as F, types as T

from streaming.ner import OnnxEngine, verified_bundle

ENTITY = T.StructType([
    T.StructField("type", T.StringType()),
    T.StructField("text", T.StringType()),
    T.StructField("start", T.IntegerType()),
    T.StructField("end", T.IntegerType()),
    T.StructField("score", T.DoubleType()),
])
RESULT = T.StructType([
    T.StructField("ner_status", T.StringType()),
    T.StructField("ner_reason", T.StringType()),
    T.StructField("entities", T.ArrayType(ENTITY)),
])


@lru_cache(maxsize=1)
def engine_for(bundle):
    if verified_bundle(bundle.root) != bundle:
        raise ValueError("NER bundle changed after checkpoint configuration")
    return OnnxEngine(bundle)


def infer_chunk(engine, texts):
    try:
        output = engine.infer(texts)
        if len(output) != len(texts):
            raise ValueError("NER output must align with input rows")
        return output
    except Exception:
        # Keep successful records when one input causes the ONNX batch to fail.
        if len(texts) == 1:
            return [("error", "inference_failed", None)]
        return [infer_chunk(engine, [text])[0] for text in texts]


def batch_results(batches, bundle, load_engine=engine_for):
    engine = None
    loading_failed = False
    for flags, texts in batches:
        results = [None] * len(texts)
        pending = []
        for index, (valid, text) in enumerate(zip(flags, texts, strict=True)):
            if valid:
                pending.append((index, text))
            else:
                results[index] = ("skipped", "invalid_or_empty", None)
        if pending and engine is None and not loading_failed:
            try:
                engine = load_engine(bundle)
            except Exception:
                loading_failed = True

        for index in range(0, len(pending), 8):
            chunk = pending[index:index + 8]
            if loading_failed:
                output = [("error", "model_load_failed", None)] * len(chunk)
            else:
                output = infer_chunk(engine, [text for _, text in chunk])
            for (position, _), result in zip(chunk, output, strict=True):
                results[position] = result
        yield results


def enrich_ner(data, bundle=None):
    eligible = (F.col("status") == "valid") & F.coalesce(F.col("normalized_text").rlike(r"(?U)\S"), F.lit(False))
    if bundle is None:
        return (data.withColumn("ner_status", F.lit("skipped"))
                .withColumn("ner_reason", F.when(eligible, "model_unconfigured").otherwise("invalid_or_empty"))
                .withColumn("entities", F.lit(None).cast(T.ArrayType(ENTITY)))
                .withColumn("ner_model_version", F.lit(None).cast("string")))

    try:
        import pandas as pd
    except ImportError:
        raise RuntimeError("configured NER requires streaming/requirements-ner.txt") from None

    @F.pandas_udf("string")
    def batches(batches_iter: Iterator[tuple[pd.Series, pd.Series]]) -> Iterator[pd.Series]:
        for results in batch_results(batches_iter, bundle):
            yield pd.Series([json.dumps(dict(zip(RESULT.fieldNames(), result))) for result in results])

    return (data.withColumn("_ner", F.from_json(batches(eligible, "normalized_text"), RESULT))
            .select(*data.columns, "_ner.*")
            .withColumn("ner_model_version", F.lit(bundle.version)))
