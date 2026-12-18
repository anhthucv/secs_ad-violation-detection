"""Read persisted Spark NER output without running Spark or the NER model."""
import math

from .law import digest, nonblank
from .substance import name_key, normalize

REQUIRED = ("ner_status", "ner_model_version", "entities")
PROVENANCE = ("post_id", "platform", "topic", "partition", "offset", "normalized_text")


def read_mentions(path):
    import pyarrow.parquet as pq

    files = [path] if path.is_file() else sorted(path.rglob("*.parquet"))
    if not files:
        raise ValueError("no Parquet files found")
    mentions = {}
    for file in files:
        parquet = pq.ParquetFile(file)
        columns = set(parquet.schema_arrow.names)
        if not set(REQUIRED) <= columns:
            raise ValueError(f"{file}: missing NER output columns")
        wanted = [*REQUIRED, *(key for key in PROVENANCE if key in columns)]
        index = 0
        for batch in parquet.iter_batches(columns=wanted):
            for row in batch.to_pylist():
                position = index
                index += 1
                if row["ner_status"] != "success":
                    continue
                if not isinstance(row["entities"], list) or not nonblank(row["ner_model_version"]):
                    raise ValueError(f"{file} row {position}: invalid successful NER result")
                for entity in row["entities"]:
                    if entity["type"] != "ACTIVE_INGREDIENT":
                        continue
                    text, start, end, score = (entity[key] for key in ("text", "start", "end", "score"))
                    source_text = row.get("normalized_text")
                    if (not nonblank(text) or type(start) is not int or type(end) is not int
                            or not 0 <= start < end or not isinstance(score, (float, int))
                            or not math.isfinite(score) or not 0 <= score <= 1
                            or isinstance(source_text, str) and source_text[start:end] != text):
                        raise ValueError(f"{file} row {position}: invalid ingredient span")
                    context = {key: row.get(key) for key in PROVENANCE if key != "normalized_text"}
                    record = {**context, "file": str(file), "row": position,
                              "text": text, "start": start, "end": end, "score": score,
                              "ner_model_version": row["ner_model_version"]}
                    identity = [context if all(context[key] is not None for key in ("topic", "partition", "offset"))
                                else [str(file), position], start, end, text, row["ner_model_version"]]
                    mentions.setdefault(name_key(text), {})[digest(identity)] = record
    return {normalize(items[next(iter(items))]["text"]): list(items.values()) for items in mentions.values()}
