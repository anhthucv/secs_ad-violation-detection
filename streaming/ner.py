"""Verified local token-classification bundles and bounded CPU ONNX inference."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelBundle:
    root: Path
    version: str
    digest: str
    labels: tuple[str, ...]
    segmentation: str
    max_tokens: int
    pad_id: int
    logits: str


def verified_bundle(directory: Path) -> ModelBundle:
    root = directory.resolve()
    raw = (root / "manifest.json").read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("NER manifest must be an object")
    for key in ("version", "source", "license", "logits"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"NER manifest requires {key}")
    labels = data.get("labels")
    required = {"O", "B-PRODUCT", "B-ACTIVE_INGREDIENT"}
    supported = required | {"I-PRODUCT", "I-ACTIVE_INGREDIENT"}
    if (not isinstance(labels, list) or any(not isinstance(label, str) for label in labels)
            or set(labels) - supported or not required <= set(labels) or len(set(labels)) != len(labels)):
        raise ValueError("NER labels must include O, B-PRODUCT and B-ACTIVE_INGREDIENT in logits order")
    maximum, pad_id = data.get("max_tokens"), data.get("pad_id")
    if type(maximum) is not int or not 2 <= maximum <= 512 or type(pad_id) is not int or pad_id < 0:
        raise ValueError("invalid NER token limit or pad ID")
    mode = data.get("segmentation")
    if mode not in ("identity", "vncorenlp"):
        raise ValueError("unsupported NER segmentation")
    files = data.get("sha256")
    if not isinstance(files, dict) or not {"model.onnx", "tokenizer.json"} <= files.keys():
        raise ValueError("NER manifest requires ONNX and tokenizer SHA-256")
    if mode == "vncorenlp":
        segmenter = root / "segmenter"
        paths = list(segmenter.rglob("*"))
        assets = {path.relative_to(root).as_posix() for path in paths if path.is_file()}
        if segmenter.is_symlink() or any(path.is_symlink() for path in paths):
            raise ValueError("VNCoreNLP assets must not use symlinks")
        if not assets or assets != {name for name in files if name.startswith("segmenter/")}:
            raise ValueError("all VNCoreNLP assets must be listed in the manifest")
    for name, expected in files.items():
        artifact = (root / name).resolve()
        if not artifact.is_relative_to(root):
            raise ValueError("NER artifact leaves model directory")
        with artifact.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError("NER artifact SHA-256 mismatch")
    return ModelBundle(root, data["version"], hashlib.sha256(raw).hexdigest(), tuple(labels),
                       mode, maximum, pad_id, data["logits"])


_VN_TONE_SWAP_LIST = (
    ("óa", "oá"), ("òa", "oà"), ("ỏa", "oả"), ("õa", "oã"), ("ọa", "oạ"),
    ("óe", "oé"), ("òe", "oè"), ("ỏe", "oẻ"), ("õe", "oẽ"), ("ọe", "oẹ"),
    ("úy", "uý"), ("ùy", "uỳ"), ("ủy", "uỷ"), ("ũy", "uỹ"), ("ụy", "uỵ"),
)
_VN_TONE_EQUIV_PAIRS = frozenset(_VN_TONE_SWAP_LIST) | frozenset((b, a) for a, b in _VN_TONE_SWAP_LIST)


def segmented_positions(text: str, segmented: str) -> list[int | None]:
    """Map segmented Unicode character indices back to normalized text."""
    source_chars = [(i, char) for i, char in enumerate(text) if not char.isspace()]
    src_idx = 0
    seg_idx = 0
    positions: list[int | None] = []
    previous: int | None = None

    while seg_idx < len(segmented):
        char = segmented[seg_idx]
        if char.isspace():
            positions.append(None)
            seg_idx += 1
        elif src_idx < len(source_chars) and (
            char == source_chars[src_idx][1]
            or (ord(source_chars[src_idx][1]) > 0xFFFF and ord(char) == (ord(source_chars[src_idx][1]) & 0xFFFF))
        ):
            previous = source_chars[src_idx][0]
            positions.append(previous)
            src_idx += 1
            seg_idx += 1
        elif (
            char == "_"
            and src_idx < len(source_chars)
            and previous is not None
            and positions
            and positions[-1] == previous
            and source_chars[src_idx][0] > previous + 1
        ):
            positions.append(None)
            seg_idx += 1
        elif (
            src_idx + 1 < len(source_chars)
            and seg_idx + 1 < len(segmented)
            and source_chars[src_idx + 1][0] == source_chars[src_idx][0] + 1
        ):
            src_pair = source_chars[src_idx][1] + source_chars[src_idx + 1][1]
            seg_pair = segmented[seg_idx : seg_idx + 2]
            if (
                (src_pair.casefold(), seg_pair.casefold()) in _VN_TONE_EQUIV_PAIRS
                and src_pair[0].isupper() == seg_pair[0].isupper()
                and src_pair[1].isupper() == seg_pair[1].isupper()
            ):
                positions.append(source_chars[src_idx][0])
                previous = source_chars[src_idx + 1][0]
                positions.append(previous)
                src_idx += 2
                seg_idx += 2
            else:
                raise ValueError("segmentation changed text")
        else:
            raise ValueError("segmentation changed text")

    if src_idx < len(source_chars):
        raise ValueError("segmentation omitted text")
    return positions


def decode_entities(text: str, offsets, labels, scores) -> list[dict]:
    """Decode BIO spans. A stray I tag starts a new entity of its own type."""
    entities = []
    active = None
    probabilities = []

    def finish():
        if active is not None:
            start, end, kind = active
            entities.append({"type": kind, "text": text[start:end], "start": start,
                             "end": end, "score": sum(probabilities) / len(probabilities)})

    for span, label, score in zip(offsets, labels, scores, strict=True):
        if span is None:
            continue
        start, end = span
        if not 0 <= start < end <= len(text):
            raise ValueError("invalid token span")
        if label == "O":
            finish()
            active = None
            continue
        prefix, kind = label.split("-", 1)
        if prefix == "I" and active is not None and active[2] == kind and start >= active[0]:
            active = (active[0], max(active[1], end), kind)
            probabilities.append(score)
        else:
            finish()
            active = (start, end, kind)
            probabilities = [score]
    finish()
    return entities


class OnnxEngine:
    def __init__(self, bundle: ModelBundle):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.bundle = bundle
        self.np = np
        self.tokenizer = Tokenizer.from_file(str(bundle.root / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.segmenter = None
        if bundle.segmentation == "vncorenlp":
            import py_vncorenlp

            previous = Path.cwd()
            try:
                self.segmenter = py_vncorenlp.VnCoreNLP(
                    annotators=["wseg"], save_dir=str(bundle.root / "segmenter"), max_heap_size="-Xmx256m",
                )
            finally:
                os.chdir(previous)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(bundle.root / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        self.inputs = {item.name: item.type for item in inputs}
        if not {"input_ids", "attention_mask"} <= self.inputs.keys() or not self.inputs.keys() <= {
            "input_ids", "attention_mask", "token_type_ids",
        }:
            raise ValueError("unsupported ONNX input names")
        if any(item.type not in ("tensor(int64)", "tensor(int32)") or len(item.shape) != 2
               or any(isinstance(size, int) for size in item.shape) for item in inputs):
            raise ValueError("NER ONNX export needs dynamic batch and sequence dimensions")
        if bundle.logits not in {output.name for output in self.session.get_outputs()}:
            raise ValueError("configured ONNX logits output was not found")

    def encode(self, text):
        if len(text) > 16_384:
            raise ValueError("input_too_long")
        if self.segmenter is None:
            segmented = text
            positions = None
        else:
            segmented = " ".join(self.segmenter.word_segment(text))
            positions = segmented_positions(text, segmented)

        encoded = self.tokenizer.encode(segmented)
        if not encoded.ids or len(encoded.ids) > self.bundle.max_tokens:
            raise ValueError("input_too_long_or_empty_encoding")
        offsets = []
        for start, end in encoded.offsets:
            if not 0 <= start <= end <= len(segmented):
                raise ValueError("invalid_tokenizer_offsets")
            if positions is None:
                offsets.append((start, end) if end > start else None)
            else:
                span = [index for index in positions[start:end] if index is not None]
                offsets.append((span[0], span[-1] + 1) if span else None)
        return encoded, offsets

    def infer(self, texts: list[str]):
        if not 1 <= len(texts) <= 8:
            raise ValueError("NER batch size must be 1 to 8")
        results = [None] * len(texts)
        pending = []
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                results[index] = ("skipped", "invalid_or_empty", None)
                continue
            try:
                encoded, spans = self.encode(text)
                pending.append((index, encoded, spans))
            # The tokenizer and the JVM segmenter can raise library-specific errors.
            except Exception:
                results[index] = ("error", "tokenization_or_length", None)
        if not pending:
            return results

        width = max(len(encoded.ids) for _, encoded, _ in pending)
        features = {}
        for name, dtype in self.inputs.items():
            padding = self.bundle.pad_id if name == "input_ids" else 0
            attr = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}[name]
            features[name] = self.np.asarray([
                getattr(encoded, attr) + [padding] * (width - len(encoded.ids))
                for _, encoded, _ in pending
            ], dtype=self.np.int64 if dtype == "tensor(int64)" else self.np.int32)

        logits, = self.session.run([self.bundle.logits], features)
        if logits.shape != (len(pending), width, len(self.bundle.labels)):
            raise ValueError("unexpected ONNX logits")
        for row, (index, encoded, spans) in enumerate(pending):
            length = len(encoded.ids)
            token_logits = logits[row, :length]
            if not self.np.isfinite(token_logits).all():
                results[index] = ("error", "inference_failed", None)
                continue
            probabilities = self.np.exp(token_logits - token_logits.max(axis=-1, keepdims=True))
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            labels = [self.bundle.labels[tag] for tag in token_logits.argmax(axis=-1)]
            try:
                entities = decode_entities(texts[index], spans, labels, probabilities.max(axis=-1).tolist())
            except ValueError:
                results[index] = ("error", "invalid_entity_span", None)
                continue
            results[index] = ("success" if entities else "no_match", None, entities)
        return results
