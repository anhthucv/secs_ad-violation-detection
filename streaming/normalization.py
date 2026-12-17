"""Unicode and whole-token teencode normalization."""

import re
import unicodedata

# Dotted spellings ("V.I KH.U Ẩ.N", "t.r.ị") dodge keyword filters, so the phrase list cannot catch them.
DOTTED = re.compile(r"(?<![\w.])[^\W\d_]{1,4}(?:\.[^\W\d_]{1,4})+(?![\w.])")
LINK = re.compile(r"\S+@\S+|(?:https?://|www\.)\S+|\S+\.(?:com|vn|net|org|me|ly|gl)\b\S*", re.IGNORECASE)
# Title, place and tech abbreviations ("TP.HCM", "ThS.BS", "Q.Gò", "A.I") are dotted but legitimate.
ABBREVIATIONS = frozenset({"tp", "q", "p", "ths", "ts", "pgs", "gs", "bs", "dr", "ks", "ms", "mr", "tx", "cn", "st", "a"})


def word_character(char: str) -> bool:
    return char == "_" or char.isalnum() or unicodedata.category(char).startswith("M")


def word_spans(text: str):
    start = None
    for index, char in enumerate(text):
        if word_character(char):
            if start is None:
                start = index
        elif start is not None:
            yield start, index
            start = None
    if start is not None:
        yield start, len(text)


def normalize(text: str, replacements: dict[str, str]) -> str:
    text = unicodedata.normalize("NFKC", text)
    parts = []
    previous = 0
    for start, end in word_spans(text):
        token = text[start:end]
        replacement = replacements.get(token.casefold())
        if replacement is None:
            continue
        if token.isupper():
            replacement = replacement.upper()
        elif token[0].isupper():
            replacement = replacement[0].upper() + replacement[1:]
        parts.extend((text[previous:start], replacement))
        previous = end
    parts.append(text[previous:])
    return unicodedata.normalize("NFKC", "".join(parts))


def obfuscated(text: str) -> bool:
    """Two or more dotted fragments; one alone is too often a typo or an unlisted abbreviation."""
    fragments = [
        fragment for fragment in DOTTED.findall(LINK.sub(" ", text))
        if not (fragment.split(".")[0].casefold() in ABBREVIATIONS and fragment.split(".")[1][0].isupper())
    ]
    return len(fragments) >= 2


def validate_replacements(entries: dict) -> dict[str, str]:
    if not isinstance(entries, dict):
        raise ValueError("teencode must be an object")
    replacements = {}
    for key, value in entries.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("teencode entries must be strings")
        key = unicodedata.normalize("NFKC", key).casefold()
        value = unicodedata.normalize("NFKC", value)
        if not key or not all(map(word_character, key)) or not value.strip() or key in replacements:
            raise ValueError("invalid or duplicate teencode token")
        if "\r" in value or "\n" in value or value != value.strip():
            raise ValueError("teencode replacement must be a single trimmed line")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("teencode replacement must be valid UTF-8") from None
        replacements[key] = value
    for replacement in replacements.values():
        for variant in (replacement, replacement.upper(), replacement[0].upper() + replacement[1:]):
            value = unicodedata.normalize("NFKC", variant)
            if any(value[start:end].casefold() in replacements for start, end in word_spans(value)):
                raise ValueError("teencode replacements cannot contain dictionary keys")
    return replacements
