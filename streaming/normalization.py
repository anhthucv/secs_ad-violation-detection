"""Unicode and whole-token teencode normalization."""

import unicodedata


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
