"""Literal Unicode phrase matching with normalized-text character spans."""

import re
import unicodedata
from dataclasses import dataclass

from streaming.normalization import word_character


@dataclass(frozen=True)
class Phrase:
    id: str
    text: str


def compile_phrases(entries: list[dict]) -> tuple:
    if not isinstance(entries, list) or not entries or len(entries) > 500:
        raise ValueError("dictionary must contain 1 to 500 phrases")
    patterns = []
    identifiers = set()
    for entry in entries:
        if not isinstance(entry, dict) or any(not isinstance(entry.get(key), str) for key in ("id", "text")):
            raise ValueError("each phrase requires string id and text")
        phrase = Phrase(entry["id"], unicodedata.normalize("NFKC", entry["text"]).strip())
        if not phrase.id.strip() or phrase.id in identifiers or not phrase.text or len(phrase.text) > 256:
            raise ValueError("invalid or duplicate phrase")
        try:
            phrase.id.encode("utf-8")
            phrase.text.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("phrase id and text must be valid UTF-8") from None
        identifiers.add(phrase.id)
        expression = r"\s+".join(re.escape(part) for part in phrase.text.split())
        patterns.append((phrase, re.compile(f"(?=({expression}))", re.IGNORECASE)))
    return tuple(patterns)


def match_phrases(text: str, patterns: tuple) -> list[dict]:
    if len(text) > 65_536:
        raise ValueError("phrase input limit exceeded")
    matches = []
    for phrase, pattern in patterns:
        for match in pattern.finditer(text):
            start, end = match.span(1)
            if start and word_character(text[start - 1]) and word_character(text[start]):
                continue
            if end < len(text) and word_character(text[end - 1]) and word_character(text[end]):
                continue
            if len(matches) >= 1_000:
                raise ValueError("phrase match limit exceeded")
            matches.append({"phrase_id": phrase.id, "text": text[start:end], "start": start, "end": end})
    return sorted(matches, key=lambda item: (item["start"], item["end"], item["phrase_id"]))
