"""Lexical key and near-duplicate helpers for saved and pasted job descriptions."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any


def text_key(text: str) -> str:
    """SHA-256 hex over NFC text with whitespace runs collapsed to single spaces."""
    normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def first_line_title(text: str, max_len: int = 200) -> str:
    """First non-empty line of a pasted JD, truncated to max_len characters."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:max_len]
    return ""


def lexical_normalize(text: str) -> str:
    """NFC + casefold + Unicode punctuation to space + collapsed whitespace."""
    nfc = unicodedata.normalize("NFC", text).casefold()
    no_punct = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in nfc)
    return re.sub(r"\s+", " ", no_punct).strip()


def lexical_tokens(text: str) -> list[str]:
    norm = lexical_normalize(text)
    return norm.split() if norm else []


def word_trigrams(text: str) -> set[tuple[str, str, str]]:
    tokens = lexical_tokens(text)
    if len(tokens) < 3:
        return set()
    return {(tokens[i], tokens[i + 1], tokens[i + 2]) for i in range(len(tokens) - 2)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def trigram_jaccard(text_a: str, text_b: str) -> float:
    return jaccard(word_trigrams(text_a), word_trigrams(text_b))


def title_jaccard(title_a: str, title_b: str) -> float:
    return jaccard(set(lexical_tokens(title_a)), set(lexical_tokens(title_b)))


def find_duplicate_recruiter_jds(
    title: str,
    text: str,
    key: str,
    existing: list[tuple[int, str, str, str]],
) -> list[dict[str, Any]]:
    """Return up to 3 exact or near-duplicate recruiter JDs, best similarity first."""
    # shortcut: lexical only (no embeddings); Codex found BGE adds ~1 candidate on the corpus; upgrade if needed
    matches: list[dict[str, Any]] = []
    cand_trigrams = word_trigrams(text)
    cand_title_tokens = set(lexical_tokens(title))
    for row_id, row_title, row_text, row_key in existing:
        if row_key == key:
            matches.append({"id": row_id, "title": row_title, "similarity": 1.0})
            continue
        body_sim = jaccard(cand_trigrams, word_trigrams(row_text))
        if body_sim >= 0.90 and jaccard(cand_title_tokens, set(lexical_tokens(row_title))) >= 0.60:
            matches.append({"id": row_id, "title": row_title, "similarity": round(body_sim, 3)})
    matches.sort(key=lambda m: (-m["similarity"], m["id"]))
    return matches[:3]
