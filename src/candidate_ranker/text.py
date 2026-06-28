"""Text normalization and lightweight retrieval utilities."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

from .taxonomy import (
    CAPABILITY_ALIASES,
    DOMAIN_ALIASES,
    ROLE_FAMILIES,
    SENIORITY,
    SKILL_ALIASES,
)

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.-]*")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "our", "that", "the", "their",
    "this", "to", "we", "will", "with", "you", "your", "role", "candidate",
    "looking", "seeking", "work", "working", "ability", "strong", "good",
    "age", "aged", "gender", "male", "female", "nonbinary", "race", "racial",
    "ethnicity", "religion", "religious", "disability", "disabled", "married",
    "marital", "nationality",
}
SENSITIVE_VALUE_RE = re.compile(
    r"\b(?:age|aged)\s*:?\s*\d+\b|"
    r"\b(?:hindu|muslim|christian|sikh|jain|buddhist)\b|"
    r"\b(?:non-binary|man|woman)\b",
    re.I,
)


def _compile_taxonomy(
    taxonomy: dict[str, tuple[str, ...]],
) -> tuple[re.Pattern[str], dict[str, str]]:
    alias_to_canonical = {
        alias.lower(): canonical
        for canonical, aliases in taxonomy.items()
        for alias in aliases
    }
    alternatives = "|".join(
        re.escape(alias)
        for alias in sorted(alias_to_canonical, key=lambda item: (-len(item), item))
    )
    pattern = re.compile(rf"(?<![a-z0-9])(?:{alternatives})(?![a-z0-9])")
    return pattern, alias_to_canonical


SKILL_INDEX = _compile_taxonomy(SKILL_ALIASES)
CAPABILITY_INDEX = _compile_taxonomy(CAPABILITY_ALIASES)
DOMAIN_INDEX = _compile_taxonomy(DOMAIN_ALIASES)


def normalize(value: object) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).lower().strip())


def tokens(text: str) -> list[str]:
    redacted = SENSITIVE_VALUE_RE.sub(" ", normalize(text))
    return [t for t in TOKEN_RE.findall(redacted) if t not in STOPWORDS and len(t) > 1]


def phrases(text: str) -> set[str]:
    ts = tokens(text)
    result = set(ts)
    result.update(" ".join(ts[i:i + 2]) for i in range(len(ts) - 1))
    result.update(" ".join(ts[i:i + 3]) for i in range(len(ts) - 2))
    return result


def extract_skills(text: str) -> set[str]:
    return _extract_aliases(text, SKILL_INDEX)


def _extract_aliases(
    text: str,
    taxonomy: tuple[re.Pattern[str], dict[str, str]],
) -> set[str]:
    pattern, aliases = taxonomy
    return {aliases[match.group(0)] for match in pattern.finditer(normalize(text))}


def extract_capabilities(text: str) -> set[str]:
    return _extract_aliases(text, CAPABILITY_INDEX)


def extract_domains(text: str) -> set[str]:
    return _extract_aliases(text, DOMAIN_INDEX)


def role_family(title: str) -> str | None:
    value = normalize(title)
    for family, aliases in ROLE_FAMILIES.items():
        if any(alias in value for alias in aliases):
            return family
    return None


def seniority(title: str) -> int | None:
    value = normalize(title)
    levels = [level for term, level in SENIORITY.items() if re.search(rf"\b{re.escape(term)}\b", value)]
    return max(levels) if levels else None


def cosine_similarity(left: str, right: str, idf: dict[str, float] | None = None) -> float:
    return cosine_token_lists(tokens(left), tokens(right), idf)


def cosine_token_lists(
    left: list[str],
    right: list[str],
    idf: dict[str, float] | None = None,
) -> float:
    a, b = Counter(left), Counter(right)
    if not a or not b:
        return 0.0
    weights = idf or {}
    dot = sum(count * b.get(term, 0) * weights.get(term, 1.0) ** 2 for term, count in a.items())
    norm_a = math.sqrt(sum((count * weights.get(term, 1.0)) ** 2 for term, count in a.items()))
    norm_b = math.sqrt(sum((count * weights.get(term, 1.0)) ** 2 for term, count in b.items()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def build_idf(documents: Iterable[str]) -> dict[str, float]:
    return build_idf_from_tokens(tokens(doc) for doc in documents)


def build_idf_from_tokens(documents: Iterable[list[str]]) -> dict[str, float]:
    docs = [set(document) for document in documents]
    count = len(docs)
    frequency = Counter(term for doc in docs for term in doc)
    return {term: math.log((count + 1) / (df + 1)) + 1 for term, df in frequency.items()}


def top_evidence_terms(job_text: str, candidate_text: str, idf: dict[str, float], limit: int = 6) -> list[str]:
    shared = set(tokens(job_text)) & set(tokens(candidate_text))
    return sorted(shared, key=lambda term: (-idf.get(term, 1.0), term))[:limit]


def top_evidence_snippets(
    job_text: str,
    candidate_text: str,
    idf: dict[str, float],
    limit: int = 2,
) -> list[str]:
    fragments = [
        fragment.strip(" -\t")
        for fragment in re.split(r"[\n\r;]+|(?<=[.!?])\s+", candidate_text)
        if len(tokens(fragment)) >= 3
    ]
    scored = [(cosine_similarity(job_text, fragment, idf), fragment) for fragment in fragments]
    return [fragment[:240] for score, fragment in sorted(scored, key=lambda item: -item[0]) if score > 0][:limit]
