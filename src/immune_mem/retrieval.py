"""Calibrated bilingual retrieval over facts and vaccines, with abstention.

Every candidate gets one probability of being what the user is asking about:

1. **Words.** English/Spanish stems, weighted by rarity and matched through an FTS5 prefix index,
   plus *coverage*: how much of the question a memory explains.
2. **Meaning** (optional). Cosine similarity from a local embedding model.

A small logistic model fuses the signals. ``benchmarks/calibrate.py`` fits its weights on
``benchmarks/data/dev*.jsonl``. When nothing clears the threshold, recall returns nothing: an
irrelevant memory costs tokens and misleads the agent.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from .lang import DEFAULT_LANG, clean_query, terms, translations, weak_stems
from .models import FactRecord, VaccineRecord

if TYPE_CHECKING:
    from .semantic import Embedder
    from .store import ImmuneStore

MAX_QUERY_CHARS = 1200
MAX_QUERY_TERMS = 32
MAX_CANDIDATES = 300
MAX_SEMANTIC_DOCS = 20_000
SEMANTIC_TOP_K = 12
EMBED_TEXT_CHARS = 700

# Small databases must not make every word look common.
IDF_FLOOR_DOCS = 50
WEAK_WEIGHT = 0.35
TITLE_BOOST = 1.35
INDIRECT_HIT = 0.8  # glossary translation or longer compound of the same stem

# "You already have something like this", when saving. See ``benchmarks/bench_updates.py``.
SIMILAR_COVERAGE = 0.25
SIMILAR_COSINE = 0.45
MAX_SIMILAR = 3

# Anything clearly less likely than the best hit is left out.
RELATIVE_CUTOFF = 0.75


@dataclass(frozen=True)
class Calibration:
    """Logistic weights for one signal set, plus the probability needed to surface a memory."""

    weights: tuple[float, ...]
    bias: float
    threshold: float


# Feature order: see ``features``.
CALIBRATION: dict[str, Calibration] = {
    "words": Calibration((2.5514, 2.2405), -6.0967, 0.6),
    "semantic": Calibration((0.0547, 4.8298, 2.6359), -10.4587, 0.35),
}


@dataclass
class Candidate:
    """One memory under consideration, with its raw evidence and final probability."""

    record: FactRecord | VaccineRecord
    lexical: float = 0.0
    coverage: float = 0.0
    cosine: float | None = None  # None: no model, or the vector is not cached yet
    probability: float = 0.0
    threshold: float = 1.0
    matched: tuple[str, ...] = ()
    _stems: tuple[frozenset[str], frozenset[str]] = field(
        default=(frozenset(), frozenset()), repr=False
    )


def memory_title(record: FactRecord | VaccineRecord) -> str:
    if isinstance(record, FactRecord):
        return f"{record.scope} {record.key}"
    return record.symptom


def memory_text(record: FactRecord | VaccineRecord) -> str:
    """Text that represents a memory in the semantic index."""
    if isinstance(record, FactRecord):
        key = " ".join(record.key.replace("_", " ").replace("-", " ").replace(".", " ").split())
        text = f"{record.scope}, {key}: {record.value}"
    else:
        text = f"{record.symptom}. {record.root_cause}"
    return text[:EMBED_TEXT_CHARS]


def _memory_body(record: FactRecord | VaccineRecord) -> str:
    if isinstance(record, FactRecord):
        return f"{record.value} {record.tags}"
    return f"{record.root_cause} {record.verified_fix} {' '.join(record.triggers)}"


@lru_cache(maxsize=8192)
def _stem_set(text: str, lang: str) -> frozenset[str]:
    return frozenset(terms(text, lang))


def _hit_strength(term: str, alternatives: frozenset[str], stems: frozenset[str]) -> float:
    if term in stems:
        return 1.0
    if alternatives & stems:
        return INDIRECT_HIT
    if len(term) >= 5 and any(s.startswith(term) for s in stems):
        return INDIRECT_HIT
    return 0.0


def _score_words(query_terms: Sequence[str], cands: Sequence[Candidate], n: int, lang: str) -> None:
    weak = weak_stems(lang)
    alternatives = {t: translations(t, lang) for t in query_terms}
    for c in cands:
        title = _stem_set(memory_title(c.record), lang)
        c._stems = (title, title | _stem_set(_memory_body(c.record), lang))
    strengths = [
        {t: s for t in query_terms if (s := _hit_strength(t, alternatives[t], c._stems[1]))}
        for c in cands
    ]
    total_docs = max(n, IDF_FLOOR_DOCS)
    weight: dict[str, float] = {}
    for t in query_terms:
        df = min(total_docs, sum(1 for hits in strengths if t in hits))
        idf = math.log(1.0 + (total_docs + 0.5) / (df + 0.5))
        weight[t] = idf * (WEAK_WEIGHT if t in weak else 1.0)
    total = sum(weight.values()) or 1.0
    for c, hits in zip(cands, strengths, strict=True):
        title = c._stems[0]
        c.lexical = sum(
            weight[t] * s * (TITLE_BOOST if _hit_strength(t, alternatives[t], title) else 1.0)
            for t, s in hits.items()
        )
        c.coverage = min(1.0, sum(weight[t] * s for t, s in hits.items()) / total)
        c.matched = tuple(hits)


def features(c: Candidate, n_terms: int) -> list[float]:
    """Inputs of the logistic model, in the order of ``Calibration.weights``."""
    lexical = math.log1p(c.lexical)
    if c.cosine is not None:
        return [lexical, 1.0 / (1 + n_terms), c.cosine * 10.0]
    return [lexical, c.coverage]

def _calibrate(c: Candidate, n_terms: int) -> None:
    cal = CALIBRATION["words" if c.cosine is None else "semantic"]
    z = cal.bias + sum(w * x for w, x in zip(cal.weights, features(c, n_terms), strict=True))
    c.probability = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
    c.threshold = cal.threshold


def _score_meaning(
    store: ImmuneStore, embedder: Embedder, query: str, cands: Sequence[Candidate]
) -> None:
    import numpy as np

    from .semantic import cached_vectors, text_digest

    texts = [memory_text(c.record) for c in cands]
    vectors = cached_vectors(store, embedder, texts)
    q = np.asarray(embedder.embed([query], is_query=True)[0])
    known = [
        (c, v)
        for c, t in zip(cands, texts, strict=True)
        if (v := vectors.get(text_digest(t))) is not None
    ]
    if known:
        for (c, _), s in zip(known, (np.stack([v for _, v in known]) @ q).tolist(), strict=True):
            c.cosine = s

def find_candidates(
    store: ImmuneStore,
    query: str,
    *,
    lang: str = DEFAULT_LANG,
    embedder: Embedder | None = None,
    scope: str | None = None,
    tool_name: str | None = None,
    as_of_recorded: str | None = None,
    as_of_valid: str | None = None,
) -> tuple[list[Candidate], int, str]:
    """Return scored candidates, the number of content terms in the query, and the mode used."""
    from .vaccines import _tool_matches

    text = clean_query(query[:MAX_QUERY_CHARS], lang)
    query_terms = list(dict.fromkeys(terms(text, lang)))[:MAX_QUERY_TERMS]
    if not query_terms:
        return [], 0, "words"
    mode = "semantic" if embedder is not None else "words"

    lookups = list(dict.fromkeys(
        [*query_terms, *(alt for t in query_terms for alt in sorted(translations(t, lang)))]
    ))
    axes = {"as_of_recorded": as_of_recorded, "as_of_valid": as_of_valid, "scope": scope}
    facts = store.search_fact_words(lookups, limit=MAX_CANDIDATES, **axes)
    vaccines = store.search_vaccine_words(lookups, limit=MAX_CANDIDATES)
    if embedder is not None:
        seen_f, seen_v = {f.id for f in facts}, {v.id for v in vaccines}
        every_fact = store.query_facts_bitemporal(limit=MAX_SEMANTIC_DOCS, **axes)
        facts += [f for f in every_fact if f.id not in seen_f]
        vaccines += [v for v in store.list_active_vaccines() if v.id not in seen_v]
    vaccines = [
        v
        for v in vaccines
        if _tool_matches(v.tool_filter, tool_name)
        and (scope is None or v.scope in ("global", scope))
    ]

    cands = [Candidate(record=r) for r in (*facts, *vaccines)]
    if embedder is not None and cands:
        _score_meaning(store, embedder, text, cands)
    _score_words(query_terms, cands, store.count_memories(), lang)
    with_vector = [c for c in cands if c.cosine is not None]
    nearest = sorted(with_vector, key=lambda c: -(c.cosine or 0.0))[:SEMANTIC_TOP_K]
    keep = {id(c) for c in nearest}
    cands = [c for c in cands if c.lexical > 0 or id(c) in keep]
    for c in cands:
        _calibrate(c, len(query_terms))
    cands.sort(key=lambda c: (-c.probability, -c.lexical, c.record.uid))
    return cands, len(query_terms), mode


def select_relevant(
    candidates: Sequence[Candidate], *, min_relevance: float | None = None
) -> list[Candidate]:
    """Keep only what is confidently relevant; an empty list means "I do not know"."""
    if not candidates:
        return []
    kept = [
        c
        for c in candidates
        if c.probability >= (c.threshold if min_relevance is None else min_relevance)
    ]
    best = max((c.probability for c in kept), default=0.0)
    return [c for c in kept if c.probability >= RELATIVE_CUTOFF * best]


def similar_facts(
    store: ImmuneStore,
    fact: FactRecord,
    *,
    lang: str = DEFAULT_LANG,
    embedder: Embedder | None = None,
) -> list[FactRecord]:
    """Current facts that ``fact`` may have made outdated, closest first.

    Contradictions build up when the same thing is saved twice under different keys. Deciding
    whether one replaces the other takes judgement, so this only points at them.
    """
    found, _, _ = find_candidates(
        store, f"{fact.key.replace('_', ' ')}: {fact.value}", lang=lang, embedder=embedder
    )
    close = []
    for c in found:
        if not isinstance(c.record, FactRecord) or c.record.id == fact.id:
            continue
        score, needed = (
            (c.coverage, SIMILAR_COVERAGE) if c.cosine is None else (c.cosine, SIMILAR_COSINE)
        )
        if score >= needed:
            close.append((score / needed, c.record))
    close.sort(key=lambda x: (-x[0], x[1].uid))
    return [record for _, record in close[:MAX_SIMILAR]]


def index_embeddings(store: ImmuneStore, embedder: Embedder) -> dict[str, Any]:
    """Embed every current memory and drop vectors whose text no longer exists."""
    from .semantic import cached_vectors, text_digest

    records = (*store.list_all_facts(), *store.list_vaccines())
    texts = [memory_text(r) for r in records]
    vectors = cached_vectors(store, embedder, texts, max_new=len(texts))
    removed = store.prune_embeddings(embedder.name, {text_digest(t) for t in texts})
    return {
        "model": embedder.name,
        "memories": len(records),
        "vectors": len(vectors),
        "removed": removed,
    }
