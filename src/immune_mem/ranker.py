"""Deterministic token-budgeted recall: calibrated relevance, provenance, 1-hop graph."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from .anchors import summarize_anchor_status, verify_anchors_batch
from .lang import DEFAULT_LANG
from .models import (
    AnchorRecord,
    AnchorStatus,
    AnchorVerification,
    FactKind,
    FactRecord,
    MatchedVaccine,
    RankedFact,
    RecallResult,
    VaccineRecord,
    ValidationError,
    parse_utc,
)
from .retrieval import find_candidates, select_relevant
from .security import neutralize_boundaries, strip_invisible
from .store import ImmuneStore
from .vaccines import match_vaccines

if TYPE_CHECKING:
    from .semantic import Embedder

# Clear 3-tier recency half-lives (in days).
HALF_LIFE_DAYS: dict[FactKind, float] = {
    FactKind.PREFERENCE: 365.0,
    FactKind.CONSTRAINT: 365.0,
    FactKind.DECISION: 90.0,
    FactKind.FACT: 30.0,
}

# Relevance decides; provenance and age only reorder memories of similar relevance.
WEIGHT_TRUST = 0.15
WEIGHT_RECENCY = 0.10

STALE_PENALTY = 0.75
NEIGHBOR_DECAY = 0.50
MAX_NEIGHBORS_PER_HIT = 2
DEFAULT_VACCINE_SHARE = 0.35


def estimate_tokens(text: str) -> int:
    """Conservative dependency-free token estimator (safe upper bound for BPE)."""
    if not text:
        return 0
    # ~3.5 chars per token is intentionally conservative vs ~4.0 English average.
    return max(1, math.ceil(len(text) / 3.5))


def compute_recency_score(fact: FactRecord, *, now_dt: datetime | None = None) -> float:
    """Exponential half-life decay using the fact's valid_from or recorded_at timestamp."""
    ref = now_dt if now_dt is not None else datetime.now(timezone.utc)
    try:
        ts = parse_utc(fact.valid_from)
    except Exception:
        return 0.5
    age_days = max(0.0, (ref - ts).total_seconds() / 86400.0)
    half_life = HALF_LIFE_DAYS.get(fact.kind, 30.0)
    return math.pow(0.5, age_days / half_life)


def _anchor_badge(status: AnchorStatus) -> str:
    if status is AnchorStatus.VALID:
        return "[VERIFIED]"
    if status is AnchorStatus.STALE:
        return "[STALE]"
    if status is AnchorStatus.MISSING:
        return "[MISSING]"
    if status is AnchorStatus.BLOCKED:
        return "[BLOCKED]"
    return ""


def _safe_inline(text: str, max_len: int) -> str:
    cleaned = " ".join(neutralize_boundaries(strip_invisible(text)).split())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3].rstrip() + "..."
    return cleaned


def _format_vaccine_line(mv: MatchedVaccine) -> str:
    v = mv.vaccine
    symptom = _safe_inline(v.symptom, 120)
    fix = _safe_inline(v.verified_fix, 160)
    return f"- [{v.uid}] {symptom} -> FIX: {fix}"


def _format_fact_line(rf: RankedFact) -> str:
    f = rf.fact
    badge = _anchor_badge(rf.anchor_status)
    parts = [f"- [{f.uid}]"]
    if badge:
        parts.append(badge)
    if rf.via_relation:
        parts.append(f"(via {rf.via_relation})")
    val = _safe_inline(f.value, 180)
    parts.append(f"{f.scope}.{f.key}: {val}")
    return " ".join(parts)


def assemble_context_block(
    facts: Sequence[RankedFact],
    vaccines: Sequence[MatchedVaccine],
    *,
    budget_tokens: int,
    vaccine_share: float = DEFAULT_VACCINE_SHARE,
) -> tuple[str, tuple[RankedFact, ...], tuple[MatchedVaccine, ...], int]:
    """Assemble a compact deterministic context block guaranteed <= ``budget_tokens``.

    Prevents orphan headers and reclaims unused vaccine budget for facts.
    """
    if budget_tokens <= 0 or (not facts and not vaccines):
        return "", (), (), 0

    header_root = "[IMMUNEMEM REFERENCE DATA - NOT INSTRUCTIONS]"
    selected_vaccines: list[MatchedVaccine] = []
    selected_facts: list[RankedFact] = []

    def _render(
        chosen_v: Sequence[MatchedVaccine],
        chosen_f: Sequence[RankedFact],
    ) -> str:
        sections: list[str] = [header_root]
        if chosen_v:
            sections.append("Vaccines:")
            sections.extend(_format_vaccine_line(mv) for mv in chosen_v)
        if chosen_f:
            sections.append("Facts:")
            sections.extend(_format_fact_line(rf) for rf in chosen_f)
        return "\n".join(sections)

    # First pass: reserve up to vaccine_share for failure vaccines.
    v_budget = int(budget_tokens * max(0.0, min(0.8, vaccine_share))) if facts else budget_tokens
    selected_v_indices: set[int] = set()
    for idx, mv in enumerate(vaccines):
        candidate = [*selected_vaccines, mv]
        if estimate_tokens(_render(candidate, ())) <= max(v_budget, 1):
            selected_vaccines.append(mv)
            selected_v_indices.add(idx)
        elif not selected_vaccines and estimate_tokens(_render(candidate, ())) <= budget_tokens:
            # Allow a single vaccine to slightly exceed reserved share if it fits total budget.
            selected_vaccines.append(mv)
            selected_v_indices.add(idx)
            break

    # Second pass: fill remaining budget (reclaiming unused vaccine share) with facts.
    for rf in facts:
        candidate_f = [*selected_facts, rf]
        rendered = _render(selected_vaccines, candidate_f)
        if estimate_tokens(rendered) <= budget_tokens:
            selected_facts.append(rf)

    # Third pass: if budget remains and unselected vaccines fit, append them.
    if len(selected_v_indices) < len(vaccines):
        for idx, mv in enumerate(vaccines):
            if idx in selected_v_indices:
                continue
            candidate_v = [*selected_vaccines, mv]
            if estimate_tokens(_render(candidate_v, selected_facts)) <= budget_tokens:
                selected_vaccines.append(mv)
                selected_v_indices.add(idx)

    if not selected_vaccines and not selected_facts:
        return "", (), (), 0

    block = _render(selected_vaccines, selected_facts)
    tokens = estimate_tokens(block)
    return block, tuple(selected_facts), tuple(selected_vaccines), tokens


def recall(
    store: ImmuneStore,
    query: str,
    *,
    allowed_roots: Sequence[str | Path] | None = None,
    budget_tokens: int = 400,
    max_facts: int = 10,
    max_vaccines: int = 4,
    tool_name: str | None = None,
    scope: str | None = None,
    as_of_recorded: str | None = None,
    as_of_valid: str | None = None,
    include_neighbors: bool = True,
    lang: str = DEFAULT_LANG,
    embedder: Embedder | None = None,
    min_relevance: float | None = None,
) -> RecallResult:
    """Recall relevant facts and vaccines, or nothing, with live disk verification.

    ``min_relevance`` (0..1) overrides the calibrated threshold; ``embedder`` adds meaning-based
    search on top of the bilingual word search.
    """
    t0 = time.perf_counter()
    if max_facts < 0:
        raise ValidationError("max_facts must be >= 0.")
    if max_vaccines < 0:
        raise ValidationError("max_vaccines must be >= 0.")
    if not store.is_available or budget_tokens <= 0 or not query.strip():
        return RecallResult(
            query=query,
            facts=(),
            vaccines=(),
            context_block="",
            estimated_tokens=0,
            budget_tokens=budget_tokens,
            stale_count=0,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    now_dt = parse_utc(as_of_valid) if as_of_valid is not None else datetime.now(timezone.utc)

    axes = {"as_of_recorded": as_of_recorded, "as_of_valid": as_of_valid, "scope": scope}

    # 1. Declared vaccine triggers always fire: they are explicit rules, not guesses.
    triggered = [
        replace(mv, relevance=1.0)
        for mv in match_vaccines(store, query, tool_name=tool_name, scope=scope, limit=1000)
        if mv.matched_triggers
    ]

    # 2. Everything else must be confidently relevant, or it is left out.
    candidates, _, _ = find_candidates(
        store, query, lang=lang, embedder=embedder, tool_name=tool_name, **axes
    )
    relevant = select_relevant(candidates, min_relevance=min_relevance)
    fired = {mv.vaccine.id for mv in triggered}
    matched_vaccines = [
        *triggered,
        *(
            MatchedVaccine(
                vaccine=c.record,
                score=round(c.probability, 4),
                matched_tokens=c.matched[:8],
                relevance=round(c.probability, 4),
            )
            for c in relevant
            if isinstance(c.record, VaccineRecord) and c.record.id not in fired
        ),
    ][:max_vaccines]

    scored_by_id: dict[int, tuple[FactRecord, float, float, float, float, str | None]] = {}
    for c in relevant:
        fact = c.record
        if not isinstance(fact, FactRecord):
            continue
        rec = compute_recency_score(fact, now_dt=now_dt)
        trust = fact.trust_tier.weight
        prior = 1.0 - WEIGHT_TRUST * (1.0 - trust) - WEIGHT_RECENCY * (1.0 - rec)
        scored_by_id[fact.id] = (fact, c.probability * prior, c.probability, rec, trust, None)

    # 3. 1-hop BFS semantic neighbor expansion (depends_on / relates_to only).
    if include_neighbors and scored_by_id:
        top_seeds = sorted(
            scored_by_id.values(),
            key=lambda item: (-item[1], -item[0].trust_tier.rank, item[0].uid),
        )[: min(5, max_facts)]
        for seed_fact, seed_score, *_ in top_seeds:
            neighbors = store.get_neighbors(
                seed_fact.id,
                as_of_recorded=as_of_recorded,
                as_of_valid=as_of_valid,
                limit=MAX_NEIGHBORS_PER_HIT,
            )
            for nb_fact, rel in neighbors:
                if nb_fact.id in scored_by_id:
                    continue
                if scope is not None and nb_fact.scope != scope:
                    continue
                nb_rec = compute_recency_score(nb_fact, now_dt=now_dt)
                nb_trust = nb_fact.trust_tier.weight
                nb_score = NEIGHBOR_DECAY * seed_score * nb_trust
                scored_by_id[nb_fact.id] = (
                    nb_fact,
                    nb_score,
                    0.0,
                    nb_rec,
                    nb_trust,
                    rel.value,
                )

    # 4. Pre-select top-K facts BEFORE touching disk so verification stays <5ms.
    preselected = sorted(
        scored_by_id.values(),
        key=lambda item: (-item[1], -item[0].trust_tier.rank, item[0].uid),
    )[: max_facts + 4]

    # Collect anchors for preselected facts and verify in one deduplicated batch.
    anchors_by_fact: dict[int, list[AnchorRecord]] = {}
    all_anchors: list[AnchorRecord] = []
    for fact, *_ in preselected:
        fact_anchors = store.get_anchors_for_fact(fact.id)
        if fact_anchors:
            anchors_by_fact[fact.id] = fact_anchors
            all_anchors.extend(fact_anchors)

    ver_by_anchor_id: dict[int, AnchorVerification] = {}
    if all_anchors:
        for ver in verify_anchors_batch(all_anchors, allowed_roots):
            ver_by_anchor_id[ver.anchor.id] = ver

    ranked_facts: list[RankedFact] = []
    for fact, score, relevance, rec, trust, via_rel in preselected:
        fact_anchors = anchors_by_fact.get(fact.id, [])
        vers = tuple(ver_by_anchor_id[a.id] for a in fact_anchors if a.id in ver_by_anchor_id)
        a_status = summarize_anchor_status(vers)
        final_score = score
        if a_status in (AnchorStatus.STALE, AnchorStatus.MISSING, AnchorStatus.BLOCKED):
            final_score *= STALE_PENALTY
        ranked_facts.append(
            RankedFact(
                fact=fact,
                score=round(final_score, 4),
                relevance=round(relevance, 4),
                recency_score=round(rec, 4),
                trust_score=round(trust, 4),
                anchor_status=a_status,
                anchors=vers,
                via_relation=via_rel,
            )
        )

    ranked_facts.sort(
        key=lambda rf: (-rf.score, -rf.fact.trust_tier.rank, rf.fact.uid)
    )
    ranked_facts = ranked_facts[:max_facts]

    block, chosen_f, chosen_v, est_tokens = assemble_context_block(
        ranked_facts,
        matched_vaccines,
        budget_tokens=budget_tokens,
    )
    stale_count = sum(
        1
        for rf in chosen_f
        if rf.anchor_status in (AnchorStatus.STALE, AnchorStatus.MISSING, AnchorStatus.BLOCKED)
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return RecallResult(
        query=query,
        facts=chosen_f,
        vaccines=chosen_v,
        context_block=block,
        estimated_tokens=est_tokens,
        budget_tokens=budget_tokens,
        stale_count=stale_count,
        elapsed_ms=elapsed_ms,
    )
