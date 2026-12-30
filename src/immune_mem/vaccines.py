"""Procedural failure-vaccine immune engine with O(n) bounded-wildcard triggers.

Guarantees zero backtracking regex: triggers are matched using pure sequential
``str.find()`` over validated wildcard segments (max 128 chars, max 2 ``*``).
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Sequence

from .models import (
    MatchedVaccine,
    NotFoundError,
    SecurityPolicyError,
    Transport,
    TrustTier,
    VaccineRecord,
    VaccineStatus,
    ValidationError,
    utc_now,
)
from .security import detection_shadow, enforce_write_policy, sanitize_field
from .store import ImmuneStore, _row_to_vaccine

# Bounded trigger grammar limits (strictly O(n) matching, zero ReDoS).
MAX_TRIGGER_LEN = 128
MAX_WILDCARDS = 2
MAX_HOOK_INPUT_CHARS = 4096

# Small-corpus IDF smoothing floor so vaccines fire even when N=1..5.
IDF_FLOOR_DOCS = 20

# Default minimum score required for a vaccine match to be surfaced.
DEFAULT_MIN_SCORE = 2.0

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "when",
        "where",
        "what",
        "which",
        "have",
        "has",
        "had",
        "not",
        "but",
        "are",
        "was",
        "were",
        "will",
        "would",
        "could",
        "should",
        "can",
        "may",
        "might",
        "about",
        "after",
        "before",
        "does",
        "did",
        "doing",
        "just",
        "only",
        "also",
        "very",
        "more",
        "most",
        "some",
        "any",
        "all",
        "our",
        "your",
        "their",
        "then",
        "than",
        "use",
        "using",
        "used",
    }
)


def validate_trigger(pattern: str) -> str:
    """Validate and normalize a bounded wildcard trigger pattern.

    Rules:
    - Stripped, non-empty, <= 128 characters.
    - At most 2 ``*`` wildcards.
    - No newline or NUL characters.
    """
    if "\x00" in pattern or "\n" in pattern or "\r" in pattern:
        raise ValidationError("Vaccine trigger must be a single line without NUL bytes.")
    cleaned = pattern.strip().lower()
    if not cleaned:
        raise ValidationError("Vaccine trigger must not be empty.")
    if len(cleaned) > MAX_TRIGGER_LEN:
        raise ValidationError(
            f"Vaccine trigger exceeds max length of {MAX_TRIGGER_LEN} characters."
        )
    if cleaned.count("*") > MAX_WILDCARDS:
        raise ValidationError(
            f"Vaccine trigger may contain at most {MAX_WILDCARDS} '*' wildcards."
        )
    if not cleaned.replace("*", "").strip():
        raise ValidationError("Vaccine trigger must contain at least one literal character.")
    normalized = detection_shadow(cleaned)
    if not normalized.replace("*", "").strip():
        raise ValidationError(
            "Vaccine trigger must contain at least one visible literal character "
            "after Unicode normalization."
        )
    return cleaned


def match_bounded_wildcard(pattern: str, text: str) -> bool:
    """Match a pattern with at most 2 ``*`` wildcards against ``text`` in O(n) time.

    Uses sequential ``str.find()`` only — zero ``re`` or ``fnmatch`` usage.
    """
    if not pattern:
        return False
    if "*" not in pattern:
        return pattern in text

    parts = pattern.split("*")
    if len(parts) - 1 > MAX_WILDCARDS:
        return False

    # Case 1: only non-empty parts are searched sequentially from left to right.
    pos = 0
    for segment in parts:
        if not segment:
            continue
        idx = text.find(segment, pos)
        if idx == -1:
            return False
        pos = idx + len(segment)
    return True


def _tokenize(text: str) -> list[str]:
    """Extract normalized alphanumeric/identifier tokens preserving compound shapes."""
    tokens: list[str] = []
    buf: list[str] = []
    for ch in text:
        if ch.isalnum() or ch in "._-:/":
            buf.append(ch)
        else:
            if buf:
                tok = "".join(buf).strip("._-:/").lower()
                if len(tok) >= 2 and tok not in _STOPWORDS:
                    tokens.append(tok)
                buf = []
    if buf:
        tok = "".join(buf).strip("._-:/").lower()
        if len(tok) >= 2 and tok not in _STOPWORDS:
            tokens.append(tok)
    return list(dict.fromkeys(tokens))


def _is_technical_token(token: str) -> bool:
    """Return True if token looks like an identifier, flag, error code, or path."""
    if any(ch in token for ch in "._-:/"):
        return True
    return any(ch.isdigit() for ch in token) and any(ch.isalpha() for ch in token)


def _compute_smoothed_idf(df: int, n_docs: int) -> float:
    """BM25-style IDF with small-corpus floor so N=1..5 databases remain responsive."""
    effective_n = max(n_docs, IDF_FLOOR_DOCS)
    return math.log(1.0 + (effective_n - df + 0.5) / (df + 0.5))


def _tool_matches(tool_filter: str, tool_name: str | None) -> bool:
    """Return True if vaccine applies to the current hook/query tool context."""
    tf = tool_filter.strip().lower()
    if not tf:
        return True
    if not tool_name:
        return False
    allowed = {part.strip() for part in tf.split(",") if part.strip()}
    return tool_name.strip().lower() in allowed


def add_vaccine(
    store: ImmuneStore,
    *,
    symptom: str,
    root_cause: str,
    verified_fix: str,
    triggers: Sequence[str] = (),
    tool_filter: str = "",
    scope: str = "global",
    trust_tier: TrustTier = TrustTier.USER_DIRECT,
    transport: Transport = Transport.CLI,
    uid: str | None = None,
) -> VaccineRecord:
    """Validate, sanitize, and persist a failure vaccine.

    - ``UNTRUSTED_EXTERNAL`` writes are strictly blocked.
    - ``MCP`` writes default to ``pending_review`` so unreviewed external tool
      suggestions never enter the live immune system without owner approval.
    """
    if trust_tier is TrustTier.UNTRUSTED_EXTERNAL:
        raise SecurityPolicyError(
            "UNTRUSTED_EXTERNAL content is blocked from writing failure vaccines."
        )

    policy = enforce_write_policy(
        trust_tier,
        transport,
        (symptom, root_cause, verified_fix, tool_filter, scope, *triggers),
    )

    clean_symptom, r1 = sanitize_field(symptom.strip())
    clean_root, r2 = sanitize_field(root_cause.strip())
    clean_fix, r3 = sanitize_field(verified_fix.strip())
    clean_scope, r4 = sanitize_field(scope.strip() or "global")
    clean_tool_filter, _ = sanitize_field(tool_filter.strip())

    if not clean_symptom or not clean_root or not clean_fix:
        raise ValidationError("symptom, root_cause, and verified_fix must all be non-empty.")

    validated_triggers: list[str] = []
    for raw in triggers:
        t_clean, _ = sanitize_field(raw)
        if not t_clean.strip():
            continue
        validated_triggers.append(validate_trigger(t_clean))
    deduped_triggers = list(dict.fromkeys(validated_triggers))

    # MCP vaccines enter quarantine until explicitly approved via CLI.
    initial_status = (
        VaccineStatus.PENDING_REVIEW if transport is Transport.MCP else VaccineStatus.ACTIVE
    )
    vaccine_uid = uid or f"v_{uuid.uuid4().hex[:12]}"
    now = utc_now()
    all_redactions = tuple(dict.fromkeys((*r1, *r2, *r3, *r4)))

    with store._write_tx() as conn:
        cur = conn.execute(
            """
            INSERT INTO vaccines(
                uid, symptom, root_cause, verified_fix, triggers_json,
                tool_filter, scope, trust_tier, status, hit_count,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (
                vaccine_uid,
                clean_symptom,
                clean_root,
                clean_fix,
                json.dumps(deduped_triggers, ensure_ascii=True),
                clean_tool_filter,
                clean_scope,
                trust_tier.value,
                initial_status.value,
                now,
                now,
            ),
        )
        vaccine_id = int(cur.lastrowid)
        store._append_audit(
            conn,
            recorded_at=now,
            action="add_vaccine",
            transport=transport,
            target_uid=vaccine_uid,
            payload={
                "redactions": list(all_redactions),
                "scope": clean_scope,
                "status": initial_status.value,
                "tool_filter": clean_tool_filter,
                "trigger_count": len(deduped_triggers),
                "trust_tier": trust_tier.value,
                "warnings": list(policy.warnings),
            },
        )
        row = conn.execute("SELECT * FROM vaccines WHERE id = ?", (vaccine_id,)).fetchone()
        assert row is not None
        return _row_to_vaccine(row)


def review_vaccine(
    store: ImmuneStore,
    *,
    uid: str,
    decision: VaccineStatus,
    transport: Transport = Transport.CLI,
    trust_tier: TrustTier = TrustTier.USER_DIRECT,
) -> VaccineRecord:
    """Approve, reject, or retract a vaccine (CLI USER_DIRECT only)."""
    if transport is not Transport.CLI or trust_tier is not TrustTier.USER_DIRECT:
        raise SecurityPolicyError("Only local CLI USER_DIRECT may review or approve vaccines.")
    if decision not in (VaccineStatus.ACTIVE, VaccineStatus.REJECTED, VaccineStatus.RETRACTED):
        raise ValidationError(f"Unsupported review decision status: {decision.value}")

    now = utc_now()
    with store._write_tx() as conn:
        row = conn.execute("SELECT * FROM vaccines WHERE uid = ?", (uid,)).fetchone()
        if row is None:
            raise NotFoundError(f"Vaccine not found: {uid}")
        conn.execute(
            "UPDATE vaccines SET status = ?, updated_at = ? WHERE id = ?",
            (decision.value, now, int(row["id"])),
        )
        store._append_audit(
            conn,
            recorded_at=now,
            action=f"review_vaccine_{decision.value}",
            transport=transport,
            target_uid=uid,
            payload={"new_status": decision.value, "old_status": str(row["status"])},
        )
        updated = conn.execute("SELECT * FROM vaccines WHERE id = ?", (int(row["id"]),)).fetchone()
        assert updated is not None
        return _row_to_vaccine(updated)


def match_vaccines(
    store: ImmuneStore,
    query: str,
    *,
    tool_name: str | None = None,
    scope: str | None = None,
    limit: int = 5,
    min_score: float = DEFAULT_MIN_SCORE,
    max_input_chars: int = MAX_HOOK_INPUT_CHARS,
) -> list[MatchedVaccine]:
    """Match incoming prompts or tool payloads against active vaccines.

    Combines:
    1. Pure O(n) bounded-wildcard trigger matches (deterministic boost).
    2. Smoothed compound-token IDF overlap across symptom/root_cause/verified_fix.
    3. Technical-token boost (identifiers, flags, paths, error codes).
    """
    if not store.is_available or not query or limit <= 0:
        return []

    sliced = query[:max_input_chars]
    shadow_query = detection_shadow(sliced)
    query_tokens = _tokenize(shadow_query)
    if not shadow_query.strip():
        return []

    active = store.list_vaccines(status=VaccineStatus.ACTIVE)
    if not active:
        return []

    candidates = [
        v
        for v in active
        if _tool_matches(v.tool_filter, tool_name)
        and (scope is None or v.scope in ("global", scope))
    ]
    if not candidates:
        return []

    # Build document token sets for smoothed IDF.
    doc_tokens_by_id: dict[int, set[str]] = {}
    df_counts: dict[str, int] = {}
    for v in candidates:
        joined_triggers = " ".join(v.triggers)
        blob = detection_shadow(
            f"{v.symptom} {v.root_cause} {v.verified_fix} {joined_triggers}"
        )
        toks = set(_tokenize(blob))
        doc_tokens_by_id[v.id] = toks
        for tok in toks:
            df_counts[tok] = df_counts.get(tok, 0) + 1

    n_docs = len(candidates)
    results: list[MatchedVaccine] = []
    for v in candidates:
        matched_triggers: list[str] = []
        for trig in v.triggers:
            trig_norm = detection_shadow(trig)
            if trig_norm and match_bounded_wildcard(trig_norm, shadow_query):
                matched_triggers.append(trig)

        doc_toks = doc_tokens_by_id[v.id]
        matched_tokens: list[str] = []
        idf_score = 0.0
        for tok in query_tokens:
            if tok in doc_toks:
                matched_tokens.append(tok)
                base_idf = _compute_smoothed_idf(df_counts.get(tok, 1), n_docs)
                tech_mult = 1.35 if _is_technical_token(tok) else 1.0
                idf_score += base_idf * tech_mult

        trigger_boost = 0.0
        if matched_triggers:
            # Literal/wildcard triggers deterministically clear min_score even on N=1.
            trigger_boost = 3.5 + 1.25 * (len(matched_triggers) - 1)

        raw_score = (idf_score + trigger_boost) * v.trust_tier.weight
        if raw_score < min_score:
            continue
        results.append(
            MatchedVaccine(
                vaccine=v,
                score=round(raw_score, 4),
                matched_triggers=tuple(matched_triggers),
                matched_tokens=tuple(matched_tokens[:8]),
            )
        )

    results.sort(
        key=lambda mv: (-mv.score, -mv.vaccine.trust_tier.rank, mv.vaccine.uid)
    )
    return results[:limit]
