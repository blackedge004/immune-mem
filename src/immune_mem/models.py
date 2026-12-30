"""Core domain models, enums, canonical UTC timestamps, and typed exceptions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

# Canonical fixed-width UTC timestamp format: YYYY-MM-DDTHH:MM:SS.ffffffZ (27 chars)
UTC_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"


class ImmuneMemError(Exception):
    """Base exception for all ImmuneMem domain errors."""


class ValidationError(ImmuneMemError):
    """Raised when input fails schema, temporal, or invariant validation."""


class SecurityPolicyError(ImmuneMemError):
    """Raised when a write violates trust-tier caps or prompt-injection defenses."""


class ConflictError(ImmuneMemError):
    """Raised on overlapping valid-time facts or cyclic causal DAG edges."""


class NotFoundError(ImmuneMemError):
    """Raised when a referenced fact, vaccine, or anchor does not exist."""


class AnchorSecurityError(ImmuneMemError):
    """Raised when an evidence anchor path violates root containment or path rules."""


class TrustTier(str, Enum):
    """Strict 4-tier provenance hierarchy for memory writes and ranking."""

    UNTRUSTED_EXTERNAL = "untrusted_external"
    LOCAL_FILE = "local_file"
    VERIFIED_EXECUTION = "verified_execution"
    USER_DIRECT = "user_direct"

    @property
    def rank(self) -> int:
        return _TRUST_RANK[self]

    @property
    def weight(self) -> float:
        return _TRUST_WEIGHT[self]


_TRUST_RANK: dict[TrustTier, int] = {
    TrustTier.UNTRUSTED_EXTERNAL: 1,
    TrustTier.LOCAL_FILE: 2,
    TrustTier.VERIFIED_EXECUTION: 3,
    TrustTier.USER_DIRECT: 4,
}

_TRUST_WEIGHT: dict[TrustTier, float] = {
    TrustTier.UNTRUSTED_EXTERNAL: 0.25,
    TrustTier.LOCAL_FILE: 0.65,
    TrustTier.VERIFIED_EXECUTION: 0.85,
    TrustTier.USER_DIRECT: 1.0,
}


class Transport(str, Enum):
    """Origin transport enforcing hard write-trust ceilings."""

    CLI = "cli"
    HOOK = "hook"
    MCP = "mcp"


class FactKind(str, Enum):
    """Classification of stored knowledge items."""

    FACT = "fact"
    PREFERENCE = "preference"
    DECISION = "decision"
    CONSTRAINT = "constraint"


class FactStatus(str, Enum):
    """Transaction-level lifecycle state of a fact row.

    NOTE: Staleness is intentionally NOT stored here; it is derived dynamically
    per disk anchor so lifecycle state and STALE->VALID recovery remain intact.
    """

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    RETRACTED = "retracted"


class VaccineStatus(str, Enum):
    """Review lifecycle state of a failure vaccine."""

    ACTIVE = "active"
    PENDING_REVIEW = "pending_review"
    REJECTED = "rejected"
    RETRACTED = "retracted"


class EdgeRelation(str, Enum):
    """Typed causal and semantic edges in the memory graph."""

    SUPERSEDES = "supersedes"
    TRUNCATED_FROM = "truncated_from"
    DEPENDS_ON = "depends_on"
    RELATES_TO = "relates_to"


class AnchorStatus(str, Enum):
    """Live disk verification outcome for a single evidence anchor."""

    VALID = "valid"
    STALE = "stale"
    MISSING = "missing"
    UNVERIFIED = "unverified"
    BLOCKED = "blocked"


class SupersedeMode(str, Enum):
    """Explicit bi-temporal supersede semantics."""

    CORRECTION = "correction"
    EVOLUTION = "evolution"


def utc_now() -> str:
    """Return the current UTC instant as a canonical 27-char ISO-8601 string."""
    return datetime.now(timezone.utc).strftime(UTC_FORMAT)


def normalize_utc(value: str | datetime) -> str:
    """Normalize an ISO-8601 string or datetime into canonical 27-char UTC format.

    Naive timestamps are rejected to prevent silent local-timezone drift.
    """
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValidationError("Timestamp must not be empty.")
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValidationError(f"Invalid ISO-8601 timestamp: {value!r}") from exc
    else:
        raise ValidationError(f"Unsupported timestamp type: {type(value).__name__}")

    if dt.tzinfo is None:
        raise ValidationError(
            f"Timestamp must be timezone-aware (UTC 'Z' or explicit offset): {value!r}"
        )
    return dt.astimezone(timezone.utc).strftime(UTC_FORMAT)


def parse_utc(value: str) -> datetime:
    """Parse a canonical or timezone-aware ISO-8601 string into an aware UTC datetime."""
    canonical = normalize_utc(value)
    return datetime.strptime(canonical, UTC_FORMAT).replace(tzinfo=timezone.utc)


def intervals_overlap(
    start_a: str,
    end_a: str | None,
    start_b: str,
    end_b: str | None,
) -> bool:
    """Return True if half-open valid-time intervals [start, end) overlap.

    ``None`` represents +infinity. Assumes canonical 27-char UTC strings so
    lexicographical comparison equals chronological comparison.
    """
    if end_a is not None and end_a <= start_b:
        return False
    return not (end_b is not None and end_b <= start_a)


@dataclass(frozen=True)
class AnchorSpec:
    """Input specification for attaching a disk evidence anchor to a fact."""

    path: str
    line_start: int | None = None
    line_end: int | None = None


@dataclass(frozen=True)
class AnchorRecord:
    """Persisted evidence anchor record."""

    id: int
    fact_id: int
    rel_path: str
    line_start: int | None
    line_end: int | None
    sha256: str
    newline_mode: str
    byte_size: int
    created_at: str


@dataclass(frozen=True)
class AnchorVerification:
    """Result of verifying a single anchor against local disk."""

    anchor: AnchorRecord
    status: AnchorStatus
    current_sha256: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class FactRecord:
    """Persisted bi-temporal fact row."""

    id: int
    uid: str
    scope: str
    key: str
    value: str
    kind: FactKind
    trust_tier: TrustTier
    status: FactStatus
    valid_from: str
    valid_to: str | None
    recorded_at: str
    superseded_at: str | None
    source: str
    tags: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EdgeRecord:
    """Persisted directed edge in the causal/semantic graph."""

    id: int
    src_id: int
    dst_id: int
    relation: EdgeRelation
    recorded_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VaccineRecord:
    """Persisted procedural failure vaccine."""

    id: int
    uid: str
    symptom: str
    root_cause: str
    verified_fix: str
    triggers: tuple[str, ...]
    tool_filter: str
    scope: str
    trust_tier: TrustTier
    status: VaccineStatus
    hit_count: int
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class RankedFact:
    """Scored fact returned by the hybrid ranker."""

    fact: FactRecord
    score: float
    relevance: float
    recency_score: float
    trust_score: float
    anchor_status: AnchorStatus
    anchors: tuple[AnchorVerification, ...] = ()
    via_relation: str | None = None


@dataclass(frozen=True)
class MatchedVaccine:
    """Scored vaccine returned by the immune engine."""

    vaccine: VaccineRecord
    score: float
    matched_triggers: tuple[str, ...] = ()
    matched_tokens: tuple[str, ...] = ()
    relevance: float = 0.0


@dataclass(frozen=True)
class RecallResult:
    """Compact deterministic recall output with exact token accounting."""

    query: str
    facts: tuple[RankedFact, ...]
    vaccines: tuple[MatchedVaccine, ...]
    context_block: str
    estimated_tokens: int
    budget_tokens: int
    stale_count: int
    elapsed_ms: float
