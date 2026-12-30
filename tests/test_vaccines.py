"""Tests for the P5 failure-vaccine immune engine."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from immune_mem.models import (
    SecurityPolicyError,
    Transport,
    TrustTier,
    VaccineStatus,
    ValidationError,
)
from immune_mem.store import ImmuneStore
from immune_mem.vaccines import (
    MAX_HOOK_INPUT_CHARS,
    MAX_TRIGGER_LEN,
    add_vaccine,
    match_bounded_wildcard,
    match_vaccines,
    review_vaccine,
    validate_trigger,
)


def test_trigger_validation_limits() -> None:
    assert validate_trigger("  SQLite*locked*  ") == "sqlite*locked*"
    with pytest.raises(ValidationError):
        validate_trigger("")
    with pytest.raises(ValidationError):
        validate_trigger("a" * (MAX_TRIGGER_LEN + 1))
    with pytest.raises(ValidationError):
        validate_trigger("a*b*c*d")  # 3 wildcards rejected
    with pytest.raises(ValidationError):
        validate_trigger("line1\nline2")
    with pytest.raises(ValidationError, match="literal character"):
        validate_trigger("*")
    with pytest.raises(ValidationError, match="literal character"):
        validate_trigger(" ** ")
    with pytest.raises(ValidationError, match="literal character"):
        validate_trigger("\u0301*")


def test_combining_mark_wildcard_trigger_blocked_in_add_vaccine(tmp_path: Path) -> None:
    with (
        ImmuneStore(tmp_path / "mem.db") as store,
        pytest.raises(ValidationError, match="literal character"),
    ):
        add_vaccine(
            store,
            symptom="s",
            root_cause="r",
            verified_fix="f",
            triggers=("\u0301*",),
        )


def test_bounded_wildcard_o_n_no_redos() -> None:
    assert match_bounded_wildcard("sqlite*locked", "error: sqlite3 database is locked")
    assert match_bounded_wildcard("*permission denied*", "fatal: permission denied on /etc")
    assert not match_bounded_wildcard("foo*bar*baz", "foo baz bar")
    # Classic ReDoS-shaped long input completes instantaneously in pure str.find O(n).
    t0 = time.perf_counter()
    assert not match_bounded_wildcard("a*a*b", "a" * 50_000)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0


def test_small_corpus_idf_and_trigger_match(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "mem.db") as store:
        v = add_vaccine(
            store,
            symptom="SQLite database is locked during WAL hook read",
            root_cause="Using mode=ro after clean writer shutdown removed -shm",
            verified_fix="Open with mode=rw and PRAGMA query_only=ON; busy_timeout=1000",
            triggers=("sqlite*locked", "mode=ro"),
            trust_tier=TrustTier.USER_DIRECT,
            transport=Transport.CLI,
        )
        # Single-vaccine DB (N=1) still matches reliably via smoothed IDF + trigger boost.
        hits = match_vaccines(store, "Getting sqlite3 database is locked in hook")
        assert len(hits) == 1
        assert hits[0].vaccine.uid == v.uid
        assert "sqlite*locked" in hits[0].matched_triggers
        assert hits[0].score >= 2.0


def test_untrusted_blocked_and_mcp_pending_review_isolation(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "mem.db") as store:
        with pytest.raises(SecurityPolicyError):
            add_vaccine(
                store,
                symptom="bad symptom",
                root_cause="bad cause",
                verified_fix="bad fix",
                trust_tier=TrustTier.UNTRUSTED_EXTERNAL,
                transport=Transport.CLI,
            )

        pending = add_vaccine(
            store,
            symptom="MCP tool failed with timeout_ms=500",
            root_cause="Default timeout too low for large file",
            verified_fix="Pass timeout_ms=5000",
            triggers=("timeout_ms=500",),
            trust_tier=TrustTier.LOCAL_FILE,
            transport=Transport.MCP,
        )
        assert pending.status is VaccineStatus.PENDING_REVIEW
        # Pending vaccines must NOT fire before owner approval.
        assert match_vaccines(store, "Hit timeout_ms=500 again") == []

        # Non-CLI/non-USER_DIRECT approval is rejected.
        with pytest.raises(SecurityPolicyError):
            review_vaccine(
                store,
                uid=pending.uid,
                decision=VaccineStatus.ACTIVE,
                transport=Transport.MCP,
                trust_tier=TrustTier.LOCAL_FILE,
            )

        approved = review_vaccine(store, uid=pending.uid, decision=VaccineStatus.ACTIVE)
        assert approved.status is VaccineStatus.ACTIVE
        hits = match_vaccines(store, "Hit timeout_ms=500 again")
        assert len(hits) == 1
        assert hits[0].vaccine.uid == pending.uid


def test_tool_filter_and_4096_char_slice(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "mem.db") as store:
        add_vaccine(
            store,
            symptom="CRLF breaks bash script execution",
            root_cause="Windows line endings in generated shell file",
            verified_fix="Write shell scripts with newline='\\n'",
            triggers=("crlf*bash", "bad interpreter"),
            tool_filter="Bash,Shell",
        )
        assert match_vaccines(store, "crlf error in bash", tool_name="Edit") == []
        assert len(match_vaccines(store, "crlf error in bash", tool_name="Bash")) == 1

        # Trigger positioned past the 4096-char hook slice must not be scanned.
        long_payload = ("x " * (MAX_HOOK_INPUT_CHARS // 2 + 50)) + "bad interpreter"
        assert match_vaccines(store, long_payload, tool_name="Bash") == []
