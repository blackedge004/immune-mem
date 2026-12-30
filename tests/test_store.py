"""Tests for bi-temporal causal DAG store, supersede modes, and hash-chained audit."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from immune_mem.models import (
    ConflictError,
    EdgeRelation,
    FactKind,
    FactStatus,
    SupersedeMode,
    Transport,
    TrustTier,
    ValidationError,
)
from immune_mem.store import ImmuneStore


def test_bitemporal_evolution_preserves_history(tmp_path: Path) -> None:
    db_path = tmp_path / "mem.db"
    with ImmuneStore(db_path) as store:
        f1 = store.add_fact(
            scope="infra",
            key="api.timeout_ms",
            value="3000",
            kind=FactKind.DECISION,
            valid_from="2026-01-01T00:00:00Z",
            trust_tier=TrustTier.USER_DIRECT,
            transport=Transport.CLI,
        )
        f2, cont = store.supersede_fact(
            old_uid=f1.uid,
            new_value="5000",
            mode=SupersedeMode.EVOLUTION,
            valid_from="2026-06-01T00:00:00Z",
            trust_tier=TrustTier.USER_DIRECT,
            transport=Transport.CLI,
        )
        assert cont is not None
        assert cont.valid_from == f1.valid_from
        assert cont.valid_to == f2.valid_from
        assert cont.value == "3000"

        # Querying current belief at T_v before June returns continuation '3000'.
        before = store.query_facts_bitemporal(as_of_valid="2026-03-01T00:00:00Z")
        assert [f.value for f in before] == ["3000"]

        # Querying current belief at T_v after June returns '5000'.
        after = store.query_facts_bitemporal(as_of_valid="2026-07-01T00:00:00Z")
        assert [f.value for f in after] == ["5000"]

        edges = store.get_edges(f1.uid)
        rels = {e.relation for e in edges}
        assert EdgeRelation.SUPERSEDES in rels
        assert EdgeRelation.TRUNCATED_FROM in rels

        # Evolution requires strictly newer valid_from.
        with pytest.raises(ValidationError, match="strictly greater"):
            store.supersede_fact(
                old_uid=f2.uid,
                new_value="7000",
                mode=SupersedeMode.EVOLUTION,
                valid_from="2026-06-01T00:00:00Z",
            )


def test_bitemporal_correction_replaces_history(tmp_path: Path) -> None:
    db_path = tmp_path / "mem.db"
    with ImmuneStore(db_path) as store:
        f1 = store.add_fact(
            scope="app",
            key="port",
            value="8008",
            valid_from="2026-01-01T00:00:00Z",
        )
        f2, cont = store.supersede_fact(
            old_uid=f1.uid,
            new_value="8080",
            mode=SupersedeMode.CORRECTION,
        )
        assert cont is None
        old_after = store.get_fact(f1.uid)
        assert old_after is not None
        assert old_after.status is FactStatus.SUPERSEDED
        assert f2.valid_from == f1.valid_from

        now_facts = store.query_facts_bitemporal(as_of_valid="2026-02-01T00:00:00Z")
        assert [f.value for f in now_facts] == ["8080"]


def test_overlap_contradiction_guard(tmp_path: Path) -> None:
    db_path = tmp_path / "mem.db"
    with ImmuneStore(db_path) as store:
        store.add_fact(scope="db", key="engine", value="sqlite")
        with pytest.raises(ConflictError, match="Overlapping"):
            store.add_fact(scope="db", key="engine", value="postgres")


def test_semantic_links_and_neighbors(tmp_path: Path) -> None:
    db_path = tmp_path / "mem.db"
    with ImmuneStore(db_path) as store:
        f1 = store.add_fact(scope="auth", key="jwt_alg", value="EdDSA")
        f2 = store.add_fact(
            scope="auth",
            key="key_rotation",
            value="Rotate keys every 90 days",
            links=((EdgeRelation.DEPENDS_ON, f1.uid),),
        )
        neighbors = store.get_neighbors(f2.id)
        assert len(neighbors) == 1
        assert neighbors[0][0].uid == f1.uid
        assert neighbors[0][1] is EdgeRelation.DEPENDS_ON


def test_audit_chain_detects_tampering(tmp_path: Path) -> None:
    db_path = tmp_path / "mem.db"
    with ImmuneStore(db_path) as store:
        store.add_fact(scope="s", key="k1", value="v1")
        store.add_fact(scope="s", key="k2", value="v2")
        audit = store.integrity_audit()
        assert audit["ok"] is True
        assert audit["chain_ok"] is True

        # Tamper with an audit row directly in SQLite.
        conn = store._require_conn()
        conn.execute("UPDATE audit_log SET action = 'tampered' WHERE id = 1")
        tampered = store.integrity_audit()
        assert tampered["ok"] is False
        assert tampered["chain_ok"] is False
        assert any("entry_hash mismatch" in e for e in tampered["errors"])


def test_naive_timestamp_rejected(tmp_path: Path) -> None:
    db_path = tmp_path / "mem.db"
    with ImmuneStore(db_path) as store, pytest.raises(ValidationError, match="timezone-aware"):
        store.add_fact(scope="s", key="k", value="v", valid_from="2026-01-01T12:00:00")


def test_evolution_preserves_shorter_original_valid_to(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "mem.db") as store:
        f1 = store.add_fact(
            scope="promo",
            key="discount",
            value="10%",
            valid_from="2026-01-01T00:00:00Z",
            valid_to="2026-03-01T00:00:00Z",
        )
        _f2, cont = store.supersede_fact(
            old_uid=f1.uid,
            new_value="15%",
            mode=SupersedeMode.EVOLUTION,
            valid_from="2026-06-01T00:00:00Z",
        )
        assert cont is not None
        assert cont.valid_to == "2026-03-01T00:00:00.000000Z"


def test_time_travel_sees_retracted_and_superseded_neighbors(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "mem.db") as store:
        f1 = store.add_fact(
            scope="auth",
            key="alg",
            value="RS256",
            valid_from="2026-01-01T00:00:00Z",
        )
        t_before_retract = f1.recorded_at
        time.sleep(0.02)
        store.retract_fact(uid=f1.uid, reason="obsolete")

        # Past transaction time still sees the fact; current time does not.
        past = store.query_facts_bitemporal(
            as_of_recorded=t_before_retract,
            as_of_valid="2026-01-02T00:00:00Z",
        )
        assert [f.uid for f in past] == [f1.uid]
        past_fts = store.search_facts_fts(
            "RS256",
            as_of_recorded=t_before_retract,
            as_of_valid="2026-01-02T00:00:00Z",
        )
        assert [f.uid for f, _ in past_fts] == [f1.uid]
        now_rows = store.query_facts_bitemporal(as_of_valid="2026-01-02T00:00:00Z")
        assert now_rows == []

        # Superseded neighbor remains visible at historical as_of_recorded.
        n1 = store.add_fact(scope="svc", key="n1", value="node one")
        n2 = store.add_fact(
            scope="svc",
            key="n2",
            value="node two",
            links=((EdgeRelation.DEPENDS_ON, n1.uid),),
        )
        t_linked = n2.recorded_at
        time.sleep(0.02)
        store.supersede_fact(old_uid=n1.uid, new_value="node one v2")
        hist_nb = store.get_neighbors(n2.id, as_of_recorded=t_linked)
        assert [f.uid for f, _ in hist_nb] == [n1.uid]
        curr_nb = store.get_neighbors(n2.id)
        assert curr_nb == []


def test_correction_preserves_bounded_valid_to(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "mem.db") as store:
        f1 = store.add_fact(
            scope="tax",
            key="rate",
            value="10%",
            valid_from="2026-01-01T00:00:00Z",
            valid_to="2026-06-01T00:00:00Z",
        )
        store.add_fact(
            scope="tax",
            key="rate",
            value="15%",
            valid_from="2026-06-01T00:00:00Z",
        )
        corrected, cont = store.supersede_fact(
            old_uid=f1.uid,
            new_value="12%",
            mode=SupersedeMode.CORRECTION,
        )
        assert cont is None
        assert corrected.valid_from == f1.valid_from
        assert corrected.valid_to == f1.valid_to
        before = store.query_facts_bitemporal(as_of_valid="2026-03-01T00:00:00Z")
        assert [f.value for f in before] == ["12%"]
        after = store.query_facts_bitemporal(as_of_valid="2026-07-01T00:00:00Z")
        assert [f.value for f in after] == ["15%"]


def test_rapid_same_process_evolution_succeeds(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "mem.db") as store:
        for i in range(25):
            f = store.add_fact(scope="rapid", key=f"k{i}", value="v1")
            new_f, cont = store.supersede_fact(
                old_uid=f.uid,
                new_value="v2",
                mode=SupersedeMode.EVOLUTION,
            )
            assert new_f.valid_from > f.valid_from
            assert cont is not None
            assert cont.valid_to == new_f.valid_from
