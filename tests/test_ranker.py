"""Tests for the P6 deterministic token-budgeted hybrid ranker."""

from __future__ import annotations

from pathlib import Path

import pytest

from immune_mem.anchors import compute_anchor
from immune_mem.models import (
    AnchorSpec,
    AnchorStatus,
    EdgeRelation,
    FactKind,
    FactRecord,
    FactStatus,
    MatchedVaccine,
    RankedFact,
    TrustTier,
    VaccineRecord,
    VaccineStatus,
    ValidationError,
)
from immune_mem.ranker import assemble_context_block, estimate_tokens, recall
from immune_mem.store import ImmuneStore
from immune_mem.vaccines import add_vaccine


def test_hybrid_recall_disk_staleness_and_recovery(tmp_path: Path) -> None:
    src = tmp_path / "app.py"
    src.write_text("PORT = 8080\n", encoding="utf-8")

    with ImmuneStore(tmp_path / "mem.db") as store:
        fact = store.add_fact(
            scope="server",
            key="listen_port",
            value="Server listens on port 8080 by default",
            kind=FactKind.FACT,
            trust_tier=TrustTier.VERIFIED_EXECUTION,
        )
        rel, ls, le, sha, size = compute_anchor(AnchorSpec(path="app.py"), [tmp_path])
        store.attach_anchor(
            fact_id=fact.id, rel_path=rel, line_start=ls, line_end=le, sha256=sha, byte_size=size
        )

        r1 = recall(store, "listen port 8080", allowed_roots=[tmp_path], budget_tokens=300)
        assert r1.stale_count == 0
        assert r1.facts[0].anchor_status is AnchorStatus.VALID
        assert "[VERIFIED]" in r1.context_block

        # Equal-length in-place edit -> must immediately flag STALE.
        src.write_text("PORT = 9090\n", encoding="utf-8")
        r2 = recall(store, "listen port 8080", allowed_roots=[tmp_path], budget_tokens=300)
        assert r2.stale_count == 1
        assert r2.facts[0].anchor_status is AnchorStatus.STALE
        assert "[STALE]" in r2.context_block
        assert r2.facts[0].score < r1.facts[0].score

        # Reverting file recovers VALID automatically.
        src.write_text("PORT = 8080\n", encoding="utf-8")
        r3 = recall(store, "listen port 8080", allowed_roots=[tmp_path], budget_tokens=300)
        assert r3.stale_count == 0
        assert r3.facts[0].anchor_status is AnchorStatus.VALID


def test_one_hop_graph_expansion_and_budget_enforcement(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "mem.db") as store:
        root_fact = store.add_fact(
            scope="db",
            key="wal_mode",
            value="Database uses WAL journal mode for concurrent readers",
            trust_tier=TrustTier.USER_DIRECT,
        )
        neighbor = store.add_fact(
            scope="db",
            key="busy_timeout",
            value="Always configure busy_timeout 5000ms for writers",
            trust_tier=TrustTier.USER_DIRECT,
            links=((EdgeRelation.DEPENDS_ON, root_fact.uid),),
        )
        add_vaccine(
            store,
            symptom="WAL hook returns SQLITE_CANTOPEN",
            root_cause="Opened with immutable mode=ro after writer exited",
            verified_fix="Use mode=rw with PRAGMA query_only=ON",
            triggers=("wal*cantopen", "wal"),
        )

        res = recall(store, "WAL journal", budget_tokens=220)
        assert res.estimated_tokens <= 220
        assert estimate_tokens(res.context_block) <= 220
        uids = {rf.fact.uid for rf in res.facts}
        assert root_fact.uid in uids
        assert neighbor.uid in uids
        nb_entry = next(rf for rf in res.facts if rf.fact.uid == neighbor.uid)
        assert nb_entry.via_relation == "depends_on"
        assert "Vaccines:" in res.context_block
        assert "Facts:" in res.context_block


def test_tiny_budget_no_orphan_headers_and_determinism(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "mem.db") as store:
        store.add_fact(
            scope="cfg",
            key="timeout",
            value="Default request timeout is thirty seconds",
        )
        tiny = recall(store, "timeout", budget_tokens=10)
        assert tiny.context_block == ""
        assert tiny.estimated_tokens == 0

        r_a = recall(store, "timeout", budget_tokens=200)
        r_b = recall(store, "timeout", budget_tokens=200)
        assert r_a.context_block == r_b.context_block
        assert r_a.estimated_tokens == r_b.estimated_tokens


def test_stale_count_matches_returned_facts_only(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "mem.db") as store:
        files: list[Path] = []
        for idx in range(6):
            p = tmp_path / f"f{idx}.txt"
            p.write_text(f"payload {idx}\n", encoding="utf-8")
            files.append(p)
            fact = store.add_fact(
                scope="s",
                key=f"k{idx}",
                value=f"commonword item {idx} " + ("x" * 100),
                trust_tier=TrustTier.USER_DIRECT,
            )
            rel, ls, le, sha, size = compute_anchor(AnchorSpec(p.name), [tmp_path])
            store.attach_anchor(
                fact_id=fact.id, rel_path=rel, line_start=ls, line_end=le,
                sha256=sha, byte_size=size,
            )

        # Make 3 files stale (penalized so valid facts rank ahead).
        for p in files[:3]:
            p.write_text("changed content!\n", encoding="utf-8")

        res = recall(store, "commonword", allowed_roots=[tmp_path], budget_tokens=70)
        expected_stale = sum(
            1
            for rf in res.facts
            if rf.anchor_status in (AnchorStatus.STALE, AnchorStatus.MISSING, AnchorStatus.BLOCKED)
        )
        assert res.stale_count == expected_stale
        assert res.stale_count == 0


def test_assemble_context_block_no_duplicate_vaccines_on_skip() -> None:
    rf = RankedFact(
        fact=FactRecord(
            id=1,
            uid="f_1",
            scope="s",
            key="k",
            value="fact value",
            kind=FactKind.FACT,
            trust_tier=TrustTier.USER_DIRECT,
            status=FactStatus.ACTIVE,
            valid_from="2026-01-01T00:00:00.000000Z",
            valid_to=None,
            recorded_at="2026-01-01T00:00:00.000000Z",
            superseded_at=None,
            source="",
            tags="",
        ),
        score=0.9,
        relevance=0.9,
        recency_score=1.0,
        trust_score=1.0,
        anchor_status=AnchorStatus.UNVERIFIED,
    )

    def _mk_vac(uid: str, symptom: str, fix: str) -> MatchedVaccine:
        return MatchedVaccine(
            vaccine=VaccineRecord(
                id=1,
                uid=uid,
                symptom=symptom,
                root_cause="rc",
                verified_fix=fix,
                triggers=("trig",),
                tool_filter="",
                scope="global",
                trust_tier=TrustTier.USER_DIRECT,
                status=VaccineStatus.ACTIVE,
                hit_count=0,
                created_at="2026-01-01T00:00:00.000000Z",
                updated_at="2026-01-01T00:00:00.000000Z",
            ),
            score=4.0,
        )

    v0 = _mk_vac("v_0", "short", "fix0")
    v1 = _mk_vac("v_1", "long " * 40, "fix1 " * 40)
    v2 = _mk_vac("v_2", "short2", "fix2")
    block, _chosen_f, chosen_v, tokens = assemble_context_block(
        [rf], [v0, v1, v2], budget_tokens=200, vaccine_share=0.35
    )
    uids = [mv.vaccine.uid for mv in chosen_v]
    assert len(uids) == len(set(uids))
    assert uids == ["v_0", "v_2", "v_1"]
    assert block.count("[v_2]") == 1
    assert block.count("[v_1]") == 1
    assert tokens <= 200


def test_recall_rejects_negative_limits(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "mem.db") as store:
        for idx in range(3):
            store.add_fact(scope="s", key=f"k{idx}", value=f"beta item {idx}")
        with pytest.raises(ValidationError, match="max_facts"):
            recall(store, "beta", max_facts=-1)
        with pytest.raises(ValidationError, match="max_vaccines"):
            recall(store, "beta", max_vaccines=-1)
        zero = recall(store, "beta", max_facts=0)
        assert zero.facts == ()
