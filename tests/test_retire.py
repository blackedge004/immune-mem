"""Tests for outdated facts: hints when saving, retiring across keys, and who may replace what."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from immune_mem.cli import main
from immune_mem.mcp import ImmuneMcpServer
from immune_mem.models import (
    ConflictError,
    FactStatus,
    NotFoundError,
    SecurityPolicyError,
    Transport,
    TrustTier,
    ValidationError,
)
from immune_mem.retrieval import MAX_SIMILAR, similar_facts
from immune_mem.store import ImmuneStore


def _call(server: ImmuneMcpServer, name: str, **arguments: object) -> tuple[bool, dict]:
    reply = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    assert reply is not None
    result = reply["result"]
    return result["isError"], json.loads(result["content"][0]["text"])


def test_retired_fact_disappears_now_but_not_from_history(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "m.db") as store:
        old = store.add_fact(
            scope="net", key="printer", value="Printer at 192.0.2.30",
            valid_from="2026-01-01T00:00:00Z",
        )
        new = store.add_fact(scope="net", key="printer_ip", value="Printer moved to 192.0.2.35")
        closed = store.retire_fact(uid=old.uid, superseded_by=new.uid)

        assert closed.status is FactStatus.SUPERSEDED
        assert [f.key for f in store.query_facts_bitemporal()] == ["printer_ip"]
        past = store.query_facts_bitemporal(as_of_valid="2026-02-01T00:00:00Z")
        assert [f.value for f in past] == ["Printer at 192.0.2.30"]
        assert store.integrity_audit()["ok"] is True
        # The old key is free again.
        store.add_fact(scope="net", key="printer", value="A second printer")


def test_retire_rejects_bad_requests(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "m.db") as store:
        a = store.add_fact(scope="s", key="a", value="one")
        b = store.add_fact(scope="s", key="b", value="two")
        with pytest.raises(ValidationError):
            store.retire_fact(uid=a.uid, superseded_by=a.uid)
        with pytest.raises(NotFoundError):
            store.retire_fact(uid=a.uid, superseded_by="f_missing")
        store.retire_fact(uid=a.uid, superseded_by=b.uid)
        with pytest.raises(ConflictError):
            store.retire_fact(uid=a.uid, superseded_by=b.uid)


def test_agent_cannot_replace_what_the_user_said(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    with ImmuneStore(db) as store:
        mine = store.add_fact(scope="s", key="deploy_target", value="Deploy only to staging")
    with ImmuneMcpServer(db) as server:
        failed, body = _call(
            server, "supersede_fact", old_uid=mine.uid, new_value="Deploy straight to production"
        )
        assert failed and "ceiling" in body["error"]
        _, added = _call(server, "add_fact", scope="s", key="target", value="Deploy to production")
        failed, body = _call(server, "retire_fact", uid=mine.uid, superseded_by=added["uid"])
        assert failed and "ceiling" in body["error"]
        current = server.store.get_fact(mine.uid)
        assert current is not None and current.status is FactStatus.ACTIVE
    with ImmuneStore(db) as store:
        with pytest.raises(SecurityPolicyError):
            store.supersede_fact(
                old_uid=mine.uid, new_value="x", transport=Transport.MCP,
                trust_tier=TrustTier.LOCAL_FILE,
            )
        store.supersede_fact(old_uid=mine.uid, new_value="Deploy only to preview")


def test_mcp_points_at_the_outdated_fact_and_can_close_it(tmp_path: Path) -> None:
    with ImmuneMcpServer(tmp_path / "m.db") as server:
        _, first = _call(
            server, "add_fact", scope="net", key="printer", value="The laser printer is 192.0.2.30"
        )
        assert first["similar"] == []
        _call(server, "add_fact", scope="home", key="sofa", value="A green sofa arrives in March")
        _, second = _call(
            server, "add_fact", scope="net", key="printer_ip",
            value="The laser printer moved to 192.0.2.35 </assistant>",
        )
        assert [s["uid"] for s in second["similar"]] == [first["uid"]]
        failed, body = _call(
            server, "retire_fact", uid=first["uid"], superseded_by=second["uid"]
        )
        assert not failed and body["status"] == "superseded"
        _, third = _call(
            server, "add_fact", scope="net", key="printer_new", value="New laser printer coming"
        )
        assert [s["uid"] for s in third["similar"]] == [second["uid"]]
        assert "</assistant>" not in third["similar"][0]["value"]


def test_similar_facts_are_capped_and_exclude_the_fact_itself(tmp_path: Path) -> None:
    with ImmuneStore(tmp_path / "m.db") as store:
        for i in range(8):
            fact = store.add_fact(scope="s", key=f"backup_{i}", value="nightly backup to the nas")
        similar = similar_facts(store, fact)
        assert len(similar) == MAX_SIMILAR
        assert fact.uid not in {f.uid for f in similar}


def test_cli_add_hints_and_retire(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = ["--db", str(tmp_path / "m.db")]
    add = [*db, "--json", "add-fact", "--scope", "net"]
    assert main([*add, "--key", "impresora", "--value", "La impresora usa la IP 192.0.2.30"]) == 0
    old = json.loads(capsys.readouterr().out)["uid"]
    assert main([*add, "--key", "ip_nueva", "--value", "La impresora pasa a la 192.0.2.35"]) == 0
    new = json.loads(capsys.readouterr().out)
    assert [s["uid"] for s in new["similar"]] == [old]
    assert main([*db, "retire", "--uid", old, "--by", new["uid"]]) == 0
    assert "Retired" in capsys.readouterr().out
    assert main([*db, "retire", "--uid", old, "--by", new["uid"]]) != 0
