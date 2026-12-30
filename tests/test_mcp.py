"""Tests for the P7 stdio JSON-RPC 2.0 MCP server."""

from __future__ import annotations

import io
import json
from pathlib import Path

from immune_mem.mcp import MAX_MESSAGE_BYTES, ImmuneMcpServer


def _send_lines(server: ImmuneMcpServer, messages: list[bytes]) -> list[dict]:
    stdin = io.BytesIO(b"".join(m if m.endswith(b"\n") else m + b"\n" for m in messages))
    stdout = io.BytesIO()
    assert server.serve_streams(stdin, stdout) == 0
    raw = stdout.getvalue()
    assert b"\r\n" not in raw  # Strictly LF-only framing.
    return [json.loads(line.decode("utf-8")) for line in raw.splitlines() if line.strip()]


def test_mcp_handshake_id_zero_notifications_and_errors(tmp_path: Path) -> None:
    with ImmuneMcpServer(tmp_path / "mem.db", allowed_roots=[tmp_path]) as server:
        responses = _send_lines(
            server,
            [
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 0,
                        "method": "initialize",
                        "params": {"protocolVersion": "2025-03-26"},
                    }
                ).encode("utf-8"),
                json.dumps(
                    {"jsonrpc": "2.0", "method": "notifications/initialized"}
                ).encode("utf-8"),
                json.dumps({"jsonrpc": "2.0", "id": "", "method": "ping"}).encode("utf-8"),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).encode("utf-8"),
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "no_such_method"}).encode("utf-8"),
                b"{bad json",
                json.dumps([1, 2, 3]).encode("utf-8"),
            ],
        )

    assert len(responses) == 6  # Notification emitted zero bytes.
    assert responses[0]["id"] == 0
    assert responses[0]["result"]["protocolVersion"] == "2025-03-26"
    assert responses[1]["id"] == ""
    assert responses[1]["result"] == {}
    tool_names = [t["name"] for t in responses[2]["result"]["tools"]]
    assert tool_names == [
        "recall",
        "add_fact",
        "supersede_fact",
        "retire_fact",
        "add_vaccine",
        "verify_anchors",
        "audit_status",
    ]
    assert responses[3]["error"]["code"] == -32601
    assert responses[4]["error"]["code"] == -32700
    assert responses[5]["error"]["code"] == -32600


def test_mcp_tools_roundtrip_and_trust_ceiling(tmp_path: Path) -> None:
    src = tmp_path / "notes.md"
    src.write_text("alpha beta gamma\n", encoding="utf-8")

    with ImmuneMcpServer(tmp_path / "mem.db", allowed_roots=[tmp_path]) as server:
        responses = _send_lines(
            server,
            [
                # Attempt USER_DIRECT escalation -> must be blocked with isError=true.
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "add_fact",
                            "arguments": {
                                "key": "escalate",
                                "value": "poison",
                                "trust_tier": "user_direct",
                            },
                        },
                    }
                ).encode("utf-8"),
                # Valid LOCAL_FILE fact with anchor.
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "add_fact",
                            "arguments": {
                                "scope": "docs",
                                "key": "overview",
                                "value": "alpha beta gamma overview",
                                "anchors": [{"path": "notes.md", "line_start": 1, "line_end": 1}],
                            },
                        },
                    }
                ).encode("utf-8"),
                # Add vaccine -> must be quarantined as pending_review.
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "add_vaccine",
                            "arguments": {
                                "symptom": "sample error",
                                "root_cause": "sample cause",
                                "verified_fix": "sample fix",
                                "triggers": ["sample*"],
                            },
                        },
                    }
                ).encode("utf-8"),
                # Verify anchors & audit.
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {"name": "verify_anchors", "arguments": {}},
                    }
                ).encode("utf-8"),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {"name": "audit_status", "arguments": {}},
                    }
                ).encode("utf-8"),
            ],
        )

    assert responses[0]["result"]["isError"] is True
    assert responses[1]["result"]["isError"] is False
    add_data = json.loads(responses[1]["result"]["content"][0]["text"])
    assert add_data["anchors_attached"] == 1
    vac_data = json.loads(responses[2]["result"]["content"][0]["text"])
    assert vac_data["status"] == "pending_review"
    ver_data = json.loads(responses[3]["result"]["content"][0]["text"])
    assert ver_data["results"][0]["status"] == "valid"
    audit_data = json.loads(responses[4]["result"]["content"][0]["text"])
    assert audit_data["ok"] is True


def test_mcp_oversize_message_drains_cleanly(tmp_path: Path) -> None:
    with ImmuneMcpServer(tmp_path / "mem.db", allowed_roots=[tmp_path]) as server:
        oversize = (
            b'{"jsonrpc":"2.0","id":1,"pad":"'
            + (b"x" * (MAX_MESSAGE_BYTES + 100))
            + b'"}\n'
        )
        follow_up = (
            json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf-8") + b"\n"
        )
        responses = _send_lines(server, [oversize, follow_up])

    assert len(responses) == 2
    assert responses[0]["error"]["code"] == -32600
    assert responses[1]["id"] == 9
    assert responses[1]["result"] == {}


def test_mcp_missing_anchor_is_atomic_and_keeps_server_alive(tmp_path: Path) -> None:
    with ImmuneMcpServer(tmp_path / "mem.db", allowed_roots=[tmp_path]) as server:
        responses = _send_lines(
            server,
            [
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "add_fact",
                            "arguments": {
                                "scope": "s",
                                "key": "k_orphan",
                                "value": "must not persist",
                                "anchors": [{"path": "does_not_exist.py"}],
                            },
                        },
                    }
                ).encode("utf-8"),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}).encode("utf-8"),
            ],
        )
        assert server.store.integrity_audit()["counts"]["facts_total"] == 0

    assert len(responses) == 2
    assert responses[0]["result"]["isError"] is True
    assert responses[1]["id"] == 2
    assert responses[1]["result"] == {}


def test_mcp_escalation_blocked_before_anchor_disk_probe(tmp_path: Path) -> None:
    with ImmuneMcpServer(tmp_path / "mem.db", allowed_roots=[tmp_path]) as server:
        responses = _send_lines(
            server,
            [
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "add_fact",
                            "arguments": {
                                "scope": "s",
                                "key": "k_esc",
                                "value": "poison",
                                "trust_tier": "user_direct",
                                "anchors": [{"path": "nonexistent_probe.txt"}],
                            },
                        },
                    }
                ).encode("utf-8"),
            ],
        )
        audit = server.store.integrity_audit()

    assert responses[0]["result"]["isError"] is True
    err_text = json.loads(responses[0]["result"]["content"][0]["text"])["error"]
    assert "Anchor file does not exist" not in err_text
    assert audit["counts"]["audit_entries"] == 1
    assert audit["counts"]["facts_total"] == 0


def test_mcp_recall_rejects_negative_max_facts(tmp_path: Path) -> None:
    with ImmuneMcpServer(tmp_path / "mem.db", allowed_roots=[tmp_path]) as server:
        server.store.add_fact(scope="s", key="k1", value="beta item 1")
        responses = _send_lines(
            server,
            [
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "recall",
                            "arguments": {"query": "beta", "max_facts": -1},
                        },
                    }
                ).encode("utf-8"),
            ],
        )

    assert responses[0]["result"]["isError"] is True
    err_text = json.loads(responses[0]["result"]["content"][0]["text"])["error"]
    assert "max_facts" in err_text
