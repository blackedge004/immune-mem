"""End-to-end CLI and real subprocess tests for ImmuneMem."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


def _run_cli(args: list[str], *, stdin_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-m", "immune_mem", *args],
        input=stdin_bytes,
        capture_output=True,
        check=False,
        env=env,
    )


def test_cli_full_lifecycle_and_staleness(tmp_path: Path) -> None:
    db = tmp_path / "mem.db"
    src = tmp_path / "service.py"
    src.write_text("PORT = 5000\n", encoding="utf-8")

    # add-fact with anchor
    p1 = _run_cli(
        [
            "--db", str(db), "--root", str(tmp_path), "--json",
            "add-fact", "--scope", "api", "--key", "port",
            "--value", "API listens on port 5000", "--anchor", "service.py:1-1",
        ]
    )
    assert p1.returncode == 0, p1.stderr.decode()
    fact_uid = json.loads(p1.stdout.decode())["uid"]

    # verify passes initially
    pv1 = _run_cli(["--db", str(db), "--root", str(tmp_path), "--json", "verify"])
    assert pv1.returncode == 0

    # supersede in evolution mode
    p_sup = _run_cli(
        [
            "--db", str(db), "--json",
            "supersede", "--old", fact_uid, "--value", "API listens on port 6000",
            "--mode", "evolution",
        ]
    )
    assert p_sup.returncode == 0
    assert json.loads(p_sup.stdout.decode())["continuation_uid"] is not None

    # add-vaccine
    pv = _run_cli(
        [
            "--db", str(db), "--json",
            "add-vaccine", "--symptom", "Port bind error EADDRINUSE",
            "--root-cause", "Stale background worker holds socket",
            "--fix", "Terminate previous worker PID before restart",
            "--trigger", "eaddrinuse*",
        ]
    )
    assert pv.returncode == 0

    # Edit file -> verify detects STALE and exits 1
    src.write_text("PORT = 6000\n", encoding="utf-8")
    pv2 = _run_cli(["--db", str(db), "--root", str(tmp_path), "--json", "verify"])
    assert pv2.returncode == 1
    assert json.loads(pv2.stdout.decode())["results"][0]["status"] == "stale"

    # audit passes
    pa = _run_cli(["--db", str(db), "--json", "audit"])
    assert pa.returncode == 0
    assert json.loads(pa.stdout.decode())["ok"] is True


def test_cli_hook_and_mcp_subprocess_roundtrip(tmp_path: Path) -> None:
    db = tmp_path / "mem.db"
    init = _run_cli(
        [
            "--db", str(db), "--json",
            "add-vaccine", "--symptom", "Windows CRLF corrupts MCP frame",
            "--root-cause", "Text mode stdout translates LF to CRLF",
            "--fix", "Use sys.stdout.buffer with b'\\n'",
            "--trigger", "crlf*mcp",
        ]
    )
    assert init.returncode == 0

    # Real subprocess hook check
    hook_in = json.dumps(
        {"hook_event_name": "UserPromptSubmit", "prompt": "debug crlf error in mcp"}
    ).encode("utf-8")
    hp = _run_cli(["--db", str(db), "hook"], stdin_bytes=hook_in)
    assert hp.returncode == 0
    hook_out = json.loads(hp.stdout.decode("utf-8"))
    assert "sys.stdout.buffer" in hook_out["hookSpecificOutput"]["additionalContext"]

    # Real subprocess MCP stdio JSON-RPC 2.0 roundtrip (verify zero \r\n)
    mcp_msgs = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        + "\n"
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "audit_status", "arguments": {}},
            }
        )
        + "\n"
    ).encode("utf-8")
    mp = _run_cli(["--db", str(db), "--root", str(tmp_path), "mcp-serve"], stdin_bytes=mcp_msgs)
    assert mp.returncode == 0
    assert b"\r\n" not in mp.stdout
    lines = [json.loads(line.decode("utf-8")) for line in mp.stdout.splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["id"] == 1
    assert json.loads(lines[1]["result"]["content"][0]["text"])["ok"] is True


def test_cli_missing_anchor_is_atomic_and_clean_exit(tmp_path: Path) -> None:
    db = tmp_path / "mem.db"
    proc = _run_cli(
        [
            "--db", str(db), "--root", str(tmp_path),
            "add-fact", "--scope", "s", "--key", "k1",
            "--value", "should not persist", "--anchor", "missing.py",
        ]
    )
    assert proc.returncode == 2
    assert b"Traceback" not in proc.stderr
    assert b"error:" in proc.stderr
    # Database must not contain any orphaned fact.
    if db.exists():
        audit = _run_cli(["--db", str(db), "--json", "audit"])
        assert audit.returncode == 0
        assert json.loads(audit.stdout.decode())["counts"]["facts_total"] == 0


def test_cli_recall_rejects_negative_max_facts(tmp_path: Path) -> None:
    db = tmp_path / "mem.db"
    for idx in range(3):
        p = _run_cli(
            [
                "--db", str(db), "add-fact",
                "--scope", "s", "--key", f"k{idx}", "--value", f"beta item {idx}",
            ]
        )
        assert p.returncode == 0
    bad = _run_cli(["--db", str(db), "--json", "recall", "beta", "--max-facts", "-1"])
    assert bad.returncode == 2
    assert b"max_facts" in bad.stderr
