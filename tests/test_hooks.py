"""Tests for the P7 Claude Code hook adapter."""

from __future__ import annotations

import io
import json
from pathlib import Path

from immune_mem.anchors import compute_anchor
from immune_mem.hooks import run_hook_stdio
from immune_mem.models import AnchorSpec
from immune_mem.store import ImmuneStore
from immune_mem.vaccines import add_vaccine


def test_hook_missing_db_does_not_create_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.db"
    inp = io.BytesIO(
        json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": "hello"}).encode("utf-8")
    )
    out = io.BytesIO()
    code = run_hook_stdio(db_path=missing, stdin=inp, stdout=out)
    assert code == 0
    assert json.loads(out.getvalue().decode("utf-8")) == {}
    assert not missing.exists()


def test_hook_malformed_stdin_returns_empty_object(tmp_path: Path) -> None:
    inp = io.BytesIO(b"{not valid json")
    out = io.BytesIO()
    code = run_hook_stdio(db_path=tmp_path / "x.db", stdin=inp, stdout=out)
    assert code == 0
    assert json.loads(out.getvalue().decode("utf-8")) == {}


def test_hook_user_prompt_and_pre_tool_use_contract(tmp_path: Path) -> None:
    db = tmp_path / "mem.db"
    src = tmp_path / "cfg.py"
    src.write_text("DEBUG = False\n", encoding="utf-8")

    with ImmuneStore(db) as store:
        f = store.add_fact(scope="app", key="debug_mode", value="DEBUG mode is False in prod")
        rel, ls, le, sha, bsize = compute_anchor(AnchorSpec(path="cfg.py"), [tmp_path])
        store.attach_anchor(
            fact_id=f.id, rel_path=rel, line_start=ls, line_end=le, sha256=sha, byte_size=bsize
        )
        add_vaccine(
            store,
            symptom="SQLite locked error in WAL hook",
            root_cause="Bad read-only URI flag",
            verified_fix="Use mode=rw with PRAGMA query_only=ON",
            triggers=("sqlite*locked",),
            tool_filter="Bash",
        )

    # Clean writer shutdown already occurred above; now simulate a live edit -> STALE.
    src.write_text("DEBUG = True \n", encoding="utf-8")

    # 1. UserPromptSubmit should include nonce boundary & [STALE] badge.
    in1 = io.BytesIO(
        json.dumps(
            {"hook_event_name": "UserPromptSubmit", "prompt": "check debug mode"}
        ).encode("utf-8")
    )
    out1 = io.BytesIO()
    assert run_hook_stdio(db_path=db, allowed_roots=[tmp_path], stdin=in1, stdout=out1) == 0
    resp1 = json.loads(out1.getvalue().decode("utf-8"))
    hook_out1 = resp1["hookSpecificOutput"]
    assert hook_out1["hookEventName"] == "UserPromptSubmit"
    assert "[STALE]" in hook_out1["additionalContext"]
    assert "immunemem_ctx_" in hook_out1["additionalContext"]

    # 2. PreToolUse with oversized JSON (>4096 bytes) must STILL parse and match vaccine.
    in2 = io.BytesIO(
        json.dumps(
            {
                "hook_event_name": "PreToolUse",
                "tool_name": "Bash",
                "tool_input": {
                    "command": "echo sqlite locked check",
                    "extra_blob": "z" * 6000,
                },
            }
        ).encode("utf-8")
    )
    out2 = io.BytesIO()
    assert run_hook_stdio(db_path=db, allowed_roots=[tmp_path], stdin=in2, stdout=out2) == 0
    resp2 = json.loads(out2.getvalue().decode("utf-8"))
    hook_out2 = resp2["hookSpecificOutput"]
    assert hook_out2["hookEventName"] == "PreToolUse"
    # A memory must never approve a tool call on the user's behalf.
    assert set(hook_out2) == {"hookEventName", "additionalContext"}
    assert "mode=rw" in hook_out2["additionalContext"]
