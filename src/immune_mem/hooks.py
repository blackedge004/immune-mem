"""Claude Code PreInvocation hook adapter (read-only WAL hot path)."""

from __future__ import annotations

import json
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO

from .lang import DEFAULT_LANG
from .ranker import recall
from .security import wrap_untrusted_context
from .semantic import OnnxEmbedder, load_embedder
from .store import ImmuneStore
from .vaccines import MAX_HOOK_INPUT_CHARS

MAX_HOOK_STDIN_BYTES = 2 * 1024 * 1024  # 2 MiB defensive cap


def _extract_tool_text(tool_input: Any, max_chars: int = MAX_HOOK_INPUT_CHARS) -> str:
    """Extract a bounded text summary from arbitrary PreToolUse tool_input payloads."""
    if isinstance(tool_input, str):
        return tool_input[:max_chars]
    if not isinstance(tool_input, dict):
        return ""
    parts: list[str] = []
    # Prioritize high-signal keys before scanning remaining string fields.
    for key in ("command", "file_path", "path", "pattern", "query", "content", "new_string"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val)
    for key, val in tool_input.items():
        if key in ("command", "file_path", "path", "pattern", "query", "content", "new_string"):
            continue
        if isinstance(val, str) and val.strip():
            parts.append(val)
    return "\n".join(parts)[:max_chars]


def _load_model_or_none(model_dir: str | Path | None) -> OnnxEmbedder | None:
    """A broken model must never break the user's prompt: fall back to word search."""
    try:
        return load_embedder(model_dir)
    except Exception as exc:
        sys.stderr.write(f"immune-mem: semantic recall disabled: {exc}\n")
        return None


def handle_hook_payload(
    payload: dict[str, Any],
    *,
    db_path: str | Path,
    allowed_roots: Sequence[str | Path] | None = None,
    budget_tokens: int = 350,
    scope: str | None = None,
    trust_hook_cwd: bool = False,
    lang: str = DEFAULT_LANG,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Process a parsed Claude Code hook JSON payload and return the stdout dict.

    Returns ``{}`` when no relevant memory matches, the database does not exist,
    or the database is temporarily inaccessible. Never creates an empty DB file.
    """
    path = Path(db_path)
    if not path.is_file():
        return {}

    event_name = str(payload.get("hook_event_name") or "").strip()
    tool_name: str | None = None
    query_text = ""

    if event_name == "PreToolUse" or ("tool_name" in payload and not event_name):
        event_name = "PreToolUse"
        raw_tool = payload.get("tool_name")
        tool_name = str(raw_tool).strip() if raw_tool is not None else None
        tool_text = _extract_tool_text(payload.get("tool_input"))
        query_text = f"{tool_name or ''} {tool_text}".strip()
    else:
        if not event_name:
            event_name = "UserPromptSubmit"
        raw_prompt = payload.get("prompt")
        query_text = raw_prompt[:MAX_HOOK_INPUT_CHARS] if isinstance(raw_prompt, str) else ""

    if not query_text.strip():
        return {}

    roots: Sequence[str | Path] | None = allowed_roots
    if not roots and trust_hook_cwd:
        cwd = payload.get("cwd")
        if isinstance(cwd, str) and cwd.strip():
            roots = [cwd.strip()]

    # Each hook is a fresh process that must load the model, so it is only worth it for prompts;
    # tool calls stay on the millisecond path.
    embedder = _load_model_or_none(model_dir) if event_name == "UserPromptSubmit" else None

    try:
        with ImmuneStore(path, read_only=True) as store:
            if not store.is_available:
                return {}
            res = recall(
                store,
                query_text,
                allowed_roots=roots,
                budget_tokens=budget_tokens,
                tool_name=tool_name,
                scope=scope,
                lang=lang,
                embedder=embedder,
            )
    except (sqlite3.Error, OSError, ValueError):
        return {}

    if not res.context_block:
        return {}

    wrapped = wrap_untrusted_context(res.context_block)
    # Context only. A "permissionDecision" of "allow" would skip the user's permission prompt, so a
    # matching memory would be enough to approve a command.
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse" if event_name == "PreToolUse" else "UserPromptSubmit",
            "additionalContext": wrapped,
        }
    }


def run_hook_stdio(
    *,
    db_path: str | Path,
    allowed_roots: Sequence[str | Path] | None = None,
    budget_tokens: int = 350,
    scope: str | None = None,
    trust_hook_cwd: bool = False,
    lang: str = DEFAULT_LANG,
    model_dir: str | Path | None = None,
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
) -> int:
    """Read Claude Code hook JSON from stdin and emit valid JSON to stdout.

    Always returns exit code 0 and emits ``{}`` on malformed input or missing DB.
    """
    in_stream = stdin if stdin is not None else sys.stdin.buffer
    out_stream = stdout if stdout is not None else sys.stdout.buffer

    raw = in_stream.read(MAX_HOOK_STDIN_BYTES + 1)
    if not raw or len(raw) > MAX_HOOK_STDIN_BYTES:
        out_stream.write(b"{}\n")
        out_stream.flush()
        return 0

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        out_stream.write(b"{}\n")
        out_stream.flush()
        return 0

    if not isinstance(payload, dict):
        out_stream.write(b"{}\n")
        out_stream.flush()
        return 0

    response = handle_hook_payload(
        payload,
        db_path=db_path,
        allowed_roots=allowed_roots,
        budget_tokens=budget_tokens,
        scope=scope,
        trust_hook_cwd=trust_hook_cwd,
        lang=lang,
        model_dir=model_dir,
    )
    encoded = json.dumps(response, ensure_ascii=True).encode("utf-8") + b"\n"
    out_stream.write(encoded)
    out_stream.flush()
    return 0
