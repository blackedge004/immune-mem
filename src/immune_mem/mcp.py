"""Pure stdio JSON-RPC 2.0 MCP server (binary LF-only framing, zero runtime deps)."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO

from . import __version__
from .anchors import compute_anchor, verify_anchors_batch
from .lang import DEFAULT_LANG
from .models import (
    AnchorSpec,
    EdgeRelation,
    FactKind,
    ImmuneMemError,
    SecurityPolicyError,
    SupersedeMode,
    Transport,
    TrustTier,
    ValidationError,
)
from .ranker import recall
from .retrieval import similar_facts
from .security import enforce_write_policy, neutralize_boundaries, wrap_untrusted_context
from .semantic import load_embedder
from .store import ImmuneStore
from .vaccines import add_vaccine

SIMILAR_VALUE_CHARS = 240
MAX_MESSAGE_BYTES = 2 * 1024 * 1024  # 2 MiB hard frame cap
SUPPORTED_PROTOCOLS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL = "2024-11-05"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "recall",
        "description": (
            "Search facts and failure vaccines in English or Spanish under a token budget, "
            "with live SHA-256 disk anchor verification. An empty result means nothing "
            "relevant is stored."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search prompt or error text."},
                "budget_tokens": {"type": "integer", "default": 400},
                "max_facts": {"type": "integer", "default": 10},
                "scope": {"type": "string"},
                "tool_name": {"type": "string"},
                "as_of_valid": {"type": "string"},
                "as_of_recorded": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "add_fact",
        "description": (
            "Store a bi-temporal fact. MCP transport enforces a hard LOCAL_FILE trust "
            "ceiling and blocks prompt-injection payloads. The answer lists similar facts already "
            "stored: if the new one makes any of them outdated, call retire_fact."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope": {"type": "string", "default": "global"},
                "key": {"type": "string"},
                "value": {"type": "string"},
                "kind": {
                    "type": "string",
                    "enum": ["fact", "preference", "decision", "constraint"],
                    "default": "fact",
                },
                "trust_tier": {
                    "type": "string",
                    "enum": ["local_file", "untrusted_external", "verified_execution",
                             "user_direct"],
                    "default": "local_file",
                },
                "source": {"type": "string", "default": ""},
                "tags": {"type": "string", "default": ""},
                "valid_from": {"type": "string"},
                "valid_to": {"type": "string"},
                "links": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "relation": {"type": "string", "enum": ["depends_on", "relates_to"]},
                            "target_uid": {"type": "string"},
                        },
                        "required": ["relation", "target_uid"],
                    },
                },
                "anchors": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "line_start": {"type": "integer"},
                            "line_end": {"type": "integer"},
                        },
                        "required": ["path"],
                    },
                },
            },
            "required": ["key", "value"],
        },
    },
    {
        "name": "supersede_fact",
        "description": "Supersede an active fact using explicit 'evolution' or 'correction' mode.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "old_uid": {"type": "string"},
                "new_value": {"type": "string"},
                "mode": {"type": "string", "enum": ["evolution", "correction"],
                         "default": "evolution"},
                "trust_tier": {"type": "string", "default": "local_file"},
                "valid_from": {"type": "string"},
                "valid_to": {"type": "string"},
                "source": {"type": "string", "default": ""},
            },
            "required": ["old_uid", "new_value"],
        },
    },
    {
        "name": "retire_fact",
        "description": (
            "Close a fact that another one, stored under a different key, has made outdated. "
            "History is kept. Facts stated by the user can only be replaced by the user."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "uid": {"type": "string", "description": "The outdated fact."},
                "superseded_by": {"type": "string", "description": "The fact that replaces it."},
            },
            "required": ["uid", "superseded_by"],
        },
    },
    {
        "name": "add_vaccine",
        "description": (
            "Propose a failure vaccine (symptom -> root_cause -> verified_fix). "
            "MCP-submitted vaccines enter pending_review until approved via CLI."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "symptom": {"type": "string"},
                "root_cause": {"type": "string"},
                "verified_fix": {"type": "string"},
                "triggers": {"type": "array", "items": {"type": "string"}},
                "tool_filter": {"type": "string", "default": ""},
                "scope": {"type": "string", "default": "global"},
                "trust_tier": {"type": "string", "default": "local_file"},
            },
            "required": ["symptom", "root_cause", "verified_fix"],
        },
    },
    {
        "name": "verify_anchors",
        "description": "Run live SHA-256 disk verification over all persisted evidence anchors.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "audit_status",
        "description": "Run SQLite quick_check, FTS5 integrity-check, and audit hash-chain check.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


def _jsonrpc_error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": code, "message": message},
    }


def _jsonrpc_result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _tool_ok(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=True)}],
        "isError": False,
    }


def _tool_err(message: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps({"error": message}, ensure_ascii=True)}],
        "isError": True,
    }


def _parse_trust(raw: Any, default: TrustTier = TrustTier.LOCAL_FILE) -> TrustTier:
    if raw is None:
        return default
    try:
        return TrustTier(str(raw).strip().lower())
    except ValueError as exc:
        raise ValidationError(f"Invalid trust_tier: {raw!r}") from exc


class ImmuneMcpServer:
    """Transport-hardened stdio JSON-RPC 2.0 MCP server for ImmuneMem."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        allowed_roots: Sequence[str | Path] | None = None,
        lang: str = DEFAULT_LANG,
        model_dir: str | Path | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.allowed_roots = tuple(Path(r) for r in allowed_roots) if allowed_roots else None
        self.lang = lang
        self.embedder = load_embedder(model_dir)
        self.store = ImmuneStore(self.db_path, read_only=False)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> ImmuneMcpServer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "recall":
                query = args.get("query")
                if not isinstance(query, str) or not query.strip():
                    return _tool_err("'query' must be a non-empty string.")
                res = recall(
                    self.store,
                    query,
                    allowed_roots=self.allowed_roots,
                    budget_tokens=int(args.get("budget_tokens", 400)),
                    max_facts=int(args.get("max_facts", 10)),
                    scope=args.get("scope"),
                    tool_name=args.get("tool_name"),
                    as_of_valid=args.get("as_of_valid"),
                    as_of_recorded=args.get("as_of_recorded"),
                    lang=self.lang,
                    embedder=self.embedder,
                )
                return _tool_ok(
                    {
                        "context_block": (
                            wrap_untrusted_context(res.context_block)
                            if res.context_block
                            else ""
                        ),
                        "estimated_tokens": res.estimated_tokens,
                        "budget_tokens": res.budget_tokens,
                        "stale_count": res.stale_count,
                        "fact_uids": [rf.fact.uid for rf in res.facts],
                        "vaccine_uids": [mv.vaccine.uid for mv in res.vaccines],
                        "elapsed_ms": res.elapsed_ms,
                    }
                )

            if name == "add_fact":
                trust = _parse_trust(args.get("trust_tier"), TrustTier.LOCAL_FILE)
                kind = FactKind(str(args.get("kind", "fact")).strip().lower())
                scope_arg = str(args.get("scope", "global"))
                key_arg = str(args.get("key", ""))
                value_arg = str(args.get("value", ""))
                source_arg = str(args.get("source", ""))
                tags_arg = str(args.get("tags", ""))
                # Enforce trust-tier cap and injection policy BEFORE probing disk anchors.
                enforce_write_policy(
                    trust,
                    Transport.MCP,
                    (scope_arg, key_arg, value_arg, source_arg, tags_arg),
                )
                raw_links = args.get("links") or []
                links: list[tuple[EdgeRelation, str]] = []
                for item in raw_links:
                    if not isinstance(item, dict):
                        return _tool_err("Each link must be an object with relation & target_uid.")
                    rel = EdgeRelation(str(item["relation"]).strip().lower())
                    if rel not in (EdgeRelation.DEPENDS_ON, EdgeRelation.RELATES_TO):
                        return _tool_err(f"Unsupported MCP link relation: {rel.value}")
                    links.append((rel, str(item["target_uid"])))

                raw_anchors = args.get("anchors") or []
                if not isinstance(raw_anchors, list):
                    return _tool_err("'anchors' must be an array of objects.")
                computed_anchors: list[tuple[str, int | None, int | None, str, int]] = []
                if raw_anchors:
                    if not self.allowed_roots:
                        return _tool_err("Cannot attach anchors: no --root configured on server.")
                    for anc in raw_anchors:
                        if not isinstance(anc, dict) or "path" not in anc:
                            return _tool_err("Each anchor must be an object with a 'path'.")
                        spec = AnchorSpec(
                            path=str(anc["path"]),
                            line_start=anc.get("line_start"),
                            line_end=anc.get("line_end"),
                        )
                        computed_anchors.append(compute_anchor(spec, self.allowed_roots))

                fact = self.store.add_fact(
                    scope=scope_arg,
                    key=key_arg,
                    value=value_arg,
                    kind=kind,
                    trust_tier=trust,
                    transport=Transport.MCP,
                    valid_from=args.get("valid_from"),
                    valid_to=args.get("valid_to"),
                    source=source_arg,
                    tags=tags_arg,
                    links=tuple(links),
                )
                attached = 0
                for rel_p, ls, le, sha, bsize in computed_anchors:
                    self.store.attach_anchor(
                        fact_id=fact.id,
                        rel_path=rel_p,
                        line_start=ls,
                        line_end=le,
                        sha256=sha,
                        byte_size=bsize,
                        transport=Transport.MCP,
                    )
                    attached += 1
                return _tool_ok(
                    {
                        "uid": fact.uid,
                        "scope": fact.scope,
                        "key": fact.key,
                        "trust_tier": fact.trust_tier.value,
                        "anchors_attached": attached,
                        "similar": [
                            {
                                "uid": f.uid,
                                "scope": f.scope,
                                "key": f.key,
                                "value": neutralize_boundaries(f.value)[:SIMILAR_VALUE_CHARS],
                            }
                            for f in similar_facts(
                                self.store, fact, lang=self.lang, embedder=self.embedder
                            )
                        ],
                    }
                )

            if name == "retire_fact":
                old = self.store.retire_fact(
                    uid=str(args.get("uid", "")),
                    superseded_by=str(args.get("superseded_by", "")),
                    transport=Transport.MCP,
                )
                return _tool_ok({"uid": old.uid, "status": old.status.value})

            if name == "supersede_fact":
                trust = _parse_trust(args.get("trust_tier"), TrustTier.LOCAL_FILE)
                mode = SupersedeMode(str(args.get("mode", "evolution")).strip().lower())
                new_fact, cont = self.store.supersede_fact(
                    old_uid=str(args.get("old_uid", "")),
                    new_value=str(args.get("new_value", "")),
                    mode=mode,
                    valid_from=args.get("valid_from"),
                    valid_to=args.get("valid_to"),
                    trust_tier=trust,
                    transport=Transport.MCP,
                    source=str(args.get("source", "")),
                )
                return _tool_ok(
                    {
                        "new_uid": new_fact.uid,
                        "continuation_uid": cont.uid if cont else None,
                        "mode": mode.value,
                    }
                )

            if name == "add_vaccine":
                trust = _parse_trust(args.get("trust_tier"), TrustTier.LOCAL_FILE)
                raw_trigs = args.get("triggers") or []
                if not isinstance(raw_trigs, list):
                    return _tool_err("'triggers' must be an array of strings.")
                vac = add_vaccine(
                    self.store,
                    symptom=str(args.get("symptom", "")),
                    root_cause=str(args.get("root_cause", "")),
                    verified_fix=str(args.get("verified_fix", "")),
                    triggers=tuple(str(t) for t in raw_trigs),
                    tool_filter=str(args.get("tool_filter", "")),
                    scope=str(args.get("scope", "global")),
                    trust_tier=trust,
                    transport=Transport.MCP,
                )
                return _tool_ok(
                    {
                        "uid": vac.uid,
                        "status": vac.status.value,
                        "trust_tier": vac.trust_tier.value,
                    }
                )

            if name == "verify_anchors":
                anchors = self.store.list_all_anchors()
                results = verify_anchors_batch(anchors, self.allowed_roots)
                return _tool_ok(
                    {
                        "total": len(results),
                        "results": [
                            {
                                "anchor_id": v.anchor.id,
                                "rel_path": v.anchor.rel_path,
                                "status": v.status.value,
                                "reason": v.reason,
                            }
                            for v in results
                        ],
                    }
                )

            if name == "audit_status":
                return _tool_ok(self.store.integrity_audit())

            return _tool_err(f"Unknown tool: {name}")

        except SecurityPolicyError as exc:
            self.store.record_audit_event(
                action="mcp_security_block",
                transport=Transport.MCP,
                target_uid=name,
                payload={"reason": str(exc)[:200]},
            )
            return _tool_err(str(exc))
        except (ImmuneMemError, OSError, ValueError, KeyError, TypeError) as exc:
            return _tool_err(str(exc))

    def handle_message(self, msg: Any) -> dict[str, Any] | None:
        """Process one decoded JSON-RPC 2.0 message. Returns ``None`` for notifications."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON-RPC 2.0 object.")

        is_notification = "id" not in msg
        msg_id = msg.get("id")
        method = msg.get("method")
        if not isinstance(method, str) or not method:
            return None if is_notification else _jsonrpc_error(msg_id, -32600, "Missing method.")

        params = msg.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return (
                None
                if is_notification
                else _jsonrpc_error(msg_id, -32602, "Params must be a JSON object.")
            )

        if method == "notifications/initialized":
            return None

        if is_notification:
            return None

        if method == "initialize":
            req_proto = str(params.get("protocolVersion") or DEFAULT_PROTOCOL)
            negotiated = req_proto if req_proto in SUPPORTED_PROTOCOLS else DEFAULT_PROTOCOL
            return _jsonrpc_result(
                msg_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "immune-mem", "version": __version__},
                },
            )

        if method == "ping":
            return _jsonrpc_result(msg_id, {})

        if method == "tools/list":
            return _jsonrpc_result(msg_id, {"tools": TOOLS_SPEC})

        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or not tool_name:
                return _jsonrpc_error(msg_id, -32602, "Missing tool name.")
            tool_args = params.get("arguments")
            if tool_args is None:
                tool_args = {}
            if not isinstance(tool_args, dict):
                return _jsonrpc_error(msg_id, -32602, "Tool arguments must be a JSON object.")
            result = self._call_tool(tool_name, tool_args)
            return _jsonrpc_result(msg_id, result)

        return _jsonrpc_error(msg_id, -32601, f"Method not found: {method}")

    def serve_streams(self, stdin: BinaryIO, stdout: BinaryIO) -> int:
        """Serve newline-delimited JSON-RPC 2.0 frames using binary LF-only I/O."""
        while True:
            raw_line = stdin.readline(MAX_MESSAGE_BYTES + 1)
            if not raw_line:
                break
            if len(raw_line) > MAX_MESSAGE_BYTES:
                # Drain remainder of oversized line until newline or EOF.
                while raw_line and not raw_line.endswith(b"\n"):
                    raw_line = stdin.readline(65536)
                err = _jsonrpc_error(None, -32600, "Message exceeds 2 MiB size limit.")
                stdout.write(json.dumps(err, ensure_ascii=True).encode("utf-8") + b"\n")
                stdout.flush()
                continue

            stripped = raw_line.strip()
            if not stripped:
                continue

            try:
                decoded = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                err = _jsonrpc_error(None, -32700, "Parse error: invalid UTF-8 or JSON.")
                stdout.write(json.dumps(err, ensure_ascii=True).encode("utf-8") + b"\n")
                stdout.flush()
                continue

            response = self.handle_message(decoded)
            if response is not None:
                stdout.write(json.dumps(response, ensure_ascii=True).encode("utf-8") + b"\n")
                stdout.flush()
        return 0


def serve_stdio(
    db_path: str | Path,
    *,
    allowed_roots: Sequence[str | Path] | None = None,
    lang: str = DEFAULT_LANG,
    model_dir: str | Path | None = None,
) -> int:
    """Entry point for ``immune-mem mcp-serve`` using binary stdio buffers."""
    with ImmuneMcpServer(
        db_path, allowed_roots=allowed_roots, lang=lang, model_dir=model_dir
    ) as server:
        return server.serve_streams(sys.stdin.buffer, sys.stdout.buffer)
