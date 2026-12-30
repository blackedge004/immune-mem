"""Command-line interface for ImmuneMem."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .anchors import compute_anchor, verify_anchors_batch
from .hooks import run_hook_stdio
from .lang import LANG_MODES, normalize_lang
from .mcp import serve_stdio
from .models import (
    AnchorSpec,
    EdgeRelation,
    FactKind,
    ImmuneMemError,
    SupersedeMode,
    Transport,
    TrustTier,
    VaccineStatus,
    ValidationError,
)
from .ranker import recall
from .retrieval import (
    find_candidates,
    index_embeddings,
    memory_title,
    select_relevant,
    similar_facts,
)
from .semantic import OnnxEmbedder, load_embedder
from .store import ImmuneStore
from .vaccines import add_vaccine, review_vaccine

DEFAULT_DB_PATH = ".immune_mem/memory.db"
EXPLAIN_ROWS = 8


def _resolve_db(arg_db: str | None) -> Path:
    if arg_db:
        return Path(arg_db)
    env_db = os.environ.get("IMMUNE_MEM_DB", "").strip()
    return Path(env_db) if env_db else Path(DEFAULT_DB_PATH)


def _resolve_roots(arg_roots: Sequence[str] | None) -> tuple[Path, ...]:
    if arg_roots:
        return tuple(Path(r) for r in arg_roots)
    env_roots = os.environ.get("IMMUNE_MEM_ROOTS", "").strip()
    if env_roots:
        return tuple(Path(p) for p in env_roots.split(os.pathsep) if p.strip())
    return ()


def _parse_anchor_spec(raw: str) -> AnchorSpec:
    """Parse ``path`` or ``path:start-end`` or ``path:line`` without breaking drive letters."""
    text = raw.strip()
    if not text:
        raise ValidationError("Anchor specification must not be empty.")
    prefix = ""
    rest = text
    if len(text) >= 2 and text[0].isalpha() and text[1] == ":":
        prefix = text[:2]
        rest = text[2:]
    if ":" not in rest:
        return AnchorSpec(path=text)
    path_part, span_part = rest.rsplit(":", 1)
    full_path = prefix + path_part
    if not span_part.strip():
        return AnchorSpec(path=full_path)
    if "-" in span_part:
        s_raw, e_raw = span_part.split("-", 1)
        try:
            start = int(s_raw)
            end = int(e_raw)
        except ValueError as exc:
            raise ValidationError(f"Invalid anchor line span: {raw!r}") from exc
        return AnchorSpec(path=full_path, line_start=start, line_end=end)
    try:
        line = int(span_part)
    except ValueError as exc:
        raise ValidationError(f"Invalid anchor line number: {raw!r}") from exc
    return AnchorSpec(path=full_path, line_start=line, line_end=line)


def _parse_link_spec(raw: str) -> tuple[EdgeRelation, str]:
    if ":" not in raw:
        raise ValidationError(f"Link must be '<relation>:<uid>', got {raw!r}")
    rel_s, uid = raw.split(":", 1)
    try:
        rel = EdgeRelation(rel_s.strip().lower())
    except ValueError as exc:
        raise ValidationError(f"Invalid edge relation: {rel_s!r}") from exc
    if not uid.strip():
        raise ValidationError(f"Link target uid must not be empty: {raw!r}")
    return rel, uid.strip()


def _emit(data: Any, *, as_json: bool, text_line: str = "") -> None:
    if as_json:
        sys.stdout.write(json.dumps(data, ensure_ascii=True, indent=2) + "\n")
    else:
        sys.stdout.write((text_line or str(data)) + "\n")


def _explain(
    store: ImmuneStore, args: argparse.Namespace, lang: str, embedder: OnnxEmbedder | None
) -> list[dict[str, Any]]:
    cands, _, _ = find_candidates(
        store,
        args.query,
        lang=lang,
        embedder=embedder,
        scope=args.scope,
        tool_name=args.tool,
        as_of_valid=args.as_of_valid,
        as_of_recorded=args.as_of_recorded,
    )
    kept = {id(c) for c in select_relevant(cands)}
    return [
        {
            "recalled": id(c) in kept,
            "probability": round(c.probability, 3),
            "threshold": c.threshold,
            "matched_stems": list(c.matched),
            "coverage": round(c.coverage, 3),
            "cosine": None if c.cosine is None else round(c.cosine, 3),
            "uid": c.record.uid,
            "title": memory_title(c.record),
        }
        for c in cands[:EXPLAIN_ROWS]
    ]


def _render_explain(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No candidates: no stored memory shares meaning or words with this query."
    lines = []
    for r in rows:
        cosine = "" if r["cosine"] is None else f" cosine={r['cosine']:.2f}"
        lines.append(
            f"{'RECALLED' if r['recalled'] else 'left out'} "
            f"p={r['probability']:.2f}/{r['threshold']:.2f}{cosine} "
            f"stems={','.join(r['matched_stems']) or '-'} [{r['uid']}] {r['title'][:80]}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="immune-mem",
        description="Local-first bi-temporal AI agent memory & failure-vaccine immune system.",
    )
    parser.add_argument("--version", action="version", version=f"immune-mem {__version__}")
    parser.add_argument("--db", default=None, help="Path to SQLite WAL database.")
    parser.add_argument(
        "--root",
        action="append",
        default=None,
        help="Allowed root directory for disk-verified anchors (repeatable).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument(
        "--lang",
        choices=LANG_MODES,
        default=None,
        help="Text analysis: auto handles English, Spanish and mixes (default: $IMMUNE_MEM_LANG).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Local ONNX model folder for semantic recall (default: $IMMUNE_MEM_MODEL or off).",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # add-fact
    p_add = sub.add_parser("add-fact", help="Add a new bi-temporal fact.")
    p_add.add_argument("--scope", default="global")
    p_add.add_argument("--key", required=True)
    p_add.add_argument("--value", required=True)
    p_add.add_argument(
        "--kind",
        choices=[k.value for k in FactKind],
        default=FactKind.FACT.value,
    )
    p_add.add_argument(
        "--trust",
        choices=[t.value for t in TrustTier],
        default=TrustTier.USER_DIRECT.value,
    )
    p_add.add_argument("--source", default="")
    p_add.add_argument("--tags", default="")
    p_add.add_argument("--valid-from", default=None)
    p_add.add_argument("--valid-to", default=None)
    p_add.add_argument(
        "--anchor",
        action="append",
        default=[],
        help="Disk evidence anchor 'path[:start-end]' (repeatable; requires --root).",
    )
    p_add.add_argument(
        "--link",
        action="append",
        default=[],
        help="Semantic edge '<relation>:<target_uid>' (repeatable).",
    )

    # supersede
    p_sup = sub.add_parser("supersede", help="Supersede an active fact (evolution or correction).")
    p_sup.add_argument("--old", required=True, help="UID of the existing active fact.")
    p_sup.add_argument("--value", required=True, help="New fact value.")
    p_sup.add_argument(
        "--mode",
        choices=[m.value for m in SupersedeMode],
        default=SupersedeMode.EVOLUTION.value,
    )
    p_sup.add_argument("--valid-from", default=None)
    p_sup.add_argument("--valid-to", default=None)
    p_sup.add_argument(
        "--trust",
        choices=[t.value for t in TrustTier],
        default=TrustTier.USER_DIRECT.value,
    )
    p_sup.add_argument("--source", default="")

    # retire
    p_ret = sub.add_parser(
        "retire", help="Close a fact that another one, with a different key, made outdated."
    )
    p_ret.add_argument("--uid", required=True, help="UID of the outdated fact.")
    p_ret.add_argument("--by", required=True, help="UID of the fact that replaces it.")

    # add-vaccine
    p_vac = sub.add_parser("add-vaccine", help="Add a failure vaccine.")
    p_vac.add_argument("--symptom", required=True)
    p_vac.add_argument("--root-cause", required=True)
    p_vac.add_argument("--fix", required=True)
    p_vac.add_argument("--trigger", action="append", default=[])
    p_vac.add_argument("--tool-filter", default="")
    p_vac.add_argument("--scope", default="global")
    p_vac.add_argument(
        "--trust",
        choices=[t.value for t in TrustTier],
        default=TrustTier.USER_DIRECT.value,
    )

    # review-vaccine
    p_rev = sub.add_parser("review-vaccine", help="List, approve, reject, or retract vaccines.")
    group = p_rev.add_mutually_exclusive_group(required=True)
    group.add_argument("--list-pending", action="store_true")
    group.add_argument("--approve", default=None, help="Vaccine UID to approve.")
    group.add_argument("--reject", default=None, help="Vaccine UID to reject.")
    group.add_argument("--retract", default=None, help="Vaccine UID to retract.")

    # recall
    p_rec = sub.add_parser("recall", help="Recall facts and vaccines under a token budget.")
    p_rec.add_argument("query")
    p_rec.add_argument("--budget", type=int, default=400)
    p_rec.add_argument("--max-facts", type=int, default=10)
    p_rec.add_argument("--scope", default=None)
    p_rec.add_argument("--tool", default=None)
    p_rec.add_argument("--as-of-valid", default=None)
    p_rec.add_argument("--as-of-recorded", default=None)
    p_rec.add_argument(
        "--explain",
        action="store_true",
        help="Show the evidence and probability of the closest candidates, kept or not.",
    )

    # index
    sub.add_parser("index", help="Precompute semantic vectors (requires --model).")

    # verify
    sub.add_parser("verify", help="Verify all persisted disk evidence anchors.")

    # audit
    sub.add_parser("audit", help="Run SQLite quick_check, FTS5 integrity, and audit hash-chain.")

    # hook
    p_hook = sub.add_parser("hook", help="Run Claude Code PreInvocation hook adapter over stdio.")
    p_hook.add_argument("--budget", type=int, default=350)
    p_hook.add_argument("--scope", default=None)
    p_hook.add_argument("--trust-hook-cwd", action="store_true")

    # mcp-serve
    sub.add_parser("mcp-serve", help="Run stdio JSON-RPC 2.0 MCP server.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    db_path = _resolve_db(args.db)
    roots = _resolve_roots(args.root)
    as_json = bool(args.json)
    model_dir = args.model or os.environ.get("IMMUNE_MEM_MODEL", "").strip() or None

    try:
        lang = normalize_lang(args.lang or os.environ.get("IMMUNE_MEM_LANG"))
        if args.command == "hook":
            return run_hook_stdio(
                db_path=db_path,
                allowed_roots=roots or None,
                budget_tokens=args.budget,
                scope=args.scope,
                trust_hook_cwd=bool(args.trust_hook_cwd),
                lang=lang,
                model_dir=model_dir,
            )

        if args.command == "mcp-serve":
            return serve_stdio(
                db_path, allowed_roots=roots or None, lang=lang, model_dir=model_dir
            )

        if args.command == "index":
            embedder = load_embedder(model_dir)
            if embedder is None:
                raise ValidationError("--model (or IMMUNE_MEM_MODEL) is required for index.")
            if not db_path.is_file():
                raise ValidationError(f"Database does not exist: {db_path}")
            with ImmuneStore(db_path) as store:
                stats = index_embeddings(store, embedder)
            _emit(
                stats,
                as_json=as_json,
                text_line=f"Indexed {stats['memories']} memories with {stats['model']}",
            )
            return 0

        if args.command == "add-fact":
            if args.anchor and not roots:
                raise ValidationError("--root (or IMMUNE_MEM_ROOTS) is required with --anchor.")
            links = tuple(_parse_link_spec(raw) for raw in args.link)
            computed_anchors: list[tuple[str, int | None, int | None, str, int]] = [
                compute_anchor(_parse_anchor_spec(raw_anc), roots) for raw_anc in args.anchor
            ]
            with ImmuneStore(db_path) as store:
                fact = store.add_fact(
                    scope=args.scope,
                    key=args.key,
                    value=args.value,
                    kind=FactKind(args.kind),
                    trust_tier=TrustTier(args.trust),
                    transport=Transport.CLI,
                    valid_from=args.valid_from,
                    valid_to=args.valid_to,
                    source=args.source,
                    tags=args.tags,
                    links=links,
                )
                attached: list[dict[str, Any]] = []
                for rel_p, ls, le, sha, bsize in computed_anchors:
                    rec = store.attach_anchor(
                        fact_id=fact.id,
                        rel_path=rel_p,
                        line_start=ls,
                        line_end=le,
                        sha256=sha,
                        byte_size=bsize,
                        transport=Transport.CLI,
                    )
                    attached.append({"id": rec.id, "rel_path": rec.rel_path, "sha256": rec.sha256})
                similar = similar_facts(store, fact, lang=lang, embedder=load_embedder(model_dir))
            lines = [f"Added fact {fact.uid} ({fact.scope}.{fact.key})"]
            if similar:
                lines.append("Similar facts already stored. If one is now outdated, close it with:")
                lines.append(f"  immune-mem retire --by {fact.uid} --uid <uid>")
                lines += [f"  {f.uid}  {f.scope}.{f.key}: {f.value[:100]}" for f in similar]
            _emit(
                {
                    "uid": fact.uid,
                    "scope": fact.scope,
                    "key": fact.key,
                    "valid_from": fact.valid_from,
                    "anchors": attached,
                    "similar": [
                        {"uid": f.uid, "scope": f.scope, "key": f.key, "value": f.value}
                        for f in similar
                    ],
                },
                as_json=as_json,
                text_line="\n".join(lines),
            )
            return 0

        if args.command == "supersede":
            with ImmuneStore(db_path) as store:
                new_f, cont_f = store.supersede_fact(
                    old_uid=args.old,
                    new_value=args.value,
                    mode=SupersedeMode(args.mode),
                    valid_from=args.valid_from,
                    valid_to=args.valid_to,
                    trust_tier=TrustTier(args.trust),
                    transport=Transport.CLI,
                    source=args.source,
                )
            _emit(
                {
                    "new_uid": new_f.uid,
                    "continuation_uid": cont_f.uid if cont_f else None,
                    "mode": args.mode,
                },
                as_json=as_json,
                text_line=f"Superseded {args.old} -> {new_f.uid} (mode={args.mode})",
            )
            return 0

        if args.command == "retire":
            with ImmuneStore(db_path) as store:
                old = store.retire_fact(uid=args.uid, superseded_by=args.by)
            _emit(
                {"uid": old.uid, "status": old.status.value, "superseded_by": args.by},
                as_json=as_json,
                text_line=f"Retired {old.uid} ({old.scope}.{old.key})",
            )
            return 0

        if args.command == "add-vaccine":
            with ImmuneStore(db_path) as store:
                vac = add_vaccine(
                    store,
                    symptom=args.symptom,
                    root_cause=args.root_cause,
                    verified_fix=args.fix,
                    triggers=tuple(args.trigger),
                    tool_filter=args.tool_filter,
                    scope=args.scope,
                    trust_tier=TrustTier(args.trust),
                    transport=Transport.CLI,
                )
            _emit(
                {"uid": vac.uid, "status": vac.status.value, "triggers": list(vac.triggers)},
                as_json=as_json,
                text_line=f"Added vaccine {vac.uid} (status={vac.status.value})",
            )
            return 0

        if args.command == "review-vaccine":
            with ImmuneStore(db_path) as store:
                if args.list_pending:
                    pending = store.list_vaccines(status=VaccineStatus.PENDING_REVIEW)
                    payload = [
                        {
                            "uid": v.uid,
                            "symptom": v.symptom,
                            "root_cause": v.root_cause,
                            "verified_fix": v.verified_fix,
                            "triggers": list(v.triggers),
                        }
                        for v in pending
                    ]
                    text = "\n".join(f"{v.uid}: {v.symptom}" for v in pending) or "No pending."
                    _emit({"pending": payload}, as_json=as_json, text_line=text)
                    return 0
                if args.approve:
                    uid, dec = args.approve, VaccineStatus.ACTIVE
                elif args.reject:
                    uid, dec = args.reject, VaccineStatus.REJECTED
                else:
                    uid, dec = args.retract, VaccineStatus.RETRACTED
                updated = review_vaccine(store, uid=uid, decision=dec)
            _emit(
                {"uid": updated.uid, "status": updated.status.value},
                as_json=as_json,
                text_line=f"Vaccine {updated.uid} -> {updated.status.value}",
            )
            return 0

        if args.command == "recall":
            with ImmuneStore(db_path, read_only=True) as store:
                if not store.is_available:
                    _emit(
                        {"context_block": "", "facts": [], "vaccines": [], "estimated_tokens": 0},
                        as_json=as_json,
                        text_line="",
                    )
                    return 0
                embedder = load_embedder(model_dir)
                if args.explain:
                    rows = _explain(store, args, lang, embedder)
                    _emit(rows, as_json=as_json, text_line=_render_explain(rows))
                    return 0
                res = recall(
                    store,
                    args.query,
                    allowed_roots=roots or None,
                    budget_tokens=args.budget,
                    max_facts=args.max_facts,
                    scope=args.scope,
                    tool_name=args.tool,
                    as_of_valid=args.as_of_valid,
                    as_of_recorded=args.as_of_recorded,
                    lang=lang,
                    embedder=embedder,
                )
            _emit(
                {
                    "context_block": res.context_block,
                    "estimated_tokens": res.estimated_tokens,
                    "budget_tokens": res.budget_tokens,
                    "stale_count": res.stale_count,
                    "elapsed_ms": res.elapsed_ms,
                    "facts": [rf.fact.uid for rf in res.facts],
                    "vaccines": [mv.vaccine.uid for mv in res.vaccines],
                },
                as_json=as_json,
                text_line=res.context_block,
            )
            return 0

        if args.command == "verify":
            if not roots:
                raise ValidationError("--root (or IMMUNE_MEM_ROOTS) is required for verify.")
            with ImmuneStore(db_path, read_only=True) as store:
                if not store.is_available:
                    raise ValidationError(f"Database does not exist: {db_path}")
                anchors = store.list_all_anchors()
            results = verify_anchors_batch(anchors, roots)
            payload = [
                {
                    "anchor_id": v.anchor.id,
                    "fact_id": v.anchor.fact_id,
                    "rel_path": v.anchor.rel_path,
                    "status": v.status.value,
                    "reason": v.reason,
                }
                for v in results
            ]
            summary = "\n".join(f"{r['rel_path']}: {r['status']}" for r in payload) or "No anchors."
            bad = any(v.status.value != "valid" for v in results)
            _emit(
                {"total": len(results), "results": payload},
                as_json=as_json,
                text_line=summary,
            )
            return 1 if bad else 0

        if args.command == "audit":
            if not db_path.is_file():
                raise ValidationError(f"Database does not exist: {db_path}")
            with ImmuneStore(db_path, read_only=False) as store:
                report = store.integrity_audit()
            _emit(
                report,
                as_json=as_json,
                text_line=(
                    f"Audit OK: {report['counts']}"
                    if report["ok"]
                    else f"Audit FAILED: {report['errors']}"
                ),
            )
            return 0 if report["ok"] else 1

    except (ImmuneMemError, OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    return 0
