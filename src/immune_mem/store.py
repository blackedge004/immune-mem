"""Bi-temporal causal DAG store with explicit supersede modes and hash-chained audit."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

from .models import (
    UTC_FORMAT,
    AnchorRecord,
    ConflictError,
    EdgeRecord,
    EdgeRelation,
    FactKind,
    FactRecord,
    FactStatus,
    NotFoundError,
    SupersedeMode,
    Transport,
    TrustTier,
    VaccineRecord,
    VaccineStatus,
    ValidationError,
    intervals_overlap,
    normalize_utc,
    parse_utc,
    utc_now,
)
from .schema import (
    initialize_schema,
    open_readonly_connection,
    open_writer_connection,
    run_fts_integrity_check,
)
from .security import enforce_replace_policy, enforce_write_policy, sanitize_field

GENESIS_HASH = "0" * 64


def _canonical_json(data: dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_audit_hash(
    *,
    entry_id: int,
    prev_hash: str,
    recorded_at: str,
    action: str,
    transport: str,
    target_uid: str,
    payload_json: str,
) -> str:
    """Compute canonical SHA-256 hash linking an audit log entry to its predecessor."""
    envelope = _canonical_json(
        {
            "action": action,
            "id": entry_id,
            "payload_json": payload_json,
            "prev_hash": prev_hash,
            "recorded_at": recorded_at,
            "target_uid": target_uid,
            "transport": transport,
        }
    )
    return hashlib.sha256(envelope.encode("utf-8")).hexdigest()


def _row_to_fact(row: sqlite3.Row) -> FactRecord:
    return FactRecord(
        id=int(row["id"]),
        uid=str(row["uid"]),
        scope=str(row["scope"]),
        key=str(row["key"]),
        value=str(row["value"]),
        kind=FactKind(str(row["kind"])),
        trust_tier=TrustTier(str(row["trust_tier"])),
        status=FactStatus(str(row["status"])),
        valid_from=str(row["valid_from"]),
        valid_to=str(row["valid_to"]) if row["valid_to"] is not None else None,
        recorded_at=str(row["recorded_at"]),
        superseded_at=str(row["superseded_at"]) if row["superseded_at"] is not None else None,
        source=str(row["source"]),
        tags=str(row["tags"]),
        metadata=json.loads(str(row["metadata_json"])),
    )


def _row_to_edge(row: sqlite3.Row) -> EdgeRecord:
    return EdgeRecord(
        id=int(row["id"]),
        src_id=int(row["src_id"]),
        dst_id=int(row["dst_id"]),
        relation=EdgeRelation(str(row["relation"])),
        recorded_at=str(row["recorded_at"]),
        metadata=json.loads(str(row["metadata_json"])),
    )


def _row_to_anchor(row: sqlite3.Row) -> AnchorRecord:
    return AnchorRecord(
        id=int(row["id"]),
        fact_id=int(row["fact_id"]),
        rel_path=str(row["rel_path"]),
        line_start=int(row["line_start"]) if row["line_start"] is not None else None,
        line_end=int(row["line_end"]) if row["line_end"] is not None else None,
        sha256=str(row["sha256"]),
        newline_mode=str(row["newline_mode"]),
        byte_size=int(row["byte_size"]),
        created_at=str(row["created_at"]),
    )


def _row_to_vaccine(row: sqlite3.Row) -> VaccineRecord:
    raw_triggers = json.loads(str(row["triggers_json"]))
    return VaccineRecord(
        id=int(row["id"]),
        uid=str(row["uid"]),
        symptom=str(row["symptom"]),
        root_cause=str(row["root_cause"]),
        verified_fix=str(row["verified_fix"]),
        triggers=tuple(str(t) for t in raw_triggers),
        tool_filter=str(row["tool_filter"]),
        scope=str(row["scope"]),
        trust_tier=TrustTier(str(row["trust_tier"])),
        status=VaccineStatus(str(row["status"])),
        hit_count=int(row["hit_count"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def escape_fts5_query(query: str) -> str:
    """Convert arbitrary user text into a safe OR-joined FTS5 phrase query."""
    tokens: list[str] = []
    current: list[str] = []
    for ch in query:
        if ch.isalnum() or ch in "._-":
            current.append(ch)
        else:
            if current:
                tokens.append("".join(current))
                current = []
    if current:
        tokens.append("".join(current))
    if not tokens:
        return ""
    deduped = list(dict.fromkeys(t.lower() for t in tokens if t))[:24]
    return " OR ".join(f'"{t}"' for t in deduped)


def _prefix_query(stems: Sequence[str]) -> str:
    """Safe OR-joined FTS5 prefix query; stems are alphanumeric but quoted anyway."""
    clean = (s.replace('"', "") for s in stems)
    return " OR ".join(f'"{s}"*' for s in clean if s)


class ImmuneStore:
    """Local SQLite WAL + FTS5 bi-temporal knowledge graph store."""

    def __init__(self, db_path: str | Path, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        self._conn: sqlite3.Connection | None
        if read_only:
            self._conn = open_readonly_connection(self.db_path)
        else:
            self._conn = open_writer_connection(self.db_path)
            initialize_schema(self._conn)

    @property
    def is_available(self) -> bool:
        return self._conn is not None

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> ImmuneStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise NotFoundError(f"Database does not exist: {self.db_path}")
        return self._conn

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        if self.read_only:
            raise ValidationError("Cannot perform writes on a read-only ImmuneStore.")
        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def _append_audit(
        self,
        conn: sqlite3.Connection,
        *,
        recorded_at: str,
        action: str,
        transport: Transport,
        target_uid: str,
        payload: dict[str, Any],
    ) -> None:
        last = conn.execute(
            "SELECT entry_hash FROM audit_log ORDER BY id DESC LIMIT 1"
        ).fetchone()
        prev_hash = str(last["entry_hash"]) if last is not None else GENESIS_HASH
        payload_json = _canonical_json(payload)
        cur = conn.execute(
            """
            INSERT INTO audit_log(
                prev_hash, entry_hash, recorded_at, action, transport, target_uid, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (prev_hash, "", recorded_at, action, transport.value, target_uid, payload_json),
        )
        entry_id = int(cur.lastrowid)
        entry_hash = compute_audit_hash(
            entry_id=entry_id,
            prev_hash=prev_hash,
            recorded_at=recorded_at,
            action=action,
            transport=transport.value,
            target_uid=target_uid,
            payload_json=payload_json,
        )
        conn.execute(
            "UPDATE audit_log SET entry_hash = ? WHERE id = ?",
            (entry_hash, entry_id),
        )

    def _check_no_overlap(
        self,
        conn: sqlite3.Connection,
        *,
        scope: str,
        key: str,
        valid_from: str,
        valid_to: str | None,
        exclude_id: int | None = None,
    ) -> None:
        if not key:
            return
        rows = conn.execute(
            """
            SELECT id, uid, valid_from, valid_to
            FROM facts
            WHERE scope = ? AND key = ?
              AND superseded_at IS NULL
              AND status != 'retracted'
            """,
            (scope, key),
        ).fetchall()
        for row in rows:
            if exclude_id is not None and int(row["id"]) == exclude_id:
                continue
            existing_from = str(row["valid_from"])
            existing_to = str(row["valid_to"]) if row["valid_to"] is not None else None
            if intervals_overlap(valid_from, valid_to, existing_from, existing_to):
                raise ConflictError(
                    f"Overlapping active fact for ({scope!r}, {key!r}) conflicts with "
                    f"uid={row['uid']} [{existing_from}, {existing_to or 'inf'})."
                )

    def _would_create_cycle(
        self, conn: sqlite3.Connection, src_id: int, dst_id: int
    ) -> bool:
        if src_id == dst_id:
            return True
        row = conn.execute(
            """
            WITH RECURSIVE reach(node_id) AS (
                SELECT dst_id FROM edges WHERE src_id = ?
                UNION
                SELECT e.dst_id FROM edges e JOIN reach r ON e.src_id = r.node_id
            )
            SELECT 1 FROM reach WHERE node_id = ? LIMIT 1
            """,
            (dst_id, src_id),
        ).fetchone()
        return row is not None

    def _add_edge_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        src_id: int,
        dst_id: int,
        relation: EdgeRelation,
        recorded_at: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._would_create_cycle(conn, src_id, dst_id):
            raise ConflictError(
                f"Adding edge ({src_id} --{relation.value}--> {dst_id}) would create a cycle."
            )
        conn.execute(
            """
            INSERT OR IGNORE INTO edges(src_id, dst_id, relation, recorded_at, metadata_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (src_id, dst_id, relation.value, recorded_at, _canonical_json(metadata or {})),
        )

    def add_fact(
        self,
        *,
        scope: str,
        key: str,
        value: str,
        kind: FactKind = FactKind.FACT,
        trust_tier: TrustTier = TrustTier.USER_DIRECT,
        transport: Transport = Transport.CLI,
        valid_from: str | None = None,
        valid_to: str | None = None,
        source: str = "",
        tags: str = "",
        metadata: dict[str, Any] | None = None,
        links: tuple[tuple[EdgeRelation, str], ...] = (),
        uid: str | None = None,
    ) -> FactRecord:
        """Persist a new bi-temporal fact with security policy and overlap checks."""
        policy = enforce_write_policy(
            trust_tier,
            transport,
            (scope, key, value, source, tags),
        )
        clean_scope, r1 = sanitize_field(scope.strip() or "global")
        clean_key, r2 = sanitize_field(key.strip())
        clean_value, r3 = sanitize_field(value.strip())
        clean_source, r4 = sanitize_field(source.strip())
        clean_tags, r5 = sanitize_field(tags.strip())
        if not clean_key or not clean_value:
            raise ValidationError("Both 'key' and 'value' must be non-empty.")

        now = utc_now()
        v_from = normalize_utc(valid_from) if valid_from is not None else now
        v_to = normalize_utc(valid_to) if valid_to is not None else None
        if v_to is not None and v_to <= v_from:
            raise ValidationError("valid_to must be strictly greater than valid_from.")

        fact_uid = uid or f"f_{uuid.uuid4().hex[:12]}"
        all_redactions = tuple(dict.fromkeys((*r1, *r2, *r3, *r4, *r5)))

        with self._write_tx() as conn:
            self._check_no_overlap(
                conn,
                scope=clean_scope,
                key=clean_key,
                valid_from=v_from,
                valid_to=v_to,
            )
            cur = conn.execute(
                """
                INSERT INTO facts(
                    uid, scope, key, value, kind, trust_tier, status,
                    valid_from, valid_to, recorded_at, superseded_at,
                    source, tags, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                """,
                (
                    fact_uid,
                    clean_scope,
                    clean_key,
                    clean_value,
                    kind.value,
                    trust_tier.value,
                    FactStatus.ACTIVE.value,
                    v_from,
                    v_to,
                    now,
                    clean_source,
                    clean_tags,
                    _canonical_json(metadata or {}),
                ),
            )
            fact_id = int(cur.lastrowid)

            for relation, target_uid in links:
                target = conn.execute(
                    "SELECT id FROM facts WHERE uid = ?", (target_uid,)
                ).fetchone()
                if target is None:
                    raise NotFoundError(f"Link target fact not found: {target_uid}")
                self._add_edge_in_tx(
                    conn,
                    src_id=fact_id,
                    dst_id=int(target["id"]),
                    relation=relation,
                    recorded_at=now,
                )

            self._append_audit(
                conn,
                recorded_at=now,
                action="add_fact",
                transport=transport,
                target_uid=fact_uid,
                payload={
                    "key": clean_key,
                    "kind": kind.value,
                    "redactions": list(all_redactions),
                    "scope": clean_scope,
                    "trust_tier": trust_tier.value,
                    "warnings": list(policy.warnings),
                },
            )
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
            assert row is not None
            return _row_to_fact(row)

    def supersede_fact(
        self,
        *,
        old_uid: str,
        new_value: str,
        mode: SupersedeMode = SupersedeMode.EVOLUTION,
        valid_from: str | None = None,
        valid_to: str | None = None,
        trust_tier: TrustTier = TrustTier.USER_DIRECT,
        transport: Transport = Transport.CLI,
        source: str = "",
        tags: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[FactRecord, FactRecord | None]:
        """Supersede an existing fact using explicit correction or evolution semantics.

        Returns ``(new_fact, continuation_fact_or_none)``.
        In ``evolution`` mode, creates a bounded historical continuation ``old'``
        (without cloning live disk anchors) linked via ``truncated_from`` so
        queries for ``(T_r=now, T_v < new.valid_from)`` preserve full history.
        """
        policy = enforce_write_policy(trust_tier, transport, (new_value, source, tags or ""))
        clean_value, redactions = sanitize_field(new_value.strip())
        clean_source, _ = sanitize_field(source.strip())
        if not clean_value:
            raise ValidationError("new_value must be non-empty.")

        now = utc_now()
        with self._write_tx() as conn:
            old_row = conn.execute("SELECT * FROM facts WHERE uid = ?", (old_uid,)).fetchone()
            if old_row is None:
                raise NotFoundError(f"Fact not found: {old_uid}")
            old = _row_to_fact(old_row)
            if old.superseded_at is not None or old.status is not FactStatus.ACTIVE:
                raise ConflictError(
                    f"Fact {old.uid} is not currently active (status={old.status.value})."
                )
            enforce_replace_policy(old.trust_tier, transport, old.uid)

            if mode is SupersedeMode.EVOLUTION:
                if valid_from is not None:
                    new_v_from = normalize_utc(valid_from)
                    if new_v_from <= old.valid_from:
                        raise ValidationError(
                            "evolution mode requires valid_from strictly greater than "
                            f"old.valid_from ({old.valid_from}); use correction mode instead."
                        )
                elif now == old.valid_from:
                    # Handle coarse OS clock granularity (e.g. Windows) for rapid
                    # same-process evolution without colliding on valid_from.
                    next_dt = parse_utc(old.valid_from) + timedelta(microseconds=1)
                    new_v_from = next_dt.strftime(UTC_FORMAT)
                    now = new_v_from
                elif now < old.valid_from:
                    raise ValidationError(
                        "evolution mode requires valid_from strictly greater than "
                        f"old.valid_from ({old.valid_from}); use correction mode instead."
                    )
                else:
                    new_v_from = now
                new_v_to = normalize_utc(valid_to) if valid_to is not None else None
            else:
                new_v_from = (
                    normalize_utc(valid_from) if valid_from is not None else old.valid_from
                )
                new_v_to = normalize_utc(valid_to) if valid_to is not None else old.valid_to

            if new_v_to is not None and new_v_to <= new_v_from:
                raise ValidationError("valid_to must be strictly greater than valid_from.")

            continuation = self._close_in_tx(
                conn, old, now=now, until=new_v_from if mode is SupersedeMode.EVOLUTION else None
            )

            self._check_no_overlap(
                conn,
                scope=old.scope,
                key=old.key,
                valid_from=new_v_from,
                valid_to=new_v_to,
            )

            new_tags = sanitize_field(tags.strip())[0] if tags is not None else old.tags
            new_uid = f"f_{uuid.uuid4().hex[:12]}"
            cur_new = conn.execute(
                """
                INSERT INTO facts(
                    uid, scope, key, value, kind, trust_tier, status,
                    valid_from, valid_to, recorded_at, superseded_at,
                    source, tags, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                """,
                (
                    new_uid,
                    old.scope,
                    old.key,
                    clean_value,
                    old.kind.value,
                    trust_tier.value,
                    FactStatus.ACTIVE.value,
                    new_v_from,
                    new_v_to,
                    now,
                    clean_source or old.source,
                    new_tags,
                    _canonical_json(metadata or {}),
                ),
            )
            new_id = int(cur_new.lastrowid)
            self._add_edge_in_tx(
                conn,
                src_id=new_id,
                dst_id=old.id,
                relation=EdgeRelation.SUPERSEDES,
                recorded_at=now,
            )
            self._append_audit(
                conn,
                recorded_at=now,
                action=f"supersede_{mode.value}",
                transport=transport,
                target_uid=new_uid,
                payload={
                    "continuation_uid": continuation.uid if continuation else None,
                    "old_uid": old.uid,
                    "redactions": list(redactions),
                    "trust_tier": trust_tier.value,
                    "warnings": list(policy.warnings),
                },
            )
            new_row = conn.execute("SELECT * FROM facts WHERE id = ?", (new_id,)).fetchone()
            assert new_row is not None
            return _row_to_fact(new_row), continuation

    def _close_in_tx(
        self, conn: sqlite3.Connection, old: FactRecord, *, now: str, until: str | None
    ) -> FactRecord | None:
        """Close ``old`` on the transaction-time axis.

        With ``until``, keep a bounded copy so that queries about earlier dates still find it.
        """
        conn.execute(
            "UPDATE facts SET status = ?, superseded_at = ? WHERE id = ?",
            (FactStatus.SUPERSEDED.value, now, old.id),
        )
        if until is None:
            return None
        cur = conn.execute(
            """
            INSERT INTO facts(
                uid, scope, key, value, kind, trust_tier, status,
                valid_from, valid_to, recorded_at, superseded_at,
                source, tags, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
            """,
            (
                f"f_{uuid.uuid4().hex[:12]}",
                old.scope,
                old.key,
                old.value,
                old.kind.value,
                old.trust_tier.value,
                FactStatus.ACTIVE.value,
                old.valid_from,
                min(old.valid_to, until) if old.valid_to is not None else until,
                now,
                old.source,
                old.tags,
                _canonical_json({**old.metadata, "continuation_of": old.uid}),
            ),
        )
        cont_id = int(cur.lastrowid)
        self._add_edge_in_tx(
            conn,
            src_id=cont_id,
            dst_id=old.id,
            relation=EdgeRelation.TRUNCATED_FROM,
            recorded_at=now,
        )
        row = conn.execute("SELECT * FROM facts WHERE id = ?", (cont_id,)).fetchone()
        assert row is not None
        return _row_to_fact(row)

    def retire_fact(
        self, *, uid: str, superseded_by: str, transport: Transport = Transport.CLI
    ) -> FactRecord:
        """Close an active fact because another one, under a different key, made it outdated.

        The fact stops being true now: it stays visible to time-travel queries about the past.
        """
        now = utc_now()
        with self._write_tx() as conn:
            found = {}
            for role, wanted in (("old", uid), ("new", superseded_by)):
                row = conn.execute("SELECT * FROM facts WHERE uid = ?", (wanted,)).fetchone()
                if row is None:
                    raise NotFoundError(f"Fact not found: {wanted}")
                found[role] = _row_to_fact(row)
                if found[role].status is not FactStatus.ACTIVE:
                    raise ConflictError(f"Fact {wanted} is not currently active.")
            old, new = found["old"], found["new"]
            if old.id == new.id:
                raise ValidationError("A fact cannot replace itself.")
            enforce_replace_policy(old.trust_tier, transport, old.uid)
            # A fact that only becomes valid later was never true: leave no history for it.
            self._close_in_tx(conn, old, now=now, until=now if old.valid_from < now else None)
            self._add_edge_in_tx(
                conn,
                src_id=new.id,
                dst_id=old.id,
                relation=EdgeRelation.SUPERSEDES,
                recorded_at=now,
            )
            self._append_audit(
                conn,
                recorded_at=now,
                action="retire_fact",
                transport=transport,
                target_uid=old.uid,
                payload={"superseded_by": new.uid},
            )
            closed = conn.execute("SELECT * FROM facts WHERE id = ?", (old.id,)).fetchone()
            assert closed is not None
            return _row_to_fact(closed)

    def retract_fact(
        self,
        *,
        uid: str,
        reason: str = "",
        trust_tier: TrustTier = TrustTier.USER_DIRECT,
        transport: Transport = Transport.CLI,
    ) -> FactRecord:
        enforce_write_policy(trust_tier, transport, (reason,))
        now = utc_now()
        with self._write_tx() as conn:
            row = conn.execute("SELECT * FROM facts WHERE uid = ?", (uid,)).fetchone()
            if row is None:
                raise NotFoundError(f"Fact not found: {uid}")
            conn.execute(
                "UPDATE facts SET status = ?, superseded_at = ? WHERE id = ?",
                (FactStatus.RETRACTED.value, now, int(row["id"])),
            )
            self._append_audit(
                conn,
                recorded_at=now,
                action="retract_fact",
                transport=transport,
                target_uid=uid,
                payload={"reason": reason.strip()[:200]},
            )
            updated = conn.execute("SELECT * FROM facts WHERE id = ?", (int(row["id"]),)).fetchone()
            assert updated is not None
            return _row_to_fact(updated)

    def get_fact(self, uid: str) -> FactRecord | None:
        conn = self._require_conn()
        row = conn.execute("SELECT * FROM facts WHERE uid = ?", (uid,)).fetchone()
        return _row_to_fact(row) if row is not None else None

    def query_facts_bitemporal(
        self,
        *,
        as_of_recorded: str | None = None,
        as_of_valid: str | None = None,
        scope: str | None = None,
        limit: int = 50,
    ) -> list[FactRecord]:
        """Return facts visible at (T_r, T_v) on both transaction and valid axes."""
        conn = self._require_conn()
        now = utc_now()
        t_r = normalize_utc(as_of_recorded) if as_of_recorded is not None else now
        t_v = normalize_utc(as_of_valid) if as_of_valid is not None else now
        if scope:
            rows = conn.execute(
                """
                SELECT * FROM facts
                WHERE recorded_at <= ?
                  AND (superseded_at IS NULL OR superseded_at > ?)
                  AND valid_from <= ?
                  AND (valid_to IS NULL OR valid_to > ?)
                  AND scope = ?
                ORDER BY valid_from DESC, id DESC
                LIMIT ?
                """,
                (t_r, t_r, t_v, t_v, scope, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM facts
                WHERE recorded_at <= ?
                  AND (superseded_at IS NULL OR superseded_at > ?)
                  AND valid_from <= ?
                  AND (valid_to IS NULL OR valid_to > ?)
                ORDER BY valid_from DESC, id DESC
                LIMIT ?
                """,
                (t_r, t_r, t_v, t_v, int(limit)),
            ).fetchall()
        return [_row_to_fact(r) for r in rows]

    def search_facts_fts(
        self,
        query: str,
        *,
        as_of_recorded: str | None = None,
        as_of_valid: str | None = None,
        scope: str | None = None,
        limit: int = 30,
    ) -> list[tuple[FactRecord, float]]:
        """Search facts with SQLite FTS5 BM25 filtered strictly on bi-temporal axes."""
        conn = self._require_conn()
        fts_query = escape_fts5_query(query)
        if not fts_query:
            return []
        now = utc_now()
        t_r = normalize_utc(as_of_recorded) if as_of_recorded is not None else now
        t_v = normalize_utc(as_of_valid) if as_of_valid is not None else now
        if scope:
            rows = conn.execute(
                """
                SELECT f.*, bm25(facts_fts) AS raw_bm25
                FROM facts_fts
                JOIN facts f ON f.id = facts_fts.rowid
                WHERE facts_fts MATCH ?
                  AND f.recorded_at <= ?
                  AND (f.superseded_at IS NULL OR f.superseded_at > ?)
                  AND f.valid_from <= ?
                  AND (f.valid_to IS NULL OR f.valid_to > ?)
                  AND f.scope = ?
                ORDER BY raw_bm25 ASC, f.id DESC
                LIMIT ?
                """,
                (fts_query, t_r, t_r, t_v, t_v, scope, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT f.*, bm25(facts_fts) AS raw_bm25
                FROM facts_fts
                JOIN facts f ON f.id = facts_fts.rowid
                WHERE facts_fts MATCH ?
                  AND f.recorded_at <= ?
                  AND (f.superseded_at IS NULL OR f.superseded_at > ?)
                  AND f.valid_from <= ?
                  AND (f.valid_to IS NULL OR f.valid_to > ?)
                ORDER BY raw_bm25 ASC, f.id DESC
                LIMIT ?
                """,
                (fts_query, t_r, t_r, t_v, t_v, int(limit)),
            ).fetchall()
        return [(_row_to_fact(r), float(r["raw_bm25"])) for r in rows]

    def search_fact_words(
        self,
        stems: Sequence[str],
        *,
        as_of_recorded: str | None = None,
        as_of_valid: str | None = None,
        scope: str | None = None,
        limit: int = 300,
    ) -> list[FactRecord]:
        """Facts containing a word that starts with any stem, best BM25 first."""
        match = _prefix_query(stems)
        if not match:
            return []
        now = utc_now()
        t_r = normalize_utc(as_of_recorded) if as_of_recorded is not None else now
        t_v = normalize_utc(as_of_valid) if as_of_valid is not None else now
        try:
            rows = self._require_conn().execute(
                """
                SELECT f.*
                FROM facts_words
                JOIN facts f ON f.id = facts_words.rowid
                WHERE facts_words MATCH ?
                  AND f.recorded_at <= ?
                  AND (f.superseded_at IS NULL OR f.superseded_at > ?)
                  AND f.valid_from <= ?
                  AND (f.valid_to IS NULL OR f.valid_to > ?)
                  AND (? IS NULL OR f.scope = ?)
                ORDER BY bm25(facts_words) ASC, f.id DESC
                LIMIT ?
                """,
                (match, t_r, t_r, t_v, t_v, scope or None, scope, int(limit)),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                raise
            # Read-only access to a database written before the word index existed.
            return self.query_facts_bitemporal(
                as_of_recorded=as_of_recorded, as_of_valid=as_of_valid, scope=scope, limit=2000
            )
        return [_row_to_fact(r) for r in rows]

    def search_vaccine_words(
        self, stems: Sequence[str], *, limit: int = 300
    ) -> list[VaccineRecord]:
        """Active vaccines containing a word that starts with any stem, best BM25 first."""
        match = _prefix_query(stems)
        if not match:
            return []
        try:
            rows = self._require_conn().execute(
                """
                SELECT v.*
                FROM vaccines_words
                JOIN vaccines v ON v.id = vaccines_words.rowid
                WHERE vaccines_words MATCH ? AND v.status = 'active'
                ORDER BY bm25(vaccines_words) ASC, v.id DESC
                LIMIT ?
                """,
                (match, int(limit)),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                raise
            return self.list_active_vaccines()
        return [_row_to_vaccine(r) for r in rows]

    def list_active_vaccines(self) -> list[VaccineRecord]:
        return self.list_vaccines(status=VaccineStatus.ACTIVE)

    def list_all_facts(self) -> list[FactRecord]:
        """Every stored fact version, including superseded ones (needed for time travel)."""
        rows = self._require_conn().execute("SELECT * FROM facts ORDER BY id").fetchall()
        return [_row_to_fact(r) for r in rows]

    def count_memories(self) -> int:
        """Approximate corpus size used to smooth word rarity."""
        row = self._require_conn().execute(
            "SELECT (SELECT COUNT(*) FROM facts) + (SELECT COUNT(*) FROM vaccines)"
        ).fetchone()
        return int(row[0])

    def load_embeddings(self, model: str) -> list[tuple[str, bytes]]:
        try:
            rows = self._require_conn().execute(
                "SELECT digest, vec FROM embeddings WHERE model = ?", (model,)
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                raise
            return []
        return [(str(r[0]), bytes(r[1])) for r in rows]

    def save_embeddings(self, model: str, vectors: dict[str, bytes]) -> None:
        """Cache derived vectors. They are rebuildable, so they are not audit-logged."""
        with self._write_tx() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO embeddings(model, digest, vec) VALUES (?, ?, ?)",
                [(model, digest, blob) for digest, blob in vectors.items()],
            )

    def prune_embeddings(self, model: str, keep: set[str]) -> int:
        """Delete vectors of other models and of texts that no longer exist."""
        with self._write_tx() as conn:
            stale = [
                (str(m), str(d))
                for m, d in conn.execute("SELECT model, digest FROM embeddings").fetchall()
                if m != model or d not in keep
            ]
            conn.executemany("DELETE FROM embeddings WHERE model = ? AND digest = ?", stale)
        return len(stale)

    def get_neighbors(
        self,
        fact_id: int,
        *,
        as_of_recorded: str | None = None,
        as_of_valid: str | None = None,
        limit: int = 2,
    ) -> list[tuple[FactRecord, EdgeRelation]]:
        """Return active 1-hop semantic graph neighbors (depends_on / relates_to)."""
        conn = self._require_conn()
        now = utc_now()
        t_r = normalize_utc(as_of_recorded) if as_of_recorded is not None else now
        t_v = normalize_utc(as_of_valid) if as_of_valid is not None else now
        rows = conn.execute(
            """
            SELECT f.*, e.relation AS rel
            FROM edges e
            JOIN facts f ON f.id = CASE WHEN e.src_id = ? THEN e.dst_id ELSE e.src_id END
            WHERE (e.src_id = ? OR e.dst_id = ?)
              AND e.relation IN ('depends_on', 'relates_to')
              AND f.recorded_at <= ?
              AND (f.superseded_at IS NULL OR f.superseded_at > ?)
              AND f.valid_from <= ?
              AND (f.valid_to IS NULL OR f.valid_to > ?)
            ORDER BY f.id DESC
            LIMIT ?
            """,
            (fact_id, fact_id, fact_id, t_r, t_r, t_v, t_v, int(limit)),
        ).fetchall()
        return [(_row_to_fact(r), EdgeRelation(str(r["rel"]))) for r in rows]

    def get_edges(self, fact_uid: str) -> list[EdgeRecord]:
        conn = self._require_conn()
        row = conn.execute("SELECT id FROM facts WHERE uid = ?", (fact_uid,)).fetchone()
        if row is None:
            return []
        fid = int(row["id"])
        rows = conn.execute(
            "SELECT * FROM edges WHERE src_id = ? OR dst_id = ? ORDER BY id ASC",
            (fid, fid),
        ).fetchall()
        return [_row_to_edge(r) for r in rows]

    def attach_anchor(
        self,
        *,
        fact_id: int,
        rel_path: str,
        line_start: int | None,
        line_end: int | None,
        sha256: str,
        newline_mode: str = "lf",
        byte_size: int = 0,
        transport: Transport = Transport.CLI,
    ) -> AnchorRecord:
        now = utc_now()
        with self._write_tx() as conn:
            fact = conn.execute("SELECT uid FROM facts WHERE id = ?", (fact_id,)).fetchone()
            if fact is None:
                raise NotFoundError(f"Fact id not found: {fact_id}")
            cur = conn.execute(
                """
                INSERT INTO anchors(
                    fact_id, rel_path, line_start, line_end,
                    sha256, newline_mode, byte_size, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (fact_id, rel_path, line_start, line_end, sha256, newline_mode, byte_size, now),
            )
            anchor_id = int(cur.lastrowid)
            self._append_audit(
                conn,
                recorded_at=now,
                action="attach_anchor",
                transport=transport,
                target_uid=str(fact["uid"]),
                payload={
                    "line_end": line_end,
                    "line_start": line_start,
                    "rel_path": rel_path,
                    "sha256": sha256,
                },
            )
            row = conn.execute("SELECT * FROM anchors WHERE id = ?", (anchor_id,)).fetchone()
            assert row is not None
            return _row_to_anchor(row)

    def get_anchors_for_fact(self, fact_id: int) -> list[AnchorRecord]:
        conn = self._require_conn()
        rows = conn.execute(
            "SELECT * FROM anchors WHERE fact_id = ? ORDER BY id ASC", (fact_id,)
        ).fetchall()
        return [_row_to_anchor(r) for r in rows]

    def list_all_anchors(self) -> list[AnchorRecord]:
        conn = self._require_conn()
        rows = conn.execute("SELECT * FROM anchors ORDER BY id ASC").fetchall()
        return [_row_to_anchor(r) for r in rows]

    def record_audit_event(
        self,
        *,
        action: str,
        transport: Transport,
        target_uid: str = "",
        payload: dict[str, Any] | None = None,
    ) -> None:
        if self.read_only:
            return
        now = utc_now()
        with self._write_tx() as conn:
            self._append_audit(
                conn,
                recorded_at=now,
                action=action,
                transport=transport,
                target_uid=target_uid,
                payload=payload or {},
            )

    def verify_audit_chain(self) -> tuple[bool, list[str]]:
        """Verify the complete SHA-256 hash chain over audit_log."""
        conn = self._require_conn()
        rows = conn.execute("SELECT * FROM audit_log ORDER BY id ASC").fetchall()
        expected_prev = GENESIS_HASH
        errors: list[str] = []
        for row in rows:
            entry_id = int(row["id"])
            prev_hash = str(row["prev_hash"])
            if prev_hash != expected_prev:
                errors.append(f"audit_log id={entry_id}: prev_hash mismatch")
            computed = compute_audit_hash(
                entry_id=entry_id,
                prev_hash=prev_hash,
                recorded_at=str(row["recorded_at"]),
                action=str(row["action"]),
                transport=str(row["transport"]),
                target_uid=str(row["target_uid"]),
                payload_json=str(row["payload_json"]),
            )
            if str(row["entry_hash"]) != computed:
                errors.append(f"audit_log id={entry_id}: entry_hash mismatch")
            expected_prev = str(row["entry_hash"])
        return (len(errors) == 0), errors

    def integrity_audit(self) -> dict[str, Any]:
        """Run full database, FTS5, and audit-chain integrity diagnostics."""
        conn = self._require_conn()
        fts_errors = run_fts_integrity_check(conn)
        chain_ok, chain_errors = self.verify_audit_chain()
        counts = {
            "facts_total": int(conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]),
            "facts_current_active": int(
                conn.execute(
                    "SELECT COUNT(*) FROM facts WHERE superseded_at IS NULL AND status = 'active'"
                ).fetchone()[0]
            ),
            "edges": int(conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]),
            "anchors": int(conn.execute("SELECT COUNT(*) FROM anchors").fetchone()[0]),
            "vaccines_active": int(
                conn.execute(
                    "SELECT COUNT(*) FROM vaccines WHERE status = 'active'"
                ).fetchone()[0]
            ),
            "vaccines_pending": int(
                conn.execute(
                    "SELECT COUNT(*) FROM vaccines WHERE status = 'pending_review'"
                ).fetchone()[0]
            ),
            "audit_entries": int(conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]),
        }
        all_errors = [*fts_errors, *chain_errors]
        return {
            "ok": len(all_errors) == 0,
            "chain_ok": chain_ok,
            "errors": all_errors,
            "counts": counts,
        }

    def list_vaccines(self, status: VaccineStatus | None = None) -> list[VaccineRecord]:
        conn = self._require_conn()
        if status is not None:
            rows = conn.execute(
                "SELECT * FROM vaccines WHERE status = ? ORDER BY id DESC",
                (status.value,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM vaccines ORDER BY id DESC").fetchall()
        return [_row_to_vaccine(r) for r in rows]

    def get_vaccine(self, uid: str) -> VaccineRecord | None:
        conn = self._require_conn()
        row = conn.execute("SELECT * FROM vaccines WHERE uid = ?", (uid,)).fetchone()
        return _row_to_vaccine(row) if row is not None else None
