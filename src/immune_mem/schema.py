"""SQLite WAL + external-content FTS5 schema and connection factories."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = "1"

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS facts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        uid TEXT NOT NULL UNIQUE,
        scope TEXT NOT NULL DEFAULT 'global',
        key TEXT NOT NULL DEFAULT '',
        value TEXT NOT NULL DEFAULT '',
        kind TEXT NOT NULL DEFAULT 'fact',
        trust_tier TEXT NOT NULL DEFAULT 'local_file',
        status TEXT NOT NULL DEFAULT 'active',
        valid_from TEXT NOT NULL,
        valid_to TEXT,
        recorded_at TEXT NOT NULL,
        superseded_at TEXT,
        source TEXT NOT NULL DEFAULT '',
        tags TEXT NOT NULL DEFAULT '',
        metadata_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_facts_scope_key_tx
        ON facts(scope, key, superseded_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_facts_valid_window
        ON facts(valid_from, valid_to)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_facts_status
        ON facts(status, superseded_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS edges (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        src_id INTEGER NOT NULL,
        dst_id INTEGER NOT NULL,
        relation TEXT NOT NULL,
        recorded_at TEXT NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        FOREIGN KEY (src_id) REFERENCES facts(id) ON DELETE CASCADE,
        FOREIGN KEY (dst_id) REFERENCES facts(id) ON DELETE CASCADE,
        UNIQUE (src_id, dst_id, relation)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_edges_src_rel
        ON edges(src_id, relation)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_edges_dst_rel
        ON edges(dst_id, relation)
    """,
    """
    CREATE TABLE IF NOT EXISTS anchors (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fact_id INTEGER NOT NULL,
        rel_path TEXT NOT NULL,
        line_start INTEGER,
        line_end INTEGER,
        sha256 TEXT NOT NULL,
        newline_mode TEXT NOT NULL DEFAULT 'lf',
        byte_size INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        FOREIGN KEY (fact_id) REFERENCES facts(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_anchors_fact_id
        ON anchors(fact_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS vaccines (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        uid TEXT NOT NULL UNIQUE,
        symptom TEXT NOT NULL DEFAULT '',
        root_cause TEXT NOT NULL DEFAULT '',
        verified_fix TEXT NOT NULL DEFAULT '',
        triggers_json TEXT NOT NULL DEFAULT '[]',
        tool_filter TEXT NOT NULL DEFAULT '',
        scope TEXT NOT NULL DEFAULT 'global',
        trust_tier TEXT NOT NULL DEFAULT 'local_file',
        status TEXT NOT NULL DEFAULT 'active',
        hit_count INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_vaccines_status
        ON vaccines(status, scope)
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prev_hash TEXT NOT NULL,
        entry_hash TEXT NOT NULL,
        recorded_at TEXT NOT NULL,
        action TEXT NOT NULL,
        transport TEXT NOT NULL,
        target_uid TEXT NOT NULL DEFAULT '',
        payload_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
        scope,
        key,
        value,
        tags,
        source,
        content='facts',
        content_rowid='id',
        tokenize="unicode61 tokenchars '._-'"
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
        INSERT INTO facts_fts(rowid, scope, key, value, tags, source)
        VALUES (new.id, new.scope, new.key, new.value, new.tags, new.source);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
        INSERT INTO facts_fts(facts_fts, rowid, scope, key, value, tags, source)
        VALUES ('delete', old.id, old.scope, old.key, old.value, old.tags, old.source);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS facts_au
    AFTER UPDATE OF scope, key, value, tags, source ON facts BEGIN
        INSERT INTO facts_fts(facts_fts, rowid, scope, key, value, tags, source)
        VALUES ('delete', old.id, old.scope, old.key, old.value, old.tags, old.source);
        INSERT INTO facts_fts(rowid, scope, key, value, tags, source)
        VALUES (new.id, new.scope, new.key, new.value, new.tags, new.source);
    END
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS vaccines_fts USING fts5(
        symptom,
        root_cause,
        verified_fix,
        triggers_json,
        scope,
        content='vaccines',
        content_rowid='id',
        tokenize="unicode61 tokenchars '._-'"
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS vaccines_ai AFTER INSERT ON vaccines BEGIN
        INSERT INTO vaccines_fts(rowid, symptom, root_cause, verified_fix, triggers_json, scope)
        VALUES (
            new.id, new.symptom, new.root_cause, new.verified_fix, new.triggers_json, new.scope
        );
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS vaccines_ad AFTER DELETE ON vaccines BEGIN
        INSERT INTO vaccines_fts(
            vaccines_fts, rowid, symptom, root_cause, verified_fix, triggers_json, scope
        )
        VALUES (
            'delete', old.id, old.symptom, old.root_cause,
            old.verified_fix, old.triggers_json, old.scope
        );
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS vaccines_au
    AFTER UPDATE OF symptom, root_cause, verified_fix, triggers_json, scope ON vaccines BEGIN
        INSERT INTO vaccines_fts(
            vaccines_fts, rowid, symptom, root_cause, verified_fix, triggers_json, scope
        )
        VALUES (
            'delete', old.id, old.symptom, old.root_cause,
            old.verified_fix, old.triggers_json, old.scope
        );
        INSERT INTO vaccines_fts(rowid, symptom, root_cause, verified_fix, triggers_json, scope)
        VALUES (
            new.id, new.symptom, new.root_cause, new.verified_fix, new.triggers_json, new.scope
        );
    END
    """,
)


# Word-level FTS5 twins used for candidate retrieval: identifiers such as ``dog_profile`` split into
# words and accents are folded, so bilingual stems can be matched as prefix queries.
_WORD_INDEXES: dict[str, tuple[str, tuple[str, ...]]] = {
    "facts_words": ("facts", ("scope", "key", "value", "tags")),
    "vaccines_words": (
        "vaccines",
        ("symptom", "root_cause", "verified_fix", "triggers_json", "scope"),
    ),
}

EMBEDDINGS_DDL = """
    CREATE TABLE IF NOT EXISTS embeddings (
        model TEXT NOT NULL,
        digest TEXT NOT NULL,
        vec BLOB NOT NULL,
        PRIMARY KEY (model, digest)
    ) WITHOUT ROWID
"""


def _create_word_index(conn: sqlite3.Connection, name: str) -> None:
    """Create one word index with its sync triggers, backfilling databases that predate it."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    if exists:
        return
    source, columns = _WORD_INDEXES[name]
    cols = ", ".join(columns)
    new = ", ".join(f"new.{c}" for c in columns)
    old = ", ".join(f"old.{c}" for c in columns)
    # Identifiers below come from the constant table above, never from user input.
    add_row = f"INSERT INTO {name}(rowid, {cols}) VALUES (new.id, {new});"  # noqa: S608  # nosec B608
    del_row = (
        f"INSERT INTO {name}({name}, rowid, {cols}) "  # noqa: S608  # nosec B608
        f"VALUES ('delete', old.id, {old});"
    )
    conn.execute(
        f"CREATE VIRTUAL TABLE {name} USING fts5({cols}, content='{source}', "
        f"content_rowid='id', tokenize=\"unicode61 remove_diacritics 2\")"
    )
    conn.execute(f"CREATE TRIGGER {name}_ai AFTER INSERT ON {source} BEGIN {add_row} END")
    conn.execute(f"CREATE TRIGGER {name}_ad AFTER DELETE ON {source} BEGIN {del_row} END")
    conn.execute(
        f"CREATE TRIGGER {name}_au AFTER UPDATE OF {cols} ON {source} "
        f"BEGIN {del_row} {add_row} END"
    )
    conn.execute(f"INSERT INTO {name}({name}) VALUES ('rebuild')")  # noqa: S608  # nosec B608


def _sqlite_uri_escape(path: Path) -> str:
    """Escape a local filesystem path for SQLite URI syntax without urllib."""
    posix = path.resolve().as_posix()
    return posix.replace("%", "%25").replace("?", "%3f").replace("#", "%23")


def open_writer_connection(db_path: Path, busy_timeout_ms: int = 5000) -> sqlite3.Connection:
    """Open a WAL read/write connection with explicit transaction control."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(db_path),
        isolation_level=None,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def open_readonly_connection(
    db_path: Path,
    busy_timeout_ms: int = 1000,
) -> sqlite3.Connection | None:
    """Open a read-only connection suitable for hot-path WAL hooks.

    Never creates an empty database file when ``db_path`` does not exist.
    Uses ``mode=rw`` + ``PRAGMA query_only = ON`` first so WAL readers remain
    safe after a clean writer shutdown removes ``-shm``, falling back to
    ``mode=ro`` only on truly read-only filesystems.
    """
    if not db_path.is_file():
        return None
    escaped = _sqlite_uri_escape(db_path)
    rw_uri = f"file:{escaped}?mode=rw"
    ro_uri = f"file:{escaped}?mode=ro"
    try:
        conn = sqlite3.connect(
            rw_uri,
            uri=True,
            isolation_level=None,
            check_same_thread=False,
        )
    except sqlite3.OperationalError:
        conn = sqlite3.connect(
            ro_uri,
            uri=True,
            isolation_level=None,
            check_same_thread=False,
        )
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA query_only = ON")
    return conn


def initialize_schema(conn: sqlite3.Connection) -> None:
    """Apply idempotent DDL statements inside an immediate transaction."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        for stmt in SCHEMA_STATEMENTS:
            conn.execute(stmt)
        for name in _WORD_INDEXES:
            _create_word_index(conn, name)
        conn.execute(EMBEDDINGS_DDL)
        conn.execute(
            "INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)",
            ("schema_version", SCHEMA_VERSION),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def run_fts_integrity_check(conn: sqlite3.Connection) -> list[str]:
    """Check SQLite quick_check and FTS5 external-content integrity."""
    errors: list[str] = []
    rows = conn.execute("PRAGMA quick_check").fetchall()
    for row in rows:
        val = str(row[0])
        if val.lower() != "ok":
            errors.append(f"quick_check: {val}")
    for check_sql, label in (
        ("INSERT INTO facts_fts(facts_fts) VALUES('integrity-check')", "facts_fts"),
        ("INSERT INTO vaccines_fts(vaccines_fts) VALUES('integrity-check')", "vaccines_fts"),
        ("INSERT INTO facts_words(facts_words) VALUES('integrity-check')", "facts_words"),
        ("INSERT INTO vaccines_words(vaccines_words) VALUES('integrity-check')", "vaccines_words"),
    ):
        try:
            conn.execute(check_sql)
        except sqlite3.DatabaseError as exc:
            errors.append(f"{label} integrity-check failed: {exc}")
    return errors
