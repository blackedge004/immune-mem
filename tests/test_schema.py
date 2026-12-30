"""Tests for SQLite WAL schema, external-content FTS5, and VACUUM safety."""

from __future__ import annotations

from pathlib import Path

from immune_mem.schema import (
    initialize_schema,
    open_readonly_connection,
    open_writer_connection,
    run_fts_integrity_check,
)


def test_wal_mode_and_vacuum_keeps_fts5_intact(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    conn = open_writer_connection(db_path)
    try:
        initialize_schema(conn)
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

        for idx in range(10):
            conn.execute(
                """
                INSERT INTO facts(
                    uid, scope, key, value, kind, trust_tier, status,
                    valid_from, valid_to, recorded_at, superseded_at,
                    source, tags, metadata_json
                ) VALUES (?, 'app', ?, ?, 'fact', 'user_direct', 'active',
                          '2026-01-01T00:00:00.000000Z', NULL,
                          '2026-01-01T00:00:00.000000Z', NULL,
                          'src/config.py', 'cfg', '{}')
                """,
                (f"f_{idx}", f"timeout_ms_{idx}", f"retry_backoff.ms={idx}"),
            )

        # Delete a row to create gaps before VACUUM.
        conn.execute("DELETE FROM facts WHERE uid = 'f_2'")
        conn.execute("VACUUM")
        assert run_fts_integrity_check(conn) == []

        # Verify identifier tokens with '.', '_', '-' are searchable.
        hits = conn.execute(
            """
            SELECT f.uid FROM facts_fts
            JOIN facts f ON f.id = facts_fts.rowid
            WHERE facts_fts MATCH '"retry_backoff.ms"'
            """
        ).fetchall()
        assert len(hits) == 9
    finally:
        conn.close()


def test_readonly_open_never_creates_empty_db(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.db"
    conn = open_readonly_connection(missing)
    assert conn is None
    assert not missing.exists()
