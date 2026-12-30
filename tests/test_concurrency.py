"""Concurrent SQLite WAL reader/writer stress test."""

from __future__ import annotations

import threading
from pathlib import Path

from immune_mem.ranker import recall
from immune_mem.store import ImmuneStore


def test_concurrent_wal_readers_and_writers(tmp_path: Path) -> None:
    db = tmp_path / "concurrent.db"
    errors: list[BaseException] = []
    writes_completed = 0
    reads_completed = 0
    lock = threading.Lock()

    with ImmuneStore(db) as seed:
        seed.add_fact(scope="core", key="seed", value="Concurrent WAL test seed fact")

    def writer(worker_id: int) -> None:
        nonlocal writes_completed
        try:
            with ImmuneStore(db) as store:
                for i in range(25):
                    store.add_fact(
                        scope=f"w{worker_id}",
                        key=f"k{i}",
                        value=f"Concurrent writer {worker_id} item {i} WAL verified",
                    )
                    with lock:
                        writes_completed += 1
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def reader() -> None:
        nonlocal reads_completed
        try:
            with ImmuneStore(db, read_only=True) as store:
                for _ in range(40):
                    res = recall(store, "Concurrent WAL", budget_tokens=250)
                    assert res.estimated_tokens <= 250
                    with lock:
                        reads_completed += 1
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [
        threading.Thread(target=writer, args=(0,)),
        threading.Thread(target=writer, args=(1,)),
        threading.Thread(target=reader),
        threading.Thread(target=reader),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert not errors, f"Concurrency errors: {errors}"
    assert writes_completed == 50
    assert reads_completed == 80

    with ImmuneStore(db, read_only=False) as verify_store:
        report = verify_store.integrity_audit()
        assert report["ok"] is True
        assert report["counts"]["facts_total"] == 51
