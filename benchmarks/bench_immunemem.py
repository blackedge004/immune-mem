"""Reproducible benchmark suite for ImmuneMem (warm in-process vs cold CLI start)."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from immune_mem.anchors import compute_anchor  # noqa: E402
from immune_mem.models import AnchorSpec, EdgeRelation, FactKind, TrustTier  # noqa: E402
from immune_mem.ranker import recall  # noqa: E402
from immune_mem.store import ImmuneStore  # noqa: E402
from immune_mem.vaccines import add_vaccine  # noqa: E402


def _pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def run_benchmark() -> dict:
    with tempfile.TemporaryDirectory(prefix="immunemem_bench_") as tmp:
        root = Path(tmp)
        db = root / "bench.db"

        # Seed 50 anchored files.
        files: list[str] = []
        for i in range(50):
            rel = f"mod_{i:02d}.py"
            (root / rel).write_text(f"SERVICE_PORT_{i} = {8000 + i}\n", encoding="utf-8")
            files.append(rel)

        with ImmuneStore(db) as store:
            fact_uids: list[str] = []
            for i in range(500):
                links = ()
                if i >= 10 and i % 5 == 0:
                    links = ((EdgeRelation.RELATES_TO, fact_uids[i - 5]),)
                fact = store.add_fact(
                    scope=f"svc_{i % 10}",
                    key=f"setting_{i}",
                    value=(
                        f"Service {i % 10} configuration parameter {i} uses "
                        f"timeout {30 + (i % 60)}s and WAL journal mode"
                    ),
                    kind=FactKind.FACT if i % 4 else FactKind.DECISION,
                    trust_tier=TrustTier.VERIFIED_EXECUTION if i % 2 else TrustTier.USER_DIRECT,
                    links=links,
                )
                fact_uids.append(fact.uid)
                if i < 50:
                    rel_p, ls, le, sha, bsize = compute_anchor(
                        AnchorSpec(path=files[i]), [root]
                    )
                    store.attach_anchor(
                        fact_id=fact.id,
                        rel_path=rel_p,
                        line_start=ls,
                        line_end=le,
                        sha256=sha,
                        byte_size=bsize,
                    )

            for i in range(50):
                add_vaccine(
                    store,
                    symptom=f"Error code E{100 + i} during service {i % 10} startup",
                    root_cause=f"Misconfigured flag opt_{i} under load",
                    verified_fix=f"Set opt_{i}=safe and retry with backoff",
                    triggers=(f"e{100 + i}", f"opt_{i}*"),
                )

        # Warm in-process recall + live SHA-256 disk anchor check (100 iterations).
        warm_ms: list[float] = []
        with ImmuneStore(db, read_only=True) as ro_store:
            # Warm cache once.
            recall(ro_store, "service 1 setting WAL E105", allowed_roots=[root], budget_tokens=400)
            for i in range(100):
                t0 = time.perf_counter()
                recall(
                    ro_store,
                    f"service {i % 10} configuration WAL E{100 + (i % 50)}",
                    allowed_roots=[root],
                    budget_tokens=400,
                )
                warm_ms.append((time.perf_counter() - t0) * 1000.0)

        # Cold-start subprocess hook latency (15 iterations).
        cold_ms: list[float] = []
        sub_env = dict(os.environ)
        sub_env["PYTHONPATH"] = SRC_DIR + (
            os.pathsep + sub_env["PYTHONPATH"] if sub_env.get("PYTHONPATH") else ""
        )
        payload = json.dumps(
            {"hook_event_name": "UserPromptSubmit", "prompt": "service 2 WAL E102"}
        ).encode("utf-8")
        for _ in range(15):
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-m", "immune_mem", "--db", str(db), "--root", str(root), "hook"],
                input=payload,
                capture_output=True,
                check=False,
                env=sub_env,
            )
            assert proc.returncode == 0
            cold_ms.append((time.perf_counter() - t0) * 1000.0)

        return {
            "corpus": {"facts": 500, "vaccines": 50, "anchored_files": 50, "edges": 98},
            "warm_recall_ms": {
                "iters": len(warm_ms),
                "p50": _pct(warm_ms, 50),
                "p95": _pct(warm_ms, 95),
                "p99": _pct(warm_ms, 99),
                "mean": round(statistics.mean(warm_ms), 3),
            },
            "cold_hook_subprocess_ms": {
                "iters": len(cold_ms),
                "p50": _pct(cold_ms, 50),
                "p95": _pct(cold_ms, 95),
                "p99": _pct(cold_ms, 99),
                "mean": round(statistics.mean(cold_ms), 3),
            },
        }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
