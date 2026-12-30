"""Retrieval on the public LongMemEval-S benchmark (Wu et al., ICLR 2025; MIT licence).

    python benchmarks/bench_longmemeval.py path/to/longmemeval_s_cleaned.json
    python benchmarks/bench_longmemeval.py path/to/that.json --model models/arctic --every 5

Data: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (277 MB, not redistributed).

Protocol: every question gets a fresh database with only its own history (about 48 sessions).
Each message is one memory with a neutral key: the original session ids give the answer away.
Sessions are ranked by their best message. The 30 questions without an answer are left out, as is
usual for retrieval. Nothing is tuned here: these are the weights fitted on ``data/dev.jsonl``.

This measures *retrieval* only. It is not the question-answering accuracy that some projects quote.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from immune_mem.retrieval import find_candidates, index_embeddings, select_relevant  # noqa: E402
from immune_mem.security import strip_invisible  # noqa: E402
from immune_mem.store import ImmuneStore  # noqa: E402

CUTOFFS = (1, 3, 5, 10)


def rank_sessions(case: dict, folder: Path, embedder) -> tuple[list[int], int, float]:  # noqa: ANN001
    with ImmuneStore(folder / "case.db") as store:
        session_of: dict[str, int] = {}
        for s, session in enumerate(case["haystack_sessions"]):
            for t, message in enumerate(session):
                if strip_invisible(message["content"]).strip():
                    uid = f"s{s}t{t}"
                    session_of[uid] = s
                    store.add_fact(
                        scope="chat", key=f"s{s}.t{t}", value=message["content"], uid=uid
                    )
        if embedder is not None:
            index_embeddings(store, embedder)
        t0 = time.perf_counter()
        candidates, _, _ = find_candidates(store, case["question"], lang="en", embedder=embedder)
        ms = (time.perf_counter() - t0) * 1000.0
        ranked = list(dict.fromkeys(session_of[c.record.uid] for c in candidates))
        return ranked, len(select_relevant(candidates)), ms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--model", help="Local folder with tokenizer.json and one .onnx file.")
    ap.add_argument("--every", type=int, default=1, help="Use one of every N questions.")
    args = ap.parse_args()

    embedder = None
    if args.model:
        from immune_mem.semantic import OnnxEmbedder

        embedder = OnnxEmbedder(args.model)
    cases = [c for c in json.loads(args.data.read_text(encoding="utf-8"))
             if not c["question_id"].endswith("_abs")][:: args.every]

    rows = []
    for i, case in enumerate(cases, 1):
        with tempfile.TemporaryDirectory(prefix="immunemem_lme_") as tmp:
            ranked, shown, ms = rank_sessions(case, Path(tmp), embedder)
        gold = {
            i for i, sid in enumerate(case["haystack_session_ids"])
            if sid in case["answer_session_ids"]
        }
        first = next((r for r, s in enumerate(ranked, 1) if s in gold), None)
        row = {"type": case["question_type"], "mrr": 1 / first if first else 0.0, "ms": ms,
               "surfaced": shown > 0}
        for k in CUTOFFS:
            row[f"any@{k}"] = bool(gold & set(ranked[:k]))
            row[f"all@{k}"] = gold <= set(ranked[:k])
        rows.append(row)
        if i % 50 == 0:
            print(f"{i}/{len(cases)}", file=sys.stderr, flush=True)

    def report(name: str, subset: list[dict]) -> None:
        out = {"questions": len(subset)}
        for k in CUTOFFS:
            out[f"recall_any@{k}"] = round(100 * statistics.mean(r[f"any@{k}"] for r in subset), 1)
        out["recall_all@5"] = round(100 * statistics.mean(r["all@5"] for r in subset), 1)
        out["mrr"] = round(statistics.mean(r["mrr"] for r in subset), 3)
        out["p50_ms"] = round(statistics.median(r["ms"] for r in subset), 1)
        out["clears_threshold"] = round(100 * statistics.mean(r["surfaced"] for r in subset), 1)
        print(f"{name}: {json.dumps(out)}")

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    for name in sorted(by_type):
        report(name, by_type[name])
    report("ALL", rows)


if __name__ == "__main__":
    main()
