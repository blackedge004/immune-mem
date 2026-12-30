"""Retrieval-quality benchmark: does recall find the right memory, and stay silent otherwise?

    python benchmarks/bench_retrieval.py                     # held-out test set, no model
    python benchmarks/bench_retrieval.py --split dev --failures
    python benchmarks/bench_retrieval.py --model ./models/arctic

Data: ``data/corpus.json`` (160 facts + 40 vaccines, fictional) and 200 questions per split in
English, Spanish and mixed chat language; 70 of each 200 have no answer in the corpus.
``test.jsonl`` was written without access to ``dev.jsonl`` or to the source code, and weights are
fitted on ``dev.jsonl`` only.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from immune_mem.ranker import compute_recency_score, recall  # noqa: E402
from immune_mem.store import ImmuneStore  # noqa: E402
from immune_mem.vaccines import add_vaccine, match_vaccines  # noqa: E402

BUDGET = 400
TOP_K = 4


def load_split(name: str) -> list[dict]:
    text = (HERE / "data" / f"{name}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def build_store(path: Path) -> ImmuneStore:
    corpus = json.loads((HERE / "data" / "corpus.json").read_text(encoding="utf-8"))
    store = ImmuneStore(path)
    for f in corpus["facts"]:
        store.add_fact(scope=f["scope"], key=f["key"], value=f["value"], uid=f["id"])
    for v in corpus["vaccines"]:
        add_vaccine(
            store,
            symptom=v["symptom"],
            root_cause=v["root_cause"],
            verified_fix=v["fix"],
            uid=v["id"],
        )
    return store


def keyword_baseline(store: ImmuneStore, query: str) -> list[str]:
    """ImmuneMem 0.1 ranking: OR-ed BM25 + trust + recency, vaccines first, no abstention."""
    now = datetime.now(timezone.utc)

    def normalize_bm25(raw: float) -> float:
        return max(0.0, -raw) / (1.0 + max(0.0, -raw))

    scored = [
        (
            0.55 * normalize_bm25(raw)
            + 0.25 * fact.trust_tier.weight
            + 0.20 * compute_recency_score(fact, now_dt=now),
            fact.uid,
        )
        for fact, raw in store.search_facts_fts(query, limit=20)
    ]
    vaccines = [m.vaccine.uid for m in match_vaccines(store, query, limit=4)]
    return vaccines + [uid for _, uid in sorted(scored, key=lambda x: (-x[0], x[1]))[:10]]


def evaluate(
    cases: list[dict], search: Callable[[str], list[str]], *, show_failures: bool = False
) -> dict:
    rows = []
    for case in cases:
        t0 = time.perf_counter()
        got = search(case["query"])
        ms = (time.perf_counter() - t0) * 1000.0
        gold = set(case["gold"])
        rows.append(
            {
                "lang": case["lang"],
                "answerable": bool(gold),
                "top1": bool(got[:1]) and got[0] in gold,
                "topk": bool(gold & set(got[:TOP_K])),
                "silent": not got,
                "returned": len(got),
                "noise": sum(1 for g in got if g not in gold and g not in case["related"]),
                "ms": ms,
            }
        )
        if show_failures and (got[:1] != case["gold"][:1]):
            print(f"  {case['id']} {case['query'][:90]!r} want={case['gold']} got={got[:4]}")

    def rate(key: str, subset: list[dict]) -> float:
        return round(100.0 * sum(r[key] for r in subset) / max(1, len(subset)), 1)

    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    return {
        "hit@1": rate("top1", yes),
        f"hit@{TOP_K}": rate("topk", yes),
        "silence": rate("silent", no),
        "noise_per_query": round(statistics.mean(r["noise"] for r in rows), 2),
        "hit@1_by_lang": {
            lang: rate("top1", [r for r in yes if r["lang"] == lang])
            for lang in ("en", "es", "mix")
        },
        "p50_ms": round(statistics.median(r["ms"] for r in rows), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", choices=("dev", "dev_hard", "test"), default="test")
    ap.add_argument("--model", help="Local folder with tokenizer.json and one .onnx file.")
    ap.add_argument("--failures", action="store_true")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cases = load_split(args.split)
    with tempfile.TemporaryDirectory(prefix="immunemem_eval_") as tmp:
        with build_store(Path(tmp) / "eval.db") as store:

            def with_recall(query: str, embedder=None) -> list[str]:  # noqa: ANN001
                res = recall(store, query, budget_tokens=BUDGET, embedder=embedder)
                hits = [(f.relevance, f.fact.uid) for f in res.facts]
                hits += [(v.relevance, v.vaccine.uid) for v in res.vaccines]
                return [uid for _, uid in sorted(hits, key=lambda h: (-h[0], h[1]))]

            engines: dict[str, Callable[[str], list[str]]] = {
                "keyword baseline (v0.1)": lambda q: keyword_baseline(store, q),
                "recall, no model": with_recall,
            }
            if args.model:
                from immune_mem.retrieval import index_embeddings
                from immune_mem.semantic import OnnxEmbedder

                embedder = OnnxEmbedder(args.model)
                index_embeddings(store, embedder)
                engines["recall + local model"] = lambda q: with_recall(q, embedder)
            for name, search in engines.items():
                if args.failures:
                    print(name)
                result = evaluate(cases, search, show_failures=args.failures)
                print(f"{name}: {json.dumps(result)}")


if __name__ == "__main__":
    main()
