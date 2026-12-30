"""When a fact is saved under a new key, do we point at the old fact it makes outdated?

    python benchmarks/bench_updates.py
    python benchmarks/bench_updates.py --model ./models/arctic

``data/updates.jsonl`` holds 50 new facts for the fictional corpus: 30 update an existing fact
(half of them in the other language or in other words) and 20 are unrelated. The two thresholds in
``immune_mem.retrieval`` were chosen on this same file, so read the result as a fit, not as a
held-out score.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from pathlib import Path

from bench_retrieval import HERE, build_store

from immune_mem.retrieval import index_embeddings, similar_facts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", help="Local folder with tokenizer.json and one .onnx file.")
    args = ap.parse_args()
    lines = (HERE / "data" / "updates.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines]
    embedder = None
    if args.model:
        from immune_mem.semantic import OnnxEmbedder

        embedder = OnnxEmbedder(args.model)
    found, flagged, shown = [], [], []
    with tempfile.TemporaryDirectory(prefix="immunemem_upd_") as tmp:
        with build_store(Path(tmp) / "upd.db") as store:
            if embedder is not None:
                index_embeddings(store, embedder)
            for case in cases:
                fact = store.add_fact(scope=case["scope"], key=case["key"], value=case["value"])
                uids = [f.uid for f in similar_facts(store, fact, embedder=embedder)]
                store.retract_fact(uid=fact.uid)
                shown.append(len(uids))
                if case["updates"]:
                    found.append(case["updates"] in uids)
                else:
                    flagged.append(bool(uids))
    print(f"outdated fact pointed out: {sum(found)}/{len(found)}")
    print(f"unrelated facts with a needless hint: {sum(flagged)}/{len(flagged)}")
    print(f"hints per saved fact: {statistics.mean(shown):.2f}")


if __name__ == "__main__":
    main()
