"""Fit the fusion weights of ``immune_mem.retrieval`` on both dev splits (needs numpy).

    python benchmarks/calibrate.py
    python benchmarks/calibrate.py --model ./models/arctic

Prints cross-validated scores and the constants to paste into ``CALIBRATION``. Never touches the
test split.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
from bench_retrieval import build_store, load_split

from immune_mem.retrieval import RELATIVE_CUTOFF, features, find_candidates, index_embeddings

FOLDS = 5
MAX_ROWS_PER_QUERY = 25


def fit(x: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """Weighted ridge logistic regression by Newton steps on standardized features."""
    mean, sd = x.mean(0), x.std(0) + 1e-9
    z = np.hstack([(x - mean) / sd, np.ones((len(x), 1))])
    beta = np.zeros(z.shape[1])
    ridge = np.diag([l2] * x.shape[1] + [0.0])
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(z @ beta, -30, 30)))
        grad = z.T @ (w * (p - y)) + ridge @ beta
        hess = (z * (w * p * (1 - p))[:, None]).T @ z + ridge + 1e-9 * np.eye(len(beta))
        beta -= np.linalg.solve(hess, grad)
    raw = beta[:-1] / sd
    return np.append(raw, beta[-1] - raw @ mean)


def score(groups: list, beta_for: list[np.ndarray], threshold: float) -> tuple[float, float]:
    hit = silent = n_yes = n_no = 0
    for (uids, x, gold), beta in zip(groups, beta_for, strict=True):
        top, uid = 0.0, None
        if len(uids):
            p = 1 / (1 + np.exp(-(x @ beta[:-1] + beta[-1])))
            best = int(p.argmax())
            top, uid = float(p[best]), uids[best]
        if gold:
            n_yes += 1
            hit += top >= threshold and uid in gold
        else:
            n_no += 1
            silent += top < threshold
    return 100 * hit / n_yes, 100 * silent / n_no


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model")
    args = ap.parse_args()

    groups = []
    with tempfile.TemporaryDirectory(prefix="immunemem_fit_") as tmp:
        with build_store(Path(tmp) / "fit.db") as store:
            embedder = None
            if args.model:
                from immune_mem.semantic import OnnxEmbedder

                embedder = OnnxEmbedder(args.model)
                index_embeddings(store, embedder)
            for case in [*load_split("dev"), *load_split("dev_hard")]:
                cands, n, _ = find_candidates(store, case["query"], embedder=embedder)
                # Related memories are neither right nor wrong: leave them out of the fit.
                cands = [c for c in cands if c.record.uid not in case["related"]]
                cands = cands[:MAX_ROWS_PER_QUERY]
                x = np.array([features(c, n) for c in cands])
                groups.append(([c.record.uid for c in cands], x, set(case["gold"])))

    def train(idx: list[int]) -> np.ndarray:
        used = [groups[i] for i in idx if len(groups[i][0])]
        x = np.vstack([g[1] for g in used])
        y = np.concatenate([[float(u in g[2]) for u in g[0]] for g in used])
        w = np.where(y > 0, 1.0, 1.0 / 3.0)
        return fit(x, y, w)

    everything = list(range(len(groups)))
    fold_beta = [train([i for i in everything if i % FOLDS != k]) for k in range(FOLDS)]
    held_out = [fold_beta[i % FOLDS] for i in everything]
    best = (0.0, 0.0)
    for t in np.arange(0.2, 0.9, 0.05):
        h, s = score(groups, held_out, float(t))
        best = max(best, ((h + s) / 2, float(t)))
        print(f"threshold {t:.2f}  cv hit@1 {h:5.1f}  silence {s:5.1f}  mean {(h + s) / 2:5.1f}")
    beta = train(everything)
    print("weights", tuple(round(float(b), 4) for b in beta[:-1]))
    print(f"bias {beta[-1]:.4f}  best threshold {best[1]:.2f}  (relative cutoff {RELATIVE_CUTOFF})")


if __name__ == "__main__":
    main()
