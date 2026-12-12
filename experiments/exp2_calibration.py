"""Threshold comparison on a later period. No test label enters selection."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.exp1_creditcard import (AdaptiveLevel, FEATURES, RESULTS_DIR,  # noqa: E402
                                          metrics_vs_fraud, prepare)


def choose(scores, labels, initial, seed, strategy, budget=320):
    pool = np.flatnonzero(scores >= initial)
    if len(pool) < budget:
        raise ValueError("insufficient alerts for requested budget")
    chosen, parts = AdaptiveLevel.select_for_labeling(
        scores, pool, budget, np.random.RandomState(seed),
        "hybrid" if strategy.startswith("hybrid") else strategy, return_parts=True)
    ids = parts["random"] if strategy == "hybrid" else chosen
    level = AdaptiveLevel()
    for i in ids:
        level.add_feedback(scores[i], labels[i] == 1)
    value = level.recalibrate_from_feedback(target_precision=0.05, min_items=20)
    return initial if value is None else max(initial, value)


def main():
    info, _, feedback, test, model = prepare()
    fs = model.scores(feedback[FEATURES])
    ts = model.scores(test[FEATURES])
    threshold = model.threshold
    info.update(feedback_candidates=int((fs >= threshold).sum()), seeds=list(range(30)),
                budget=320, precision_target=0.05, min_support=20, results={})
    # Freeze all choices before evaluating any of them on the untouched period.
    thresholds = {name: [choose(fs, feedback.Class.to_numpy(), threshold, seed, name)
                         for seed in info["seeds"]]
                  for name in ("random", "active", "hybrid", "hybrid_naive")}
    y = test.Class.to_numpy()

    def evaluate(t):
        result = metrics_vs_fraud(ts >= t, y, ts)
        return {"threshold": t, **result,
                "alerts_per_10k": round(10000 * (result["tp"] + result["fp"]) / len(ts), 2)}

    info["before"] = evaluate(threshold)
    for name, values in thresholds.items():
        runs = [evaluate(t) for t in values]
        summary = {k: np.percentile([r[k] for r in runs], [0, 25, 50, 75, 100]).round(6).tolist()
                   for k in ("fpr", "recall", "precision", "alerts_per_10k")}
        info["results"][name] = dict(runs=runs, quantiles=summary,
                                     changed=sum(t > threshold for t in values))
        print(name, summary)
    (RESULTS_DIR / "calibration_holdout.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

