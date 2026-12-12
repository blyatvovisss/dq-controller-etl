"""Time the entire HybridEngine including reference drift and row verdicts."""
import json
from time import perf_counter
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd

from dq_controller.engine import Dataset, HybridEngine, AdaptiveLevel, Rule, Context
from experiments.exp1_creditcard import FEATURES, baseline_stats, split


def main():
    root = Path(__file__).resolve().parents[1]
    train, _, _, test = split(pd.read_parquet(root / "data/creditcard.parquet"))
    ref = train[FEATURES].sample(100_000, random_state=42)
    model = AdaptiveLevel().fit(ref)
    model.threshold = float(np.quantile(model.scores(ref), 0.99))
    engine = HybridEngine([
        Rule("required", "null_check", {"columns": ["Time", "Amount"]}),
        Rule("amount", "range", {"min": 0, "max": 99999}, column="Amount"),
        Rule("sigma", "sigma_rule", {"k": 6.0, "columns": FEATURES}),
    ], adaptive_n_jobs=1).use_adaptive(model)
    ctx = Context(reference=ref, baseline_stats=baseline_stats(ref))
    frame = test[FEATURES].sample(1_000_000, random_state=42, replace=True, ignore_index=True)
    stats = {"reference_rows": len(ref), "rows": len(frame), "seed": 42, "workers": 1,
             "versions": {p: version(p) for p in ("scikit-learn", "numpy", "pandas", "scipy")}, "runs": []}
    engine.validate(Dataset(frame.iloc[:2000]), ctx)
    for _ in range(3):
        start = perf_counter()
        result = engine.validate(Dataset(frame), ctx)
        elapsed = perf_counter() - start
        assert len(result.metrics.drift) == len(FEATURES)
        assert all(np.isfinite([r["D"], r["psi"]]).all() for r in result.metrics.drift.values())
        stats["runs"].append({"seconds": round(elapsed, 4), "rps": round(len(frame) / elapsed, 2),
                              "drift_features": len(result.metrics.drift),
                              "verdicts": len(result.verdicts),
                              "flagged": {k: int(m.sum()) for k, m in result.level_masks.items()}})
        print(stats["runs"][-1], flush=True)
    stats["median_rps"] = float(np.median([r["rps"] for r in stats["runs"]]))
    (root / "experiments/results/three_levels.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

