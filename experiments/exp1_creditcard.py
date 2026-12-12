"""Independent chronological comparison, with a separate defect generator for the microbenchmark."""
from __future__ import annotations

import json
import sys
from hashlib import sha256
from importlib.metadata import version
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dq_controller.engine import (AdaptiveLevel, Context, Dataset,  # noqa: E402
                                  DeterministicLevel, Rule, Severity)

SEED = 42
RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def load_and_inject() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает (df_injected, df_clean) с одинаковой индексацией.

    Порядок операций: инъекция дефектов на исходном порядке записей, затем
    сортировка по Time (NaN — в конец), затем временное разбиение. Профиль
    эталона считается по чистым данным.
    """
    clean = pd.read_parquet(ROOT / "data" / "creditcard.parquet")
    df = clean.copy()
    rng = np.random.RandomState(SEED)
    n = len(df)
    # 1.8% — пропуски в Time или Amount
    miss_idx = rng.choice(n, int(0.018 * n), replace=False)
    half = len(miss_idx) // 2
    df.loc[miss_idx[:half], "Time"] = np.nan
    df.loc[miss_idx[half:], "Amount"] = np.nan
    # 0.9% — диапазонные нарушения Amount
    remaining = np.setdiff1d(np.arange(n), miss_idx)
    bad_idx = rng.choice(remaining, int(0.009 * n), replace=False)
    half2 = len(bad_idx) // 2
    df.loc[bad_idx[:half2], "Amount"] = -rng.uniform(1, 500, half2)
    df.loc[bad_idx[half2:], "Amount"] = rng.uniform(100000, 500000,
                                                    len(bad_idx) - half2)
    df = df.sort_values("Time", na_position="last", kind="stable")
    return df, clean


def baseline_stats(clean_train: pd.DataFrame) -> dict:
    """Профиль эталона по чистой (до инъекции) обучающей выборке."""
    return {c: {"mean": float(np.nanmean(clean_train[c])),
                "std": float(np.nanstd(clean_train[c]))} for c in FEATURES}


def metrics_vs_fraud(pred_mask: np.ndarray, y: np.ndarray,
                     scores: np.ndarray | None = None) -> dict:
    pred = pred_mask.astype(bool)
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    auc = float(roc_auc_score(y, scores)) if scores is not None else float("nan")
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "fpr": round(fpr, 4), "auc_roc": round(auc, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def split(frame):
    """Keep simultaneous events in one partition, even at a cut."""
    frame = frame.sort_values("Time", kind="stable").reset_index(drop=True)
    t = frame["Time"].to_numpy()
    cuts = [0, *(int(np.searchsorted(t, t[int(q * len(frame))]))
                 for q in (0.50, 0.60, 0.80)), len(frame)]
    return [frame.iloc[a:b].copy() for a, b in zip(cuts, cuts[1:])]


def prepare():
    path = ROOT / "data" / "creditcard.parquet"
    blocks = split(pd.read_parquet(path))
    train, val, feedback, test = blocks
    info = {"data_sha256": sha256(path.read_bytes()).hexdigest(),
            "python": platform.python_version(), "seed": SEED,
            "versions": {p: version(p) for p in ["numpy", "pandas", "scikit-learn", "scipy", "pyarrow"]},
            "split": {name: {"n": len(block), "positives": int(block.Class.sum()),
                             "first": float(block.Time.min()), "last": float(block.Time.max())}
                      for name, block in zip(["train", "calibration", "feedback", "test"], blocks)}}
    model = AdaptiveLevel(random_state=SEED).fit(train[FEATURES])
    report = model.calibrate(val[FEATURES], val.Class.to_numpy(), fpr_budget=0.03)
    info["calibration"] = {"fpr_budget": 0.03, "threshold": report.threshold,
                           "fpr": report.fpr, "recall": report.recall}
    return info, train, feedback, test, model


def main():
    info, train, _, test, model = prepare()
    ctx = Context(baseline_stats=baseline_stats(train))
    det = DeterministicLevel([
        Rule("required", "null_check", {"columns": ["Time", "Amount"]}, Severity.ERROR),
        Rule("range", "range", {"min": 0, "max": 99999}, column="Amount"),
        Rule("sigma", "sigma_rule", {"k": 6.0, "columns": FEATURES}, Severity.WARNING),
    ])
    mask = det.run_mask_only(Dataset(test), ctx).to_numpy()
    scores = model.scores(test[FEATURES])
    y = test.Class.to_numpy()
    anomaly = scores >= model.threshold
    info["methods"] = {
        "rules": metrics_vs_fraud(mask, y, mask.astype(float)),
        "forest": metrics_vs_fraud(anomaly, y, scores),
        "cascade": metrics_vs_fraud(mask | anomaly, y, mask.astype(float) + scores),
    }
    info["ranking"] = "rule flag, forest score, rule flag plus forest score"
    (RESULTS_DIR / "creditcard_holdout.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)


if __name__ == "__main__":
    main()
