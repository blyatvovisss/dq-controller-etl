"""Эксперимент 5: вторая предметная область — телеметрия IoT.

Набор: синтетическая телеметрия промышленных сенсоров (10 датчиков,
5 каналов: temperature, pressure, humidity, vibration, rpm) с реалистичной
динамикой (суточная синусоида + AR(1)-шум + межканальные корреляции).
Синтетика даёт контролируемую ground truth по всем типам дефектов;
методика инъекции повторяет exp1:
  - 1.8 % пропусков, 0.9 % диапазонных нарушений (детектируются F_д);
  - 1.0 % многомерных аномалий (нарушение корреляции каналов — F_а);
  - дрейф temperature во второй половине наблюдения (F_с).

Метрики: Precision/Recall/F1/FPR/AUC-ROC по объединённой ground truth,
покомпонентная атрибуция (какой уровень что поймал), KS-дрейф.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dq_controller.engine import (AdaptiveLevel, Context, Dataset,  # noqa: E402
                                  DeterministicLevel, StatisticalLevel)
from dq_controller.rules.dsl import load_rules  # noqa: E402

RESULTS_DIR = ROOT / "experiments" / "results"
SEED = 42
N = 200_000
CHANNELS = ["temperature", "pressure", "humidity", "vibration", "rpm"]


def make_telemetry(n: int, seed: int = SEED) -> pd.DataFrame:
    """Синтетическая телеметрия: суточный цикл + AR(1) + корреляции."""
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    day = np.sin(2 * np.pi * t / 20_000)               # «суточная» волна

    def ar1(scale, phi=0.98):
        e = rng.normal(0, scale, n)
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        return x

    temperature = 60 + 8 * day + ar1(0.5)
    pressure = 10 + 1.5 * day + 0.05 * (temperature - 60) + ar1(0.1)
    humidity = 45 - 5 * day + ar1(0.4)
    vibration = 2 + 0.3 * np.abs(ar1(0.2)) + 0.02 * (pressure - 10) ** 2
    rpm = 3000 + 150 * day + 40 * ar1(0.3) / 0.3 * 0.3
    return pd.DataFrame({
        "sensor_id": rng.randint(1, 11, n).astype(float),
        "temperature": temperature, "pressure": pressure,
        "humidity": humidity, "vibration": vibration, "rpm": rpm,
    })


def inject(df: pd.DataFrame, seed: int = SEED):
    """Инъекция дефектов; возвращает (df, ground_truth_mask по типам)."""
    rng = np.random.RandomState(seed + 1)
    n = len(df)
    truth = pd.DataFrame(False, index=df.index,
                         columns=["missing", "range", "multivar"])
    # 1.8% пропусков
    miss = rng.choice(n, int(0.018 * n), replace=False)
    for i, c in zip(miss, rng.choice(["temperature", "pressure", "sensor_id"],
                                     len(miss))):
        df.loc[i, c] = np.nan
    truth.loc[miss, "missing"] = True
    # 0.9% диапазонных нарушений
    rem = np.setdiff1d(np.arange(n), miss)
    bad = rng.choice(rem, int(0.009 * n), replace=False)
    half = len(bad) // 2
    df.loc[bad[:half], "temperature"] = rng.uniform(200, 500, half)
    df.loc[bad[half:], "pressure"] = -rng.uniform(1, 10, len(bad) - half)
    truth.loc[bad, "range"] = True
    # 1.0% многомерных аномалий: нарушение межканальных корреляций при
    # значениях в пределах ~3 сигм по каждому каналу (невидимы для F_д,
    # цель адаптивного уровня F_а)
    rem2 = np.setdiff1d(rem, bad)
    mv = rng.choice(rem2, int(0.01 * n), replace=False)
    df.loc[mv, "temperature"] = rng.uniform(42, 46, len(mv))   # ~2.5-3 сигмы вниз
    df.loc[mv, "pressure"] = rng.uniform(12.5, 13.5, len(mv))  # ~2.5-3 сигмы вверх
    df.loc[mv, "vibration"] = rng.uniform(3.0, 3.8, len(mv))   # ~3-5 сигм, < 6
    df.loc[mv, "humidity"] = rng.uniform(55, 60, len(mv))      # против фазы
    truth.loc[mv, "multivar"] = True
    # дрейф: temperature +6 градусов во второй половине (постепенно)
    halfpoint = n // 2
    ramp = np.linspace(0, 6, n - halfpoint)
    df.loc[halfpoint:, "temperature"] = df.loc[halfpoint:, "temperature"] + ramp
    return df, truth


def metrics(pred: np.ndarray, y: np.ndarray, scores=None) -> dict:
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "fpr": round(fp / (fp + tn), 4) if fp + tn else 0.0,
            "auc_roc": round(float(roc_auc_score(y, scores)), 3)
            if scores is not None else None,
            "tp": tp, "fp": fp, "fn": fn}


def main() -> None:
    out: dict = {"n_records": N, "generator": "synthetic AR(1) telemetry"}
    base = make_telemetry(N)
    # эталон: чистая первая четверть (без инъекций и дрейфа)
    reference = base.iloc[:N // 4].copy()
    df, truth = inject(base.copy())
    y_any = truth.any(axis=1).to_numpy()
    out["defects"] = {c: int(truth[c].sum()) for c in truth.columns}

    baseline = {c: {"mean": float(reference[c].mean()),
                    "std": float(reference[c].std())}
                for c in CHANNELS + ["sensor_id"]}
    ctx = Context(reference=reference[CHANNELS], baseline_stats=baseline)
    rules = load_rules(ROOT / "rules" / "examples" / "iot_telemetry.yaml")
    det = DeterministicLevel(rules)

    ada = AdaptiveLevel(max_samples=4096).fit(reference[CHANNELS])
    val = reference[CHANNELS].sample(20_000, random_state=SEED)
    ada.threshold = float(np.quantile(ada.scores(val), 0.995))

    t0 = time.perf_counter()
    ds = Dataset(records=df, name="iot")
    det_mask = det.run_mask_only(ds, ctx).to_numpy()
    passed_idx = np.where(~det_mask)[0]
    scores = np.zeros(N)
    sub_scores = ada.scores(df.iloc[passed_idx][CHANNELS])
    scores[passed_idx] = sub_scores
    ada_mask = np.zeros(N, dtype=bool)
    ada_mask[passed_idx] = sub_scores >= ada.threshold
    hyb_mask = det_mask | ada_mask
    elapsed = time.perf_counter() - t0

    full_scores = det_mask.astype(float) * 100 + scores
    out["hybrid"] = metrics(hyb_mask, y_any, full_scores)
    out["hybrid"]["elapsed_s"] = round(elapsed, 2)
    out["hybrid"]["throughput_rps"] = int(N / elapsed)

    # атрибуция по типам дефектов и уровням
    out["attribution"] = {
        "missing_caught_by_det": round(float(
            det_mask[truth["missing"]].mean()), 3),
        "range_caught_by_det": round(float(
            det_mask[truth["range"]].mean()), 3),
        "multivar_caught_by_ada": round(float(
            ada_mask[truth["multivar"].to_numpy()].mean()), 3),
        "multivar_caught_by_det": round(float(
            det_mask[truth["multivar"].to_numpy()].mean()), 3),
    }

    # KS-дрейф: вторая половина против эталона
    stat = StatisticalLevel()
    second_half = Dataset(records=df.iloc[N // 2:][CHANNELS], name="iot_h2")
    _, qm = stat.run(second_half, ctx, columns=CHANNELS)
    out["ks_drift_second_half"] = {
        c: {"D": round(r["D"], 3), "drifted": bool(r["drifted"])}
        for c, r in qm.drift.items()}

    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open(RESULTS_DIR / "exp5_iot.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Saved to", RESULTS_DIR / "exp5_iot.json")


if __name__ == "__main__":
    main()
