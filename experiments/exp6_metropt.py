"""MetroPT: independent evaluation after 14 April. Signals dated at window close."""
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
from dq_controller.ingestion.connectors import ParquetConnector  # noqa: E402
from dq_controller.rules.dsl import load_rules  # noqa: E402

RESULTS_DIR = ROOT / "experiments" / "results"
DATA = ROOT / "data" / "metropt3.parquet"
SEED = 42
ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs",
          "Oil_temperature", "Motor_current"]

# Документированные отчёты об отказах (UCI #791, все — «утечка воздуха,
# высокая нагрузка»); границы локального времени телеметрии.
FAILURES = [
    ("2020-04-18 00:00", "2020-04-18 23:59"),
    ("2020-05-29 23:30", "2020-05-30 06:00"),
    ("2020-06-05 10:00", "2020-06-07 14:30"),
    ("2020-07-15 14:30", "2020-07-15 19:00"),
]
# Разбиение как в работах по MetroPT: обучение — весь доотказный период
# (февраль–март, все штатные режимы компрессора), валидация порогов —
# первая половина апреля (до отказа № 1 18.04), оценка — с 15 апреля.
REF_END = "2020-04-01"
VAL_END = "2020-04-15"
POST_BUFFER = pd.Timedelta(days=1)    # выбег после отказа не считается ложным
HORIZON = pd.Timedelta(days=14)       # горизонт раннего предупреждения
                                      # (стандарт оценки в работах по MetroPT)


def point_metrics(pred: np.ndarray, y: np.ndarray, scores=None) -> dict:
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
    if not DATA.exists():
        sys.exit("Нет data/metropt3.parquet — сначала "
                 "python experiments/fetch_metropt.py")
    ds = ParquetConnector(DATA).read("metropt")
    df = ds.records
    t = df["timestamp"]
    out: dict = {"n_records": len(df), "dataset": "MetroPT-3 (UCI #791)",
                 "period": [str(t.min()), str(t.max())]}

    windows = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in FAILURES]
    y_fail = np.zeros(len(df), dtype=bool)
    for a, b in windows:
        y_fail |= ((t >= a) & (t <= b)).to_numpy()
    out["failure_rows"] = int(y_fail.sum())

    # эталон и валидация — заведомо чистые периоды до первого отказа
    ref = df[t < REF_END]
    val = df[(t >= REF_END) & (t < VAL_END)]
    out["reference"] = {"period": ["2020-02-01", REF_END], "rows": len(ref),
                        "validation": [REF_END, VAL_END]}
    baseline = {c: {"mean": float(ref[c].mean()), "std": float(ref[c].std())}
                for c in ANALOG}
    ctx = Context(reference=ref[ANALOG], baseline_stats=baseline)

    rules = load_rules(ROOT / "rules" / "examples" / "metropt.yaml")
    det = DeterministicLevel(rules)
    ada = AdaptiveLevel(max_samples=4096, random_state=SEED).fit(ref[ANALOG])
    ada.threshold = float(np.quantile(
        ada.scores(val[ANALOG].sample(50_000, random_state=SEED)), 0.995))
    out["if_threshold"] = round(ada.threshold, 4)

    # сквозной прогон: F_d -> F_a (методика exp5)
    t0 = time.perf_counter()
    det_mask = det.run_mask_only(ds, ctx).to_numpy()
    scores = ada.scores(df[ANALOG])
    ada_mask = ~det_mask & (scores >= ada.threshold)
    hyb_mask = det_mask | ada_mask
    elapsed = time.perf_counter() - t0
    out["performance"] = {"elapsed_s": round(elapsed, 2),
                          "throughput_rps": int(len(df) / elapsed)}

    # точечные метрики (оценка с апреля: с 15 апреля)
    eval_idx = (t >= VAL_END).to_numpy()
    full_scores = det_mask.astype(float) * 100 + scores
    out["point"] = point_metrics(hyb_mask[eval_idx], y_fail[eval_idx],
                                 full_scores[eval_idx])
    out["levels"] = {"det_flagged": int(det_mask.sum()),
                     "ada_flagged": int(ada_mask.sum())}

    # событийный канал А: доля аномальных записей в скользящем часе.
    # Корзины с малым числом записей (пробелы записи телеметрии)
    # ненадёжны — исключаются (штатно в 10 мин ~60 записей при 0.1 Гц).
    flagged = pd.Series(hyb_mask, index=t)
    share10 = flagged.resample("10min").mean()
    share10[flagged.resample("10min").count() < 30] = np.nan
    share = share10.rolling(6, min_periods=3).mean()
    share.index = share.index + pd.Timedelta(minutes=10)
    val_share = share[(share.index >= REF_END) & (share.index < VAL_END)]
    alarm_thr = float(np.quantile(val_share.dropna(), 0.99))
    out["alarm_threshold_share"] = round(alarm_thr, 4)
    alarms = share[(share >= alarm_thr) & (share.index >= VAL_END)]

    # событийный канал Б: средний по каналам дневной KS-D (F_с)
    stat = StatisticalLevel()

    def day_mean_d(day: pd.Timestamp) -> float:
        w = df[(t >= day) & (t < day + pd.Timedelta(days=1))]
        if len(w) < 1000:
            return 0.0
        _, qm = stat.run(Dataset(records=w[ANALOG], name="day"), ctx,
                         columns=ANALOG)
        vals = [r["D"] for r in qm.drift.values()]
        return float(np.mean(vals)) if vals else 0.0

    all_days = pd.date_range(t.min().normalize(), t.max().normalize(),
                             freq="D")
    daily_d = pd.Series({d: day_mean_d(d) for d in all_days})
    val_days = daily_d[(daily_d.index >= REF_END)
                       & (daily_d.index < VAL_END)]
    ks_thr = float(val_days.max()) * 1.5      # запас 50 % над чистыми днями
    out["alarm_threshold_ks_daily"] = round(ks_thr, 3)
    ks_alarm_days = {d + pd.Timedelta(days=1) for d in daily_d.index[daily_d >= ks_thr]
                     if d >= pd.Timestamp(VAL_END) and d + pd.Timedelta(days=1) <= t.max()}

    events = []
    for (a, b) in windows:
        hit = alarms[(alarms.index >= a) & (alarms.index <= b)]
        by_share = len(hit) > 0
        drift_hits = sorted(d for d in ks_alarm_days if a <= d <= b)
        by_drift = bool(drift_hits)
        first_hit = min(list(hit.index[:1]) + drift_hits[:1], default=None)
        lead_min = (round((first_hit - a).total_seconds() / 60)
                    if first_hit is not None else None)
        # раннее предупреждение: первая тревога любого канала в
        # горизонте 14 суток до начала отказа
        # Do not reuse a signal from the preceding event or its cooldown.
        start = max(a - HORIZON, pd.Timestamp(VAL_END),
                    max((end + POST_BUFFER for _, end in windows if end < a), default=pd.Timestamp(VAL_END)))
        early = alarms[(alarms.index >= start) & (alarms.index < a)]
        early_ks = [d for d in ks_alarm_days if start <= d < a]
        cands = list(early.index[:1]) + sorted(early_ks)[:1]
        first_early = min(cands, default=None)
        events.append({
            "start": str(a), "end": str(b), "type": "утечка воздуха",
            "detected": by_share or by_drift,
            "detected_by": ("share+drift" if by_share and by_drift else
                            "share" if by_share else
                            "drift" if by_drift else None),
            "first_alarm_min": lead_min, "lookback_start": str(start),
            "early_signal": str(first_early) if first_early is not None else None,
            "early_warning_days": (round(float(
                (a - first_early).total_seconds()) / 86400, 1)
                if first_early is not None else None)})
    out["events"] = events
    out["events_detected"] = sum(e["detected"] for e in events)
    out["events_early_warned"] = sum(
        e["early_warning_days"] is not None
        for e in events)

    # ложные событийные тревоги: вне окон, буферов и горизонтов
    # раннего предупреждения (с апреля)
    def outside(ts_) -> bool:
        return not any(a - HORIZON <= ts_ <= b + POST_BUFFER
                       for a, b in windows)

    false_share_pts = [ts_ for ts_ in alarms.index
                       if ts_ >= pd.Timestamp(VAL_END) and outside(ts_)]
    false_events, prev = 0, None
    for ts_ in false_share_pts:
        if prev is None or (ts_ - prev) > pd.Timedelta(hours=1):
            false_events += 1
        prev = ts_
    false_ks_days = [str(d.date()) for d in sorted(ks_alarm_days)
                     if d >= pd.Timestamp(VAL_END)
                     and outside(d)]
    out["false_alarms"] = {
        "share_events": false_events,
        "ks_days": false_ks_days,
        "share_top_days": {str(k): int(v) for k, v in
                           pd.Series(false_share_pts).dt.date.value_counts()
                           .head(6).items()}}

    # KS-дрейф окон отказов против эталона
    drift = {}
    for k, (a, b) in enumerate(windows, start=1):
        w = df[(t >= a) & (t <= b)]
        if not len(w):
            continue
        _, qm = stat.run(Dataset(records=w[ANALOG], name=f"fail{k}"), ctx,
                         columns=ANALOG)
        top = sorted(qm.drift.items(), key=lambda kv: -kv[1].get("D", 0))[:3]
        drift[f"failure_{k}"] = {c: round(r["D"], 3) for c, r in top}
    out["ks_drift_top3"] = drift

    # временные ряды для рисунка отчёта (глава 3): доля аномалий и
    # дневной KS-D с порогами тревоги
    share.rename("share").to_csv(RESULTS_DIR / "metro_holdout_share.csv")
    daily_d.rename("mean_D").to_csv(RESULTS_DIR / "metro_holdout_ks.csv",
                                    index_label="day")

    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open(RESULTS_DIR / "metro_holdout.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Saved to", RESULTS_DIR / "metro_holdout.json")


if __name__ == "__main__":
    main()
