"""Эксперимент 3: потоковый режим.

Эмулируется поток из 100 000 событий на основе эталонного распределения
creditcard (признаки V1..V28, Amount):
  - 1 % точечных аномалий (выброс 8-12 сигм по случайному признаку);
  - после события 60 000 начинается дрейф (сдвиг V1-V3 на 3 сигмы).

Измеряются: задержка вердикта p50/p99 (на событие), пропускная способность,
точность обнаружения инъецированных аномалий, а также сравнение двух
дрейф-детекторов — оконного KS (окно 2000) и последовательного
Пейджа–Хинкли (по-событийный) — по задержке обнаружения и ложным тревогам.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dq_controller.engine import (AdaptiveLevel, Context,  # noqa: E402
                                  DeterministicLevel, Rule, Severity)
from dq_controller.streaming.emulator import (StreamEmulator,  # noqa: E402
                                              WindowedProcessor)

RESULTS_DIR = ROOT / "experiments" / "results"
N_EVENTS = 100_000
DRIFT_AFTER = 60_000
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "creditcard.parquet")
    ref = df[df["Class"] == 0][FEATURES].head(50_000).reset_index(drop=True)

    ada = AdaptiveLevel(max_samples=4096).fit(ref)
    scores_ref = ada.scores(ref.sample(10_000, random_state=42))
    ada.threshold = float(np.quantile(scores_ref, 0.995))

    baseline = {c: {"mean": float(ref[c].mean()), "std": float(ref[c].std())}
                for c in FEATURES}
    ctx = Context(reference=ref, baseline_stats=baseline)
    det = DeterministicLevel([
        Rule("S1", "null_check", {"columns": ["Amount"]}, Severity.ERROR),
        Rule("S2", "range", {"min": 0, "max": 99999}, Severity.ERROR,
             column="Amount"),
        Rule("S3", "sigma_rule", {"k": 6.0, "columns": FEATURES},
             Severity.WARNING),
    ])

    emulator = StreamEmulator(ref, anomaly_rate=0.01,
                              drift_after=DRIFT_AFTER, drift_shift=3.0)
    proc = WindowedProcessor(det, ada, ctx, ref, micro_batch=200,
                             drift_window=2000, sequential_drift=True)

    t0 = time.perf_counter()
    stats = proc.process(emulator.generate(N_EVENTS))
    wall_s = time.perf_counter() - t0

    det_metrics = proc.detection_metrics()
    drift_first = next((e for e in stats["drift_events"]
                        if e["at_event"] >= DRIFT_AFTER), None)
    false_drift = [e for e in stats["drift_events"]
                   if e["at_event"] < DRIFT_AFTER]

    # сравнение детекторов: задержка обнаружения и ложные тревоги
    drift_comparison = {}
    for d in ("ks", "ph"):
        evs = [e for e in stats["drift_events"] if e.get("detector") == d]
        first = next((e for e in evs if e["at_event"] >= DRIFT_AFTER), None)
        drift_comparison[d] = {
            "first_detection": first,
            "delay_events": (first["at_event"] - DRIFT_AFTER)
            if first else None,
            "false_alarms": len([e for e in evs
                                 if e["at_event"] < DRIFT_AFTER]),
        }

    out = {
        "n_events": N_EVENTS,
        "wall_time_s": round(wall_s, 1),
        "throughput_rps": int(N_EVENTS / wall_s),
        "latency_p50_ms": stats["latency_p50_ms"],
        "latency_p99_ms": stats["latency_p99_ms"],
        "anomaly_detection": det_metrics,
        "drift_injected_at": DRIFT_AFTER,
        "drift_first_detection": drift_first,
        "n_false_drift_alarms": len(false_drift),
        "n_drift_events_total": len(stats["drift_events"]),
        "drift_comparison": drift_comparison,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    with open(RESULTS_DIR / "exp3_stream.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    print("Saved to", RESULTS_DIR / "exp3_stream.json")


if __name__ == "__main__":
    main()
