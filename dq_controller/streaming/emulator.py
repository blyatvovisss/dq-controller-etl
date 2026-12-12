"""Потоковый режим: эмулятор источника + оконный процессор.

Оконный процессор принимает поток StreamEvent. В эксперименте события
подаёт эмулятор, а на Docker-стенде их формирует потребитель Kafka.

Эмулятор воспроизводит реалистичный поток: базовые записи из эталонного
распределения, контролируемая инъекция точечных аномалий и постепенного
дрейфа признаков.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..engine.adaptive import AdaptiveLevel
from ..engine.deterministic import DeterministicLevel
from ..engine.statistical import PageHinkleyDetector, ks_drift
from ..engine.types import Context, Dataset


@dataclass
class StreamEvent:
    payload: dict
    ts_produced: float
    is_anomaly: bool = False        # ground truth для оценки


class StreamEmulator:
    """Продюсер: генерирует события из эталона + аномалии + дрейф."""

    def __init__(self, reference: pd.DataFrame, anomaly_rate: float = 0.01,
                 drift_after: int | None = None, drift_shift: float = 3.0,
                 seed: int = 42):
        self.ref = reference.reset_index(drop=True)
        self.anomaly_rate = anomaly_rate
        self.drift_after = drift_after
        self.drift_shift = drift_shift
        self.rng = np.random.RandomState(seed)
        self.cols = list(reference.columns)
        self._std = reference.std(numeric_only=True)

    def generate(self, n: int):
        """Итератор StreamEvent."""
        for i in range(n):
            row = self.ref.iloc[self.rng.randint(len(self.ref))].to_dict()
            is_anom = self.rng.rand() < self.anomaly_rate
            if is_anom:                       # точечная аномалия: выброс 8-12 sigma
                c = self.cols[self.rng.randint(len(self.cols))]
                row[c] = float(row[c]) + float(self._std.get(c, 1.0)) * \
                    self.rng.uniform(8, 12) * self.rng.choice([-1, 1])
            if self.drift_after is not None and i >= self.drift_after:
                # постепенный дрейф: сдвиг первых трёх признаков
                for c in self.cols[:3]:
                    row[c] = float(row[c]) + self.drift_shift * \
                        float(self._std.get(c, 1.0))
            yield StreamEvent(payload=row, ts_produced=time.perf_counter(),
                              is_anomaly=is_anom)


class WindowedProcessor:
    """Оконный процессор: F_d по-записно, F_a по микропакетам,
    F_s (KS-дрейф) по скользящему окну."""

    def __init__(self, det: DeterministicLevel, ada: AdaptiveLevel,
                 ctx: Context, reference: pd.DataFrame,
                 micro_batch: int = 200, drift_window: int = 2000,
                 alpha: float = 0.001, effect_size: float = 0.05,
                 sequential_drift: bool = False, ph_delta: float = 0.2,
                 ph_lambda: float = 100.0):
        self.det = det
        self.ada = ada
        self.ctx = ctx
        self.reference = reference
        self.micro_batch = micro_batch
        self.drift_window = drift_window
        self.alpha = alpha
        self.effect_size = effect_size
        self.latencies_ms: list[float] = []
        self.verdicts: list[tuple[bool, bool]] = []   # (predicted, truth)
        self.drift_events: list[dict] = []
        self._buffer: list[StreamEvent] = []
        self._window: list[dict] = []
        # последовательный дрейф-детектор (Пейдж–Хинкли) по признакам:
        # по-событийное обновление, сигнал без ожидания окна
        self.sequential_drift = sequential_drift
        self._ph: dict[str, PageHinkleyDetector] = {}
        self._ph_stats: dict[str, tuple[float, float]] = {}
        self._ph_fired: set[str] = set()
        if sequential_drift:
            num = reference.select_dtypes("number")
            for c in num.columns:
                std = float(num[c].std())
                if std > 0:
                    self._ph[c] = PageHinkleyDetector(ph_delta, ph_lambda)
                    self._ph_stats[c] = (float(num[c].mean()), std)

    def process(self, events) -> dict:
        n = 0
        for ev in events:
            n += 1
            self._buffer.append(ev)
            self._window.append(ev.payload)
            if self.sequential_drift:
                self._update_ph(ev.payload, n)
            if len(self._buffer) >= self.micro_batch:
                self._flush()
            if len(self._window) >= self.drift_window:
                self._check_drift()
                self._window.clear()
        if self._buffer:
            self._flush()
        lat = np.array(self.latencies_ms)
        return {
            "n_events": n,
            "latency_p50_ms": round(float(np.percentile(lat, 50)), 2),
            "latency_p99_ms": round(float(np.percentile(lat, 99)), 2),
            "latency_mean_ms": round(float(lat.mean()), 2),
            "throughput_rps": int(n / (lat.sum() / 1000)) if lat.sum() else 0,
            "drift_events": self.drift_events,
        }

    def _flush(self) -> None:
        batch = self._buffer
        self._buffer = []
        df = pd.DataFrame([e.payload for e in batch])
        t0 = time.perf_counter()
        det_mask = self.det.run_mask_only(Dataset(records=df), self.ctx)
        passed = df[~det_mask.to_numpy()]
        ada_mask = np.zeros(len(df), dtype=bool)
        if len(passed):
            sub = self.ada.predict_mask(passed)
            ada_mask[np.where(~det_mask.to_numpy())[0][sub.to_numpy()]] = True
        t1 = time.perf_counter()
        per_event_ms = (t1 - t0) * 1000 / len(batch)
        pred = det_mask.to_numpy() | ada_mask
        for ev, p in zip(batch, pred):
            self.latencies_ms.append(per_event_ms)
            self.verdicts.append((bool(p), ev.is_anomaly))

    def _update_ph(self, payload: dict, at_event: int) -> None:
        for c, det in self._ph.items():
            if c in self._ph_fired:
                continue
            val = payload.get(c)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            mean, std = self._ph_stats[c]
            if det.update((float(val) - mean) / std):
                self._ph_fired.add(c)
                self.drift_events.append(
                    {"column": c, "detector": "ph", "at_event": at_event})

    def _check_drift(self) -> None:
        win = pd.DataFrame(self._window)
        k = max(len(win.columns), 1)
        for c in win.columns:
            if c not in self.reference.columns:
                continue
            res = ks_drift(win[c], self.reference[c], self.alpha / k,
                           self.effect_size)
            if res["drifted"]:
                self.drift_events.append(
                    {"column": c, "detector": "ks", "D": round(res["D"], 3),
                     "p": res["p"], "at_event": len(self.verdicts)})

    def detection_metrics(self) -> dict:
        pred = np.array([v[0] for v in self.verdicts])
        truth = np.array([v[1] for v in self.verdicts])
        tp = int((pred & truth).sum())
        fp = int((pred & ~truth).sum())
        fn = int((~pred & truth).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        return {"tp": tp, "fp": fp, "fn": fn,
                "precision": round(precision, 3), "recall": round(recall, 3)}
