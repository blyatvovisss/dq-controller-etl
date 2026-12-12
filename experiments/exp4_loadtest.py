"""Эксперимент 4: нагрузочное тестирование.

Батч 1 000 000 записей: время обработки гибридным конвейером, потребление
CPU и RAM (psutil), а также ускорение параллельного исполнения F_d
на 1/2/4/8 воркерах.

Набор: creditcard, размноженный бутстрэп-выборкой с сохранением
распределений признаков (sampling with replacement) + инъекция дефектов
1.8 % NaN / 0.9 % диапазонных нарушений.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dq_controller.engine import (AdaptiveLevel, Context,  # noqa: E402
                                  DeterministicLevel, Rule, Severity)
from dq_controller.parallel.executor import ParallelExecutor  # noqa: E402
from dq_controller.engine.types import Dataset  # noqa: E402

RESULTS_DIR = ROOT / "experiments" / "results"
N = 1_000_000
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


class ResourceMonitor:
    """Фоновый сэмплер CPU/RAM процесса (и его дочерних) каждые 200 мс."""

    def __init__(self):
        self.proc = psutil.Process()
        self.samples: list[tuple[float, float]] = []   # (cpu%, rss MB)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _rss_all(self) -> float:
        rss = self.proc.memory_info().rss
        for ch in self.proc.children(recursive=True):
            try:
                rss += ch.memory_info().rss
            except psutil.Error:
                pass
        return rss / 1e6

    def _loop(self):
        self.proc.cpu_percent()
        while not self._stop.is_set():
            time.sleep(0.2)
            cpu = self.proc.cpu_percent()
            for ch in self.proc.children(recursive=True):
                try:
                    cpu += ch.cpu_percent()
                except psutil.Error:
                    pass
            self.samples.append((cpu, self._rss_all()))

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._thread.join(timeout=2)

    def report(self) -> dict:
        if not self.samples:
            return {}
        cpu = [s[0] for s in self.samples]
        rss = [s[1] for s in self.samples]
        return {"cpu_mean_pct": round(float(np.mean(cpu)), 1),
                "cpu_max_pct": round(float(np.max(cpu)), 1),
                "rss_mean_mb": round(float(np.mean(rss)), 1),
                "rss_max_mb": round(float(np.max(rss)), 1)}


def build_big(n: int) -> pd.DataFrame:
    src = pd.read_parquet(ROOT / "data" / "creditcard.parquet")
    rng = np.random.RandomState(42)
    big = src.iloc[rng.randint(0, len(src), n)].reset_index(drop=True)
    miss = rng.choice(n, int(0.018 * n), replace=False)
    big.loc[miss[:len(miss) // 2], "Time"] = np.nan
    big.loc[miss[len(miss) // 2:], "Amount"] = np.nan
    rem = np.setdiff1d(np.arange(n), miss)
    bad = rng.choice(rem, int(0.009 * n), replace=False)
    big.loc[bad[:len(bad) // 2], "Amount"] = -1.0
    big.loc[bad[len(bad) // 2:], "Amount"] = 200000.0
    return big


def main() -> None:
    out: dict = {"n_records": N,
                 "machine": {"cpu_count": psutil.cpu_count(),
                             "ram_total_gb": round(
                                 psutil.virtual_memory().total / 1e9, 1)}}
    print("building dataset ...")
    big = build_big(N)
    src = pd.read_parquet(ROOT / "data" / "creditcard.parquet")
    baseline = {c: {"mean": float(src[c].mean()), "std": float(src[c].std())}
                for c in FEATURES}
    ctx = Context(baseline_stats=baseline)
    rules = [
        Rule("R1", "null_check", {"columns": ["Time", "Amount"]}, Severity.ERROR),
        Rule("R2", "range", {"min": 0, "max": 99999}, Severity.ERROR,
             column="Amount"),
        Rule("R3", "sigma_rule", {"k": 6.0, "columns": FEATURES},
             Severity.WARNING),
    ]
    det = DeterministicLevel(rules)

    ada = AdaptiveLevel(max_samples=4096).fit(
        src[FEATURES].sample(100_000, random_state=42))
    ada.threshold = float(np.quantile(
        ada.scores(src[FEATURES].sample(20_000, random_state=1)), 0.99))

    # полный гибридный конвейер на 1 млн записей
    print("running full hybrid pipeline on 1M ...")
    with ResourceMonitor() as mon:
        t0 = time.perf_counter()
        det_mask = det.run_mask_only(Dataset(records=big), ctx)
        passed = big[~det_mask]
        _ = ada.scores(passed[FEATURES]) >= ada.threshold
        elapsed = time.perf_counter() - t0
    out["hybrid_1m"] = {
        "elapsed_s": round(elapsed, 2),
        "throughput_rps": int(N / elapsed),
        "us_per_record": round(elapsed / N * 1e6, 2),
        "det_flagged": int(det_mask.sum()),
        **mon.report(),
    }
    print("hybrid_1m:", out["hybrid_1m"])

    # ускорение параллельного F_d: 1/2/4/8 воркеров
    # (векторизованный F_d дёшев — накладные расходы процессов доминируют)
    speedup = []
    base_time = None
    for w in (1, 2, 4, 8):
        ex = ParallelExecutor(det, n_jobs=w, chunk_size=125_000)
        t0 = time.perf_counter()
        _ = ex.run_mask(big, ctx)
        dt = time.perf_counter() - t0
        if base_time is None:
            base_time = dt
        speedup.append({"workers": w, "elapsed_s": round(dt, 2),
                        "speedup": round(base_time / dt, 2)})
        print("parallel_fd:", speedup[-1])
    out["parallel_fd"] = speedup

    # ускорение адаптивного уровня (IF-скоринг) — основной потребитель
    # времени конвейера (~95 %)
    from joblib import Parallel, delayed
    passed_big = big[~det.run_mask_only(Dataset(records=big), ctx)][FEATURES]
    arr = passed_big.reset_index(drop=True)
    speedup_if = []
    base_if = None
    for w in (1, 2, 4, 8):
        chunks = np.array_split(np.arange(len(arr)), max(w * 2, 4))
        t0 = time.perf_counter()
        _ = Parallel(n_jobs=w, backend="loky")(
            delayed(ada.scores)(arr.iloc[ix]) for ix in chunks)
        dt = time.perf_counter() - t0
        if base_if is None:
            base_if = dt
        speedup_if.append({"workers": w, "elapsed_s": round(dt, 2),
                           "speedup": round(base_if / dt, 2)})
        print("parallel_if:", speedup_if[-1])
    out["parallel_if_scoring"] = speedup_if

    # сквозной конвейер через HybridEngine: adaptive_n_jobs=1 vs "auto"
    # (auto включает параллельный IF-скоринг на батчах >= 200 тыс.)
    from dq_controller.engine import HybridEngine, StatisticalLevel
    end_to_end = {}
    for name, n_jobs in (("sequential", 1), ("auto", "auto")):
        eng = HybridEngine(rules, statistical=StatisticalLevel(),
                           adaptive=ada, adaptive_n_jobs=n_jobs)
        eng._adaptive_cols = FEATURES     # ada уже обучен выше — без refit
        t0 = time.perf_counter()
        _ = eng.validate(Dataset(records=big), ctx, collect_verdicts=False)
        end_to_end[name] = round(time.perf_counter() - t0, 2)
    out["hybrid_engine_end_to_end"] = {
        "sequential_s": end_to_end["sequential"],
        "auto_parallel_s": end_to_end["auto"],
        "speedup": round(end_to_end["sequential"] / end_to_end["auto"], 2),
    }
    print("hybrid_engine_end_to_end:", out["hybrid_engine_end_to_end"])

    with open(RESULTS_DIR / "exp4_loadtest.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Saved to", RESULTS_DIR / "exp4_loadtest.json")


if __name__ == "__main__":
    main()
