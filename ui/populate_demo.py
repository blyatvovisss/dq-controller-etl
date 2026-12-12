"""Наполнение демонстрационной БД метаданных для UI.

Прогоняет гибридный движок на выборке creditcard с инъекцией дефектов и
сохраняет метрики, вердикты и партии ETL в отдельной демонстрационной базе.
Подключение задаётся через DQ_DB_URL и DQ_TARGET_URL.

Запуск из корня репозитория:  python ui/populate_demo.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
try:
    import dq_controller  # noqa: F401
except ImportError:  # запуск без установленного пакета
    sys.path.insert(0, str(ROOT))

from dq_controller.engine import (AdaptiveLevel, Context, Dataset,  # noqa: E402
                                  HybridEngine, StatisticalLevel)
from dq_controller.etl.pipeline import QualityPipeline, QualityPolicy  # noqa: E402
from dq_controller.etl.sql import SQLLanding  # noqa: E402
from dq_controller.rules.dsl import load_rules  # noqa: E402
from dq_controller.storage.store import MetadataStore  # noqa: E402

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def main() -> None:
    path = ROOT / "data" / "creditcard.parquet"
    if path.is_file():
        src = pd.read_parquet(path, columns=FEATURES + ["Class"])
    else:
        rng = np.random.default_rng(42)
        src = pd.DataFrame(rng.normal(size=(110_000, len(FEATURES))), columns=FEATURES)
        src["Time"] = np.arange(len(src), dtype=float)
        src["Amount"] = rng.gamma(2.0, 50.0, len(src))
        src["Class"] = 0
    reference = src.head(60_000)[FEATURES]
    baseline = {c: {"mean": float(reference[c].mean()),
                    "std": float(reference[c].std())} for c in FEATURES}
    rules = load_rules(ROOT / "rules" / "examples" / "basic.yaml")

    ada = AdaptiveLevel(max_samples=4096).fit(reference)
    ada.threshold = float(np.quantile(
        ada.scores(reference.sample(10_000, random_state=0)), 0.995))
    engine = HybridEngine(rules, statistical=StatisticalLevel()).use_adaptive(ada)

    db_url = os.environ.get("DQ_DB_URL", f"sqlite:///{ROOT / 'dq_demo.db'}")
    store = MetadataStore(db_url)
    landing = SQLLanding(os.environ.get("DQ_TARGET_URL") or db_url)
    pipe = QualityPipeline.from_files(ROOT / "rules" / "examples" / "basic.yaml",
                                      QualityPolicy("quarantine"))
    prefix = uuid4().hex[:8]
    rng = np.random.RandomState(7)

    # 5 «запусков» с растущей долей дефектов — история метрик в UI
    for run, defect_rate in enumerate([0.002, 0.005, 0.07, 0.02, 0.035]):
        batch = src.iloc[60_000 + run * 10_000: 70_000 + run * 10_000].copy()
        batch = batch.reset_index(drop=True)
        n = len(batch)
        bad = rng.choice(n, int(defect_rate * n), replace=False)
        third = len(bad) // 3
        batch.loc[bad[:third], "Amount"] = np.nan
        batch.loc[bad[third:2 * third], "Amount"] = -1.0
        batch.loc[bad[2 * third:], "Amount"] = 250_000.0

        ctx = Context(reference=reference, baseline_stats=baseline)
        res = engine.validate(Dataset(records=batch[FEATURES + ["Class"]],
                                      name="transactions"), ctx)
        store.save_verdicts("transactions", res.verdicts, limit=2000)
        store.save_metrics(res.metrics)
        landing.process(Dataset(batch[["Time", "Amount"]], name="transactions"),
                        f"demo-{prefix}-{run + 1:02d}", pipe)
        print(f"run {run + 1}: defects={defect_rate:.1%} "
              f"validity={res.metrics.validity:.4f} "
              f"verdicts={len(res.verdicts)}")
        time.sleep(0.05)          # разные ts для графиков

    landing.close()
    store.engine.dispose()
    print("Демонстрационная база наполнена.")


if __name__ == "__main__":
    main()
