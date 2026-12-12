"""Прогон Metadata Store на реальном PostgreSQL (нужен docker compose up).

    pip install psycopg[binary]
    docker compose -f docker/docker-compose.yml up -d postgres
    python docker/run_postgres_demo.py

Скрипт: создаёт схему в PostgreSQL, гоняет валидацию creditcard-выборки,
пишет вердикты/метрики, читает историю обратно и печатает статистику.
Код приложения не меняется — меняется только URL подключения.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dq_controller.engine import (Context, Dataset, HybridEngine,  # noqa: E402
                                  StatisticalLevel)
from dq_controller.rules.dsl import load_rules  # noqa: E402
from dq_controller.storage.store import MetadataStore  # noqa: E402

PG_URL = "postgresql+psycopg://dq:dq_password@localhost:5432/dq_metadata"


def main() -> None:
    print("подключение:", PG_URL)
    store = MetadataStore(PG_URL)          # создаст таблицы при первом запуске

    src = pd.read_parquet(ROOT / "data" / "creditcard.parquet")
    batch = src.head(50_000).copy().reset_index(drop=True)
    rng = np.random.RandomState(42)
    bad = rng.choice(len(batch), 500, replace=False)
    batch.loc[bad, "Amount"] = -1.0

    rules = load_rules(ROOT / "rules" / "examples" / "basic.yaml")
    engine = HybridEngine(rules, statistical=StatisticalLevel())

    t0 = time.perf_counter()
    res = engine.validate(Dataset(records=batch, name="pg_demo"), Context())
    n_v = store.save_verdicts("pg_demo", res.verdicts)
    n_m = store.save_metrics(res.metrics)
    dt = time.perf_counter() - t0

    hist = store.metric_history("pg_demo", "validity")
    print(f"записано вердиктов: {n_v}, метрик: {n_m}, за {dt:.2f} с")
    print(f"история validity из PostgreSQL: {[(round(v, 4)) for _, v in hist]}")
    print("PostgreSQL-прогон успешен." if hist else "ОШИБКА: история пуста")


if __name__ == "__main__":
    main()
