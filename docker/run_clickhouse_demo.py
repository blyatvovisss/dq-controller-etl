"""Прогон SQLConnector на реальном ClickHouse (нужен docker compose up).

    pip install clickhouse-sqlalchemy
    docker compose -f docker/docker-compose.yml up -d clickhouse
    python docker/run_clickhouse_demo.py

Скрипт: создаёт таблицу транзакций в ClickHouse, заливает выборку creditcard
с инъекцией дефектов (отрицательные суммы), читает её обратно штатным
SQLConnector и прогоняет через гибридный движок с правилами basic.yaml.
Код приложения не меняется — меняется только SQLAlchemy URL.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dq_controller.engine import (Context, HybridEngine,  # noqa: E402
                                  StatisticalLevel)
from dq_controller.ingestion.connectors import SQLConnector  # noqa: E402
from dq_controller.rules.dsl import load_rules  # noqa: E402

CH_URL = "clickhouse+http://dq:dq_password@localhost:8123/dq_demo"
N_ROWS = 20_000
N_BAD = 200
COLS = ["Time", "V1", "V2", "V3", "Amount"]


def load_source() -> None:
    """Создание таблицы и заливка выборки с дефектами."""
    from sqlalchemy import create_engine, text
    engine = create_engine(CH_URL)

    src = pd.read_parquet(ROOT / "data" / "creditcard.parquet")
    batch = src[COLS].head(N_ROWS).copy().reset_index(drop=True)
    rng = np.random.RandomState(42)
    bad = rng.choice(len(batch), N_BAD, replace=False)
    batch.loc[bad, "Amount"] = -1.0

    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS transactions"))
        conn.execute(text(
            "CREATE TABLE transactions "
            "(id UInt32, Time Float64, V1 Float64, V2 Float64, "
            " V3 Float64, Amount Float64) "
            "ENGINE = MergeTree ORDER BY id"))
        values = ",".join(
            f"({i},{r.Time!r},{r.V1!r},{r.V2!r},{r.V3!r},{r.Amount!r})"
            for i, r in enumerate(batch.itertuples(index=False)))
        conn.execute(text(f"INSERT INTO transactions VALUES {values}"))
    print(f"залито {N_ROWS} записей ({N_BAD} с дефектом Amount<0)")


def validate_from_clickhouse() -> None:
    connector = SQLConnector(
        CH_URL, "SELECT Time, V1, V2, V3, Amount FROM transactions ORDER BY id")
    t0 = time.perf_counter()
    ds = connector.read(name="ch_demo")
    rules = load_rules(ROOT / "rules" / "examples" / "basic.yaml")
    res = HybridEngine(rules, statistical=StatisticalLevel()).validate(
        ds, Context())
    dt = time.perf_counter() - t0

    per_rule: dict[str, int] = {}
    for v in res.verdicts:
        per_rule[v.rule_id] = per_rule.get(v.rule_id, 0) + 1
    n_range = per_rule.get("R_amount_range", 0)
    print(f"прочитано {len(ds.records)} записей, вердиктов {len(res.verdicts)}, "
          f"за {dt:.2f} с; по правилам: {per_rule}")
    print("ClickHouse-прогон успешен." if n_range == N_BAD else
          f"ОШИБКА: ожидалось {N_BAD} нарушений R_amount_range, найдено {n_range}")


if __name__ == "__main__":
    load_source()
    validate_from_clickhouse()
