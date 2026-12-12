"""Шаг 0 конвейера: подготовка источника (демо).

Создаёт в ClickHouse таблицу транзакций и заливает выборку creditcard
с инъекцией дефектов (отрицательные суммы, NULL) — имитация «грязного»
источника. Идемпотентен: таблица пересоздаётся.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

SOURCE_URL = os.environ["DQ_SOURCE_URL"]
DATA = Path(os.environ.get("DQ_DATA", "/opt/dq-data")) / "creditcard.parquet"
N_ROWS = 20_000
N_BAD = 300          # ~1.5% дефектов: партия проходит порог 0.95
COLS = ["Time", "V1", "V2", "V3", "Amount"]


def main() -> None:
    src = pd.read_parquet(DATA, columns=COLS)
    batch = src.head(N_ROWS).copy().reset_index(drop=True)
    rng = np.random.RandomState(42)
    bad = rng.choice(len(batch), N_BAD, replace=False)
    half = N_BAD // 2
    batch.loc[bad[:half], "Amount"] = -1.0            # нарушение диапазона
    batch.loc[bad[half:], "Amount"] = np.nan          # нарушение NULL-правила

    engine = create_engine(SOURCE_URL)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS transactions"))
        conn.execute(text(
            "CREATE TABLE transactions "
            "(id UInt32, Time Float64, V1 Float64, V2 Float64, "
            " V3 Float64, Amount Nullable(Float64)) "
            "ENGINE = MergeTree ORDER BY id"))
        values = ",".join(
            "({},{},{},{},{},{})".format(
                i, r.Time, r.V1, r.V2, r.V3,
                "NULL" if pd.isna(r.Amount) else r.Amount)
            for i, r in enumerate(batch.itertuples(index=False)))
        conn.execute(text(f"INSERT INTO transactions VALUES {values}"))
    print(f"[seed] источник готов: {N_ROWS} записей, {N_BAD} с дефектами")


if __name__ == "__main__":
    main()
