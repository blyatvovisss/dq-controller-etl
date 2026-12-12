"""Выгрузка партии из ClickHouse в отдельный неизменяемый файл запуска."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from dq_controller.ingestion.connectors import SQLConnector

QUERY = "SELECT Time, V1, V2, V3, Amount FROM transactions ORDER BY id"


def main() -> None:
    staging = Path(os.environ["DQ_STAGING"])
    staging.mkdir(parents=True, exist_ok=True)
    out = staging / f"{os.environ['DQ_BATCH_ID']}.parquet"
    if out.exists():
        print(f"[extract] повторно используется {out}")
        return
    ds = SQLConnector(os.environ["DQ_SOURCE_URL"], QUERY).read(name="transactions_airflow")
    with NamedTemporaryFile(dir=staging, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        ds.records.to_parquet(staged, index=False)
        staged.replace(out)
    finally:
        staged.unlink(missing_ok=True)
    print(f"[extract] выгружено {len(ds.records)} записей -> {out}")


if __name__ == "__main__":
    main()
