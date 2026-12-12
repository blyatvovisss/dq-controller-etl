"""Подсистема приёма данных: коннекторы унифицируют пакетные источники
(CSV/Parquet/СУБД) во внутреннюю модель Dataset. Поток Kafka обрабатывает ETL-исполнитель KafkaETL.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..engine.types import Dataset, Schema


def _infer_schema(df: pd.DataFrame) -> Schema:
    return Schema(columns={c: str(df[c].dtype) for c in df.columns},
                  required=[c for c in df.columns if df[c].notna().all()])


class CSVConnector:
    def __init__(self, path: str | Path, **read_kwargs):
        self.path = Path(path)
        self.read_kwargs = read_kwargs

    def read(self, name: str | None = None) -> Dataset:
        df = pd.read_csv(self.path, **self.read_kwargs)
        return Dataset(records=df, schema=_infer_schema(df),
                       name=name or self.path.stem)


class ParquetConnector:
    def __init__(self, path: str | Path, **read_kwargs):
        self.path = Path(path)
        self.read_kwargs = read_kwargs

    def read(self, name: str | None = None) -> Dataset:
        df = pd.read_parquet(self.path, **self.read_kwargs)
        return Dataset(records=df, schema=_infer_schema(df),
                       name=name or self.path.stem)


class SQLConnector:
    """Чтение из СУБД: PostgreSQL / ClickHouse (через SQLAlchemy URL)."""

    def __init__(self, url: str, query: str):
        self.url = url
        self.query = query

    def read(self, name: str = "sql_dataset") -> Dataset:
        from sqlalchemy import create_engine
        engine = create_engine(self.url)
        try:
            df = pd.read_sql(self.query, engine)
        finally:
            engine.dispose()
        return Dataset(records=df, schema=_infer_schema(df), name=name)


def read_any(path: str | Path, name: str | None = None) -> Dataset:
    """Автовыбор коннектора по расширению файла."""
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return CSVConnector(p).read(name)
    if p.suffix.lower() in (".parquet", ".pq"):
        return ParquetConnector(p).read(name)
    raise ValueError(f"неподдерживаемый формат: {p.suffix}")
