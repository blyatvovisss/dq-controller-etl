"""Read-only dashboard queries for ETL landing tables."""
from __future__ import annotations

from sqlalchemy import create_engine, inspect, select
from sqlalchemy.engine import Engine
import streamlit as st

from dq_controller.etl.sql import batches


@st.cache_resource
def connection(url: str) -> Engine:
    return create_engine(url, hide_parameters=True, pool_pre_ping=True)


def datasets(engine: Engine) -> list[str]:
    with engine.connect() as conn:
        if not inspect(conn).has_table(batches.name):
            return []
        query = select(batches.c.dataset).where(
            batches.c.created_at.is_not(None)).distinct().order_by(batches.c.dataset)
        return list(conn.scalars(query))


def recent_runs(engine: Engine, dataset: str, limit: int = 50) -> list[dict]:
    query = select(batches.c.batch_id, batches.c.created_at, batches.c.report).where(
        batches.c.dataset == dataset
    ).order_by(batches.c.created_at.desc(), batches.c.batch_id.desc()).limit(limit)
    with engine.connect() as conn:
        return [dict(row) for row in conn.execute(query).mappings() if row["report"]]
