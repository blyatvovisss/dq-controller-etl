import os

import pandas as pd
import pytest
from sqlalchemy import create_engine, func, inspect, select, update

from dq_controller.db.migrate import import_sqlite, postgres_engine, upgrade
from dq_controller.engine import Dataset
from dq_controller.etl.pipeline import QualityPipeline, QualityPolicy
from dq_controller.etl.sql import SQLLanding, batches, clean
from dq_controller.storage.models import MetricRow
from dq_controller.storage.store import MetadataStore


def test_postgres_migration(tmp_path):
    """Run on a disposable empty PostgreSQL database when explicitly configured."""
    url = os.environ.get("DQ_TEST_MIGRATION_URL")
    if not url:
        pytest.skip("set DQ_TEST_MIGRATION_URL to an empty PostgreSQL test database")
    engine = postgres_engine(url)
    if inspect(engine).get_table_names():
        pytest.fail("the migration test requires a new empty PostgreSQL database")

    path = tmp_path / "source.db"
    local_url = "sqlite:///" + path.as_posix()
    store = MetadataStore(local_url)
    rules = tmp_path / "rules.yml"
    rules.write_text("rules: []", encoding="utf-8")
    pipeline = QualityPipeline.from_files(rules, QualityPolicy("quarantine", 0.95))
    local = SQLLanding(local_url)
    data = Dataset(records=pd.DataFrame({"Amount": range(10)}), name="migration_smoke")
    with store.engine.begin() as conn:
        conn.execute(MetricRow.__table__.insert().values(
            id=42, dataset=data.name, metric="validity", value=1.0, ts=1.0))
    assert local.process(data, "historic", pipeline)["clean"] == 10
    local.close()
    store.engine.dispose()
    original = path.read_bytes()

    try:
        assert upgrade(engine) == ["0001_baseline.sql", "0002_batch_notify.sql", "0003_expert_feedback.sql"]
        assert upgrade(engine) == []
        imported = import_sqlite(path, engine, page_size=3)
        assert sum(row["inserted"] for row in imported["tables"]) == 12
        replayed = import_sqlite(path, engine, page_size=3)
        assert sum(row["inserted"] for row in replayed["tables"]) == 0
        assert sum(row["matched"] for row in replayed["tables"]) == 12
        assert path.read_bytes() == original

        writer = SQLLanding(url)
        try:
            assert writer.process(data, "historic", pipeline)["replayed"]
            with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
                conn.exec_driver_sql("LISTEN dq_batch_committed")
                listener = conn.connection.driver_connection
                assert writer.process(data, "next", pipeline)["clean"] == 10
                notices = listener.notifies(timeout=3, stop_after=1)
                try:
                    assert next(notices).channel == "dq_batch_committed"
                finally:
                    notices.close()
                assert writer.process(data, "next", pipeline)["replayed"]
                assert list(listener.notifies(timeout=0.1, stop_after=1)) == []
        finally:
            writer.close()

        with engine.begin() as conn:
            counts = conn.execute(select(clean.c.batch_id, func.count()).group_by(clean.c.batch_id))
            assert dict(counts.all()) == {"historic": 10, "next": 10}
            assert conn.scalar(select(func.count()).select_from(batches)) == 2
            statement = MetricRow.__table__.insert().values(
                dataset=data.name, metric="validity", value=1.0, ts=2.0)
            assert conn.scalar(statement.returning(MetricRow.id)) > 42

        sqlite = create_engine(local_url)
        try:
            with sqlite.begin() as conn:
                conn.execute(update(MetricRow).where(MetricRow.id == 42).values(value=0.5))
            with pytest.raises(ValueError, match="metrics: данные конфликтуют"):
                import_sqlite(path, engine)
        finally:
            sqlite.dispose()
        with engine.connect() as conn:
            assert conn.scalar(select(MetricRow.value).where(MetricRow.id == 42)) == 1.0
    finally:
        engine.dispose()
