from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from time import perf_counter

from sqlalchemy import MetaData, Table, create_engine, func, inspect, select, text, tuple_
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine, make_url

from ..etl.feedback import catalog
from ..etl.review import reviews
from ..storage.models import Base

_lock = "SELECT pg_advisory_xact_lock(426413204)"
_ledger = "dq_schema_migrations"
_tables = set(catalog.tables) | set(Base.metadata.tables) | set(reviews.metadata.tables) | {"dq_etl_release_receipts"}
_legacy_nullable = {"verdicts": {"score", "context"}}


def postgres_engine(raw_url: str) -> Engine:
    url = make_url(raw_url)
    if url.drivername == "postgresql":
        url = url.set(drivername="postgresql+psycopg")
    if url.drivername != "postgresql+psycopg":
        raise ValueError("укажите URL PostgreSQL с драйвером psycopg")
    return create_engine(url, hide_parameters=True, pool_pre_ping=True)


def upgrade(engine: Engine) -> list[str]:
    migrations = sorted(files("dq_controller.db").joinpath("migrations").iterdir(),
                        key=lambda script: script.name)
    applied = []
    with engine.begin() as conn:
        conn.exec_driver_sql(_lock)
        conn.exec_driver_sql(f"""
            CREATE TABLE IF NOT EXISTS {_ledger} (
                version text PRIMARY KEY,
                sha256 char(64) NOT NULL,
                applied_at timestamptz NOT NULL DEFAULT current_timestamp
            )
        """)
        previous = dict(conn.exec_driver_sql(f"SELECT version, sha256 FROM {_ledger}").all())
        supplied = {script.name for script in migrations if script.name.endswith(".sql")}
        if previous.keys() - supplied:
            raise ValueError("целевая БД содержит неизвестные версии миграций")
        for script in migrations:
            if script.name not in supplied:
                continue
            sql = script.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
            checksum = sha256(sql.encode("utf-8")).hexdigest()
            if script.name in previous:
                if previous[script.name] != checksum:
                    raise ValueError(f"изменилась контрольная сумма {script.name}")
                continue
            conn.exec_driver_sql(sql)
            conn.execute(text(f"INSERT INTO {_ledger} (version, sha256) VALUES (:version, :hash)"),
                         {"version": script.name, "hash": checksum})
            applied.append(script.name)
    return applied


def _utc(value):
    if isinstance(value, datetime) and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _copy_table(source, target, name: str, page_size: int) -> dict:
    src = Table(name, MetaData(), autoload_with=source)
    dst = Table(name, MetaData(), autoload_with=target)
    columns = set(src.c.keys())
    target_columns = set(dst.c.keys())
    key = list(dst.primary_key.columns.keys())
    if (not key or list(src.primary_key.columns.keys()) != key or columns - target_columns
            or target_columns - columns - _legacy_nullable.get(name, set())):
        raise ValueError(f"{name}: исходная и целевая схемы несовместимы")

    before = target.scalar(select(func.count()).select_from(dst))
    expected = source.scalar(select(func.count()).select_from(src))
    key_columns = tuple_(*(dst.c[col] for col in key))
    copied = checked = 0
    for partition in source.execute(select(src).order_by(*(src.c[c] for c in key))).mappings().partitions(page_size):
        rows = [{col: _utc(raw.get(col)) for col in dst.c.keys()} for raw in partition]
        batch = {tuple(row[col] for col in key): row for row in rows}
        command = insert(dst).values(rows).on_conflict_do_nothing(index_elements=key)
        copied += len(target.execute(command.returning(*dst.primary_key.columns)).all())
        stored = target.execute(select(dst).where(key_columns.in_(list(batch)))).mappings()
        reconciled = {tuple(row[col] for col in key): dict(row) for row in stored}
        if reconciled != batch:
            raise ValueError(f"{name}: данные конфликтуют или изменились после записи")
        checked += len(rows)
    after = target.scalar(select(func.count()).select_from(dst))
    if checked != expected or after != before + copied:
        raise ValueError(f"{name}: строк SQLite {expected}, сверено {checked}, "
                         f"цель до {before}, после {after}, вставлено {copied}")
    if key == ["id"] and copied:
        sequence = target.scalar(text("SELECT pg_get_serial_sequence(:table, 'id')"), {"table": name})
        if sequence:
            highest = target.scalar(select(func.max(dst.c.id))) or 0
            previous = target.scalar(text("SELECT pg_sequence_last_value(CAST(:seq AS regclass))"),
                                     {"seq": sequence}) or 0
            # pg_get_serial_sequence returns a schema-qualified, quoted identifier.
            target.exec_driver_sql(f"ALTER SEQUENCE {sequence} RESTART WITH {max(highest, previous) + 1}")
    return {"table": name, "source": expected, "target_before": before, "target_after": after,
            "inserted": copied, "matched": checked - copied}


def import_sqlite(path: Path, target: Engine, page_size: int = 500) -> dict:
    if not path.is_file() or not 1 <= page_size <= 1000:
        raise ValueError("нужен существующий файл SQLite и размер порции от 1 до 1000")
    source = create_engine("sqlite:///" + path.resolve().as_uri() + "?mode=ro&uri=true")
    started = perf_counter()
    size_before = path.stat().st_size
    size_sql = "SELECT pg_database_size(current_database())"
    try:
        with source.connect() as src, target.begin() as dst:
            src.exec_driver_sql("BEGIN")
            dst.exec_driver_sql(_lock)
            source_names = set(inspect(src).get_table_names())
            names = sorted(source_names & _tables)
            if not names:
                raise ValueError("в SQLite не найдены служебные таблицы DQ-Controller")
            target_names = set(inspect(dst).get_table_names())
            if _ledger not in target_names or set(names) - target_names:
                raise ValueError("выполните обновление целевой схемы перед переносом данных")

            target_before = dst.exec_driver_sql(size_sql).scalar_one()
            for name in names:
                identifier = dst.dialect.identifier_preparer.quote(name)
                dst.exec_driver_sql(f"LOCK TABLE {identifier} IN SHARE ROW EXCLUSIVE MODE")
            tables = [_copy_table(src, dst, name, page_size) for name in names]
        with target.connect() as conn:
            target_after = conn.exec_driver_sql(size_sql).scalar_one()
    finally:
        source.dispose()

    return {"tables": tables, "skipped_source_tables": sorted(source_names - _tables),
            "source_db_bytes": size_before, "target_db_bytes_before": target_before,
            "target_db_bytes_after": target_after, "elapsed_s": round(perf_counter() - started, 6)}
