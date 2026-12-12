"""Durable delivery of late quarantine releases to a downstream SQL table."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
from time import time as clock

from sqlalchemy import (JSON, Column, Date, DateTime, Float, Index, Integer,
                        MetaData, Numeric, Table, Text, Time, and_, func,
                        inspect, select, tuple_)
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import DBAPIError, DataError, IntegrityError, SQLAlchemyError, StatementError
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from .sql import _insert_once, clean, metadata

outbox = Table(
    "dq_etl_release_outbox", metadata,
    Column("action_id", Text, primary_key=True),
    Column("row_number", Integer, primary_key=True),
    Column("dataset", Text, nullable=False),
    Column("batch_id", Text, nullable=False),
    Column("payload", JSON, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("attempts", Integer, nullable=False, server_default="0"),
    Column("next_attempt", Float, nullable=False, server_default="0"),
    Column("delivered_at", DateTime(timezone=True)),
    Column("last_error", Text),
)
Index("ix_dq_release_delivery", outbox.c.dataset, outbox.c.delivered_at,
      outbox.c.next_attempt, outbox.c.created_at)

routes = Table(
    "dq_etl_release_routes", metadata,
    Column("dataset", Text, primary_key=True),
    Column("destination", Text, nullable=False),
)


def ensure_outbox(conn: Connection) -> None:
    inspector = inspect(conn)
    if not inspector.has_table(outbox.name) or not inspector.has_table(routes.name):
        if conn.dialect.name == "postgresql":
            conn.execute(select(func.pg_advisory_xact_lock(426413204)))
        outbox.create(conn, checkfirst=True)
        routes.create(conn, checkfirst=True)


def enqueue_from_reviews(conn: Connection, reviews: Table, *, action_id: str | None = None,
                         dataset: str | None = None) -> int:
    """Snapshot released payloads in the same transaction as the decision."""
    joined = reviews.join(clean, and_(
        reviews.c.dataset == clean.c.dataset, reviews.c.batch_id == clean.c.batch_id,
        reviews.c.row_number == clean.c.row_number,
    ))
    source = select(reviews.c.action_id, clean.c.row_number, clean.c.dataset,
                    clean.c.batch_id, clean.c.payload).select_from(joined).where(
        reviews.c.decision == "released")
    if action_id is not None:
        source = source.where(reviews.c.action_id == action_id)
    if dataset is not None:
        source = source.where(reviews.c.dataset == dataset)
    insert = pg_insert if conn.dialect.name == "postgresql" else sqlite_insert
    statement = insert(outbox).from_select(
        ["action_id", "row_number", "dataset", "batch_id", "payload"], source,
    ).on_conflict_do_nothing(index_elements=[outbox.c.action_id, outbox.c.row_number])
    return conn.execute(statement).rowcount


def delivery_counts(engine: Engine, dataset: str, batch_id: str) -> dict[str, int]:
    with engine.connect() as conn:
        if not inspect(conn).has_table(outbox.name):
            return {}
        query = select(
            func.count().filter(outbox.c.delivered_at.is_not(None)),
            func.count().filter(and_(outbox.c.delivered_at.is_(None), outbox.c.last_error.is_(None))),
            func.count().filter(and_(outbox.c.delivered_at.is_(None), outbox.c.last_error.is_not(None))),
        ).where(outbox.c.dataset == dataset, outbox.c.batch_id == batch_id)
        return dict(zip(("delivered", "pending", "retry"), conn.execute(query).one()))


@dataclass(frozen=True)
class DeliveryResult:
    delivered: int
    retry: int


@dataclass(frozen=True)
class DeliveryItem:
    action_id: str
    row_number: int
    payload: dict
    attempts: int

    @property
    def key(self) -> tuple[str, int]:
        return self.action_id, self.row_number


class ReleaseDelivery:
    """At-least-once attempts with target-side idempotence."""

    def __init__(self, source: Engine, target: Engine, table: str,
                 columns: dict[str, str], *, schema: str | None = None):
        if source.dialect.name not in ("sqlite", "postgresql") or target.dialect.name not in (
                "sqlite", "postgresql"):
            raise ValueError("доставка поддерживает PostgreSQL и SQLite")
        if not columns or table.startswith("dq_etl_"):
            raise ValueError("укажите прикладную таблицу и соответствие столбцов")
        self.source = source
        self.target = target
        self.table = Table(table, MetaData(), schema=schema, autoload_with=target)
        self.columns = columns.copy()
        url = target.url
        database = url.database
        if target.dialect.name == "sqlite" and database not in (None, ":memory:"):
            database = str(Path(database).resolve())
        destination = (url.get_backend_name(), url.host, url.port, database,
                       schema or inspect(target).default_schema_name, table)
        self.destination = sha256(json.dumps(destination).encode()).hexdigest()
        self.receipts = Table(
            "dq_etl_release_receipts", MetaData(),
            Column("action_id", Text, primary_key=True),
            Column("row_number", Integer, primary_key=True),
            Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
            schema=schema,
        )
        with target.begin() as conn:
            if conn.dialect.name == "postgresql":
                conn.execute(select(func.pg_advisory_xact_lock(426413205)))
            else:
                conn.exec_driver_sql("BEGIN IMMEDIATE")
            self.receipts.create(conn, checkfirst=True)

    def run(self, dataset: str, *, limit: int = 200) -> DeliveryResult:
        if not dataset or not 1 <= limit <= 500:
            raise ValueError("укажите набор данных и лимит от 1 до 500 записей")
        with self.source.begin() as conn:
            if conn.dialect.name == "sqlite":
                conn.exec_driver_sql("BEGIN IMMEDIATE")
            ensure_outbox(conn)
            conn.execute(_insert_once(conn, routes, dataset=dataset, destination=self.destination))
            route = conn.scalar(select(routes.c.destination).where(routes.c.dataset == dataset))
            if route != self.destination:
                raise ValueError("для этого набора уже настроен другой приёмник доставки")
            queued = select(outbox.c.action_id, outbox.c.row_number, outbox.c.payload,
                            outbox.c.attempts).where(
                outbox.c.dataset == dataset, outbox.c.delivered_at.is_(None),
                outbox.c.next_attempt <= clock(),
            ).order_by(outbox.c.next_attempt, outbox.c.created_at, outbox.c.action_id,
                       outbox.c.row_number).limit(limit)
            items = [DeliveryItem(*row) for row in conn.execute(queued)]

        failures = []
        delivered = []
        if items:
            try:
                self._write(items)
            except (SQLAlchemyError, ValueError, KeyError, InvalidOperation) as exc:
                if isinstance(exc, (ValueError, KeyError, InvalidOperation, IntegrityError, DataError)) or (
                        isinstance(exc, StatementError) and not isinstance(exc, DBAPIError)):
                    # A bad row cannot block the rest of the queue.
                    for item in items:
                        try:
                            self._write([item])
                        except (SQLAlchemyError, ValueError, KeyError, InvalidOperation) as row_error:
                            failures.append((item, type(row_error).__name__))
                        else:
                            delivered.append(item)
                else:
                    failures.extend((item, type(exc).__name__) for item in items)
            else:
                delivered = items

        self._acknowledge(delivered, failures)
        return DeliveryResult(len(delivered), len(failures))

    def _record(self, payload: dict) -> dict:
        record = {}
        for destination, source in self.columns.items():
            value = payload[source]
            col_type = self.table.c[destination].type
            if isinstance(value, str):
                if isinstance(col_type, DateTime):
                    value = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
                elif isinstance(col_type, Date):
                    value = date.fromisoformat(value)
                elif isinstance(col_type, Time):
                    value = time.fromisoformat(value)
                elif isinstance(col_type, Numeric):
                    value = Decimal(value)
            record[destination] = value
        return record

    def _write(self, items: list[DeliveryItem]) -> None:
        with self.target.begin() as conn:
            insert = pg_insert if conn.dialect.name == "postgresql" else sqlite_insert
            claimed = set()
            for start in range(0, len(items), 400):
                values = [{"action_id": item.action_id, "row_number": item.row_number}
                          for item in items[start:start + 400]]
                query = insert(self.receipts).values(values).on_conflict_do_nothing(
                    index_elements=[self.receipts.c.action_id, self.receipts.c.row_number],
                ).returning(self.receipts.c.action_id, self.receipts.c.row_number)
                claimed.update(tuple(row) for row in conn.execute(query))
            rows = [self._record(item.payload) for item in items if item.key in claimed]
            if rows:
                conn.execute(self.table.insert(), rows)

    def _acknowledge(self, delivered: list[DeliveryItem],
                     failures: list[tuple[DeliveryItem, str]]) -> None:
        with self.source.begin() as conn:
            for start in range(0, len(delivered), 400):
                keys = [item.key for item in delivered[start:start + 400]]
                conn.execute(outbox.update().where(
                    tuple_(outbox.c.action_id, outbox.c.row_number).in_(keys),
                    outbox.c.delivered_at.is_(None),
                ).values(delivered_at=func.now(), last_error=None))
            for item, error in failures:
                conn.execute(outbox.update().where(
                    outbox.c.action_id == item.action_id, outbox.c.row_number == item.row_number,
                    outbox.c.delivered_at.is_(None), outbox.c.attempts == item.attempts,
                ).values(attempts=item.attempts + 1,
                         next_attempt=clock() + min(300, 2 ** min(item.attempts + 1, 9)),
                         last_error=error))
