"""Transactional landing tables for PostgreSQL and SQLite."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
from datetime import date, datetime, time
from decimal import Decimal
from hashlib import sha256
import json
import math
from time import perf_counter

import numpy as np
import pandas as pd
from sqlalchemy import (JSON, Column, DateTime, Integer, MetaData, Table, Text,
                        create_engine, func, select)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from ..engine import Dataset
from .pipeline import QualityPipeline
from . import feedback

metadata = MetaData()
batches = Table(
    "dq_etl_batches", metadata,
    Column("dataset", Text, primary_key=True),
    Column("batch_id", Text, primary_key=True),
    Column("input_hash", Text, nullable=False),
    Column("report", JSON),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
)
events = Table(
    "dq_etl_events", metadata,
    Column("dataset", Text, primary_key=True),
    Column("event_key", Text, primary_key=True),
)
windows = Table(
    "dq_etl_drift_state", metadata,
    Column("dataset", Text, primary_key=True),
    Column("stream_key", Text, primary_key=True),
    Column("pending", JSON, nullable=False),
    Column("window_no", Integer, nullable=False),
    Column("profile_version", Text, nullable=False),
)


def _landing_table(name: str) -> Table:
    return Table(
        name, metadata,
        Column("dataset", Text, primary_key=True),
        Column("batch_id", Text, primary_key=True),
        Column("row_number", Integer, primary_key=True),
        Column("event_key", Text),
        Column("payload", JSON, nullable=False),
        Column("reasons", JSON, nullable=False),
    )


clean = _landing_table("dq_etl_clean")
quarantine = _landing_table("dq_etl_quarantine")


def _json_value(value):
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.datetime64):
        return _json_value(pd.Timestamp(value))
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value) if value.is_finite() else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(v) for v in value]
    return value


def _insert_once(connection, table, **values):
    insert = pg_insert if connection.dialect.name == "postgresql" else sqlite_insert
    return insert(table).values(**values).on_conflict_do_nothing()


class SQLLanding:
    """Commit receipts, rows, verdicts and stream state in one transaction."""

    def __init__(self, url: str):
        self.engine = create_engine(url, hide_parameters=True)
        if self.engine.dialect.name not in ("postgresql", "sqlite"):
            raise ValueError("приёмник ETL поддерживает PostgreSQL и SQLite")
        # Serialize first-time DDL across Kafka workers using the same database.
        with self.engine.begin() as conn:
            if conn.dialect.name == "postgresql":
                conn.execute(select(func.pg_advisory_xact_lock(426413204)))
            else:
                conn.exec_driver_sql("BEGIN IMMEDIATE")
            metadata.create_all(conn)

    def close(self) -> None:
        self.engine.dispose()

    def process(self, dataset: Dataset, batch_id: str, pipeline: QualityPipeline,
                *, event_keys: list[str] | None = None,
                stream_key: str | None = None, drift_window: int = 0,
                raw_records: list[dict] | None = None,
                input_errors: dict[int, str] | None = None) -> dict:
        started = perf_counter()
        if not batch_id or not dataset.name:
            raise ValueError("dataset и batch_id обязательны")
        if not dataset.records.columns.is_unique or any(
                not isinstance(c, str) for c in dataset.records.columns):
            raise ValueError("имена полей должны быть уникальными строками")
        if event_keys is not None and (len(event_keys) != len(dataset.records)
                                      or len(set(event_keys)) != len(event_keys)):
            raise ValueError("каждой записи потока нужен уникальный ключ")
        if drift_window < 0 or (drift_window and (
                stream_key is None or event_keys is None or pipeline.profile is None)):
            raise ValueError("окну дрейфа нужны поток, профиль и положительный размер")

        if raw_records is not None and len(raw_records) != len(dataset.records):
            raise ValueError("число исходных сообщений не совпадает с размером партии")
        input_errors = input_errors or {}
        if raw_records is None:
            payloads = [{c: _json_value(v) for c, v in zip(dataset.records.columns, row)}
                        for row in dataset.records.itertuples(index=False, name=None)]
        else:
            payloads = [_json_value(record) for record in raw_records]
        identity = {"payloads": payloads, "columns": list(dataset.records.columns),
                    "types": list(map(str, dataset.records.dtypes)), "events": event_keys,
                    "schema": asdict(dataset.schema) if dataset.schema else None}
        digest = sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                  allow_nan=False).encode()).hexdigest()
        key = {"dataset": dataset.name, "batch_id": batch_id}
        batch_where = (batches.c.dataset == dataset.name, batches.c.batch_id == batch_id)

        with self.engine.begin() as conn:
            reserve = _insert_once(conn, batches, **key, input_hash=digest)
            reserved = conn.scalar(reserve.returning(batches.c.batch_id))
            if reserved is None:
                saved = conn.execute(select(batches.c.input_hash, batches.c.report)
                                     .where(*batch_where)).one()
                if saved.input_hash != digest:
                    raise ValueError("batch_id уже использован для другой партии")
                return {**saved.report, "replayed": True}

            scope, revision, threshold = feedback.resolve(conn, pipeline, dataset.name)
            pipeline = pipeline.with_threshold(threshold)
            positions = list(range(len(payloads)))
            if event_keys is not None:
                insert = pg_insert if conn.dialect.name == "postgresql" else sqlite_insert
                inserted = set()
                for start in range(0, len(event_keys), 400):
                    claims = [{"dataset": dataset.name, "event_key": event}
                              for event in event_keys[start:start + 400]]
                    stmt = (insert(events).values(claims).on_conflict_do_nothing()
                            .returning(events.c.event_key))
                    inserted.update(conn.scalars(stmt))
                positions = [pos for pos, event in enumerate(event_keys) if event in inserted]
            valid = [pos for pos in positions if pos not in input_errors]
            selected = replace(dataset, records=dataset.records.iloc[valid].reset_index(drop=True))
            # Fully replayed Kafka polls can have a different batch boundary.
            decision = (pipeline.evaluate(selected, drift=not drift_window)
                        if positions or event_keys is None else None)
            if decision is not None and len(positions) > len(valid):
                result = decision.result
                metrics = result.metrics
                metrics.n_records = len(positions)
                bad_count = int(result.failed_mask.sum()) + len(positions) - len(valid)
                metrics.anomaly_rate = bad_count / len(positions)
                metrics.validity = 1 - metrics.anomaly_rate
                result.passed = False
                decision.accepted = pipeline.policy.accepts(result, pipeline.engine)
                decision.clean_mask[:] = decision.accepted
                if decision.accepted and pipeline.policy.mode == "quarantine":
                    decision.clean_mask &= ~result.failed_mask
            sampled = 0
            if decision and scope:
                signals = [(valid[int(v.record_id)], v) for v in decision.result.verdicts
                           if v.rule_id == "adaptive.isolation_forest" and v.score is not None]
                sampled = feedback.sample(conn, scope, revision, threshold, batch_id, signals)
            dataset_reasons = []
            row_reasons: dict[int, list[dict]] = {}
            clean_rows, bad_rows = [], []
            quarantine_counts: Counter[str] = Counter()
            if decision is not None:
                for verdict in decision.result.verdicts:
                    reason = {"rule": verdict.rule_id, "severity": verdict.severity.name,
                              "type": verdict.violation_type.value, "field": verdict.column,
                              "detail": verdict.detail, "score": _json_value(verdict.score)}
                    if verdict.record_id == "__dataset__":
                        dataset_reasons.append(reason)
                    else:
                        row_reasons.setdefault(int(verdict.record_id), []).append(reason)
                routing = {original: (bool(is_clean), row_reasons.get(pos, []))
                           for pos, (original, is_clean) in enumerate(zip(valid, decision.clean_mask))}
                for original in positions:
                    if original in input_errors:
                        is_clean = False
                        reasons = [{"rule": "etl.invalid_json", "severity": "ERROR",
                                    "detail": input_errors[original]}]
                    else:
                        is_clean, reasons = routing[original]
                    if not decision.accepted:
                        reasons = [*reasons, *dataset_reasons, {"rule": "etl.batch_rejected"}]
                    elif not is_clean and not reasons:
                        reasons = dataset_reasons
                    row = {**key, "row_number": original, "payload": payloads[original],
                           "event_key": event_keys[original] if event_keys is not None else None,
                           "reasons": reasons}
                    if is_clean:
                        clean_rows.append(row)
                    else:
                        bad_rows.append(row)
                        quarantine_counts.update({r["rule"] for r in reasons
                                                  if r["rule"] != "etl.batch_rejected"})
                for table, rows in ((clean, clean_rows), (quarantine, bad_rows)):
                    for start in range(0, len(rows), 1000):
                        conn.execute(table.insert(), rows[start:start + 1000])

            drift = []
            if drift_window and valid:
                drift = self._record_drift(
                    conn, selected.name, stream_key, drift_window,
                    [payloads[i] for i in valid], pipeline)
            report = {"accepted": decision.accepted if decision else True,
                      "mode": pipeline.policy.mode, "min_validity": pipeline.policy.min_validity,
                      "clean": len(clean_rows), "quarantine": len(bad_rows),
                      "duplicates": len(payloads) - len(positions),
                      "rules_version": pipeline.rules_version,
                      "threshold_revision": revision, "adaptive_threshold": threshold,
                      "feedback_enabled": bool(scope), "sampled": sampled,
                      "profile_version": pipeline.profile.version if pipeline.profile else None,
                      "metrics": _json_value(asdict(decision.result.metrics)) if decision else None,
                      "dataset_verdicts": dataset_reasons, "drift_windows": drift,
                      "quarantine_by_rule": dict(quarantine_counts),
                      "elapsed_ms": round((perf_counter() - started) * 1000, 3)}
            conn.execute(batches.update().where(*batch_where).values(report=report))
            return {**report, "replayed": False}

    def _record_drift(self, conn, dataset: str, stream_key: str, size: int,
                      payloads: list[dict], pipeline: QualityPipeline) -> list[dict]:
        profile = pipeline.profile
        conn.execute(_insert_once(conn, windows, dataset=dataset, stream_key=stream_key,
                                  pending=[], window_no=0, profile_version=profile.version))
        where = (windows.c.dataset == dataset, windows.c.stream_key == stream_key)
        state = conn.execute(select(windows).where(*where).with_for_update()).one()
        pending = state.pending if state.profile_version == profile.version else []
        pending = pending + payloads
        number = state.window_no
        reports = []
        complete = len(pending) // size
        for start in range(0, complete * size, size):
            number += 1
            frame = pd.DataFrame.from_records(pending[start:start + size])
            verdicts, metrics = pipeline.engine.statistical.run(
                Dataset(frame, name=dataset), profile.context)
            reports.append({"number": number, "records": size,
                            "metrics": _json_value(metrics.drift),
                            "drifted": [v.column for v in verdicts]})
        conn.execute(windows.update().where(*where).values(
            pending=pending[complete * size:], window_no=number, profile_version=profile.version))
        return reports
