"""Review and release quarantined ETL records without changing the audit copy."""
from __future__ import annotations

from dataclasses import dataclass
import json
from uuid import uuid4

import pandas as pd
from sqlalchemy import (JSON, Column, DateTime, Integer, Table, Text, and_, func,
                        inspect, literal, select, true)
from sqlalchemy.engine import Connection, Engine

from ..engine import Dataset
from ..engine.types import ViolationType
from .delivery import enqueue_from_reviews, ensure_outbox
from .pipeline import QualityPipeline
from .sql import batches, clean, metadata, quarantine

actions = Table(
    "dq_etl_quarantine_actions", metadata,
    Column("action_id", Text, primary_key=True),
    Column("dataset", Text, nullable=False),
    Column("batch_id", Text, nullable=False),
    Column("decision", Text, nullable=False),
    Column("reviewer", Text, nullable=False),
    Column("justification", Text, nullable=False),
    Column("selection", JSON, nullable=False),
    Column("row_count", Integer, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)
reviews = Table(
    "dq_etl_quarantine_reviews", metadata,
    Column("dataset", Text, primary_key=True),
    Column("batch_id", Text, primary_key=True),
    Column("row_number", Integer, primary_key=True),
    Column("action_id", Text, nullable=False),
    Column("decision", Text, nullable=False),
)


@dataclass(frozen=True)
class ReviewFilter:
    rule: str | None = None
    status: str = "pending"
    batch_only: bool = False
    exclusive: bool = False
    row_number: int | None = None

    def __post_init__(self) -> None:
        if self.status not in ("pending", "released", "rejected", "all"):
            raise ValueError("неизвестный статус разбора")


class QuarantineReview:
    """Read quarantine in pages and record decisions in one SQL transaction."""

    def __init__(self, engine: Engine):
        self.engine = engine

    @staticmethod
    def _conditions(conn: Connection, dataset: str, batch_id: str,
                    flags: ReviewFilter, *, has_reviews: bool):
        conditions = [quarantine.c.dataset == dataset, quarantine.c.batch_id == batch_id]
        if flags.row_number is not None:
            conditions.append(quarantine.c.row_number == flags.row_number)
        if flags.rule or flags.batch_only:
            reasons, rule = QuarantineReview._reason_rows(conn)
            query = select(literal(1)).select_from(reasons).correlate(quarantine)
            if flags.rule:
                conditions.append(query.where(rule == flags.rule).exists())
                if flags.exclusive:
                    conditions.append(~query.where(
                        rule != flags.rule, rule != "etl.batch_rejected").exists())
            if flags.batch_only:
                conditions.extend([
                    query.where(rule == "etl.batch_rejected").exists(),
                    ~query.where(rule != "etl.batch_rejected").exists(),
                ])
        if has_reviews:
            if flags.status == "pending":
                conditions.append(reviews.c.decision.is_(None))
            elif flags.status != "all":
                conditions.append(reviews.c.decision == flags.status)
        elif flags.status not in ("pending", "all"):
            conditions.append(literal(False))
        return conditions

    @staticmethod
    def _reason_rows(conn: Connection):
        if conn.dialect.name == "postgresql":
            reasons = func.json_array_elements(quarantine.c.reasons).table_valued("value")
            return reasons, func.json_extract_path_text(reasons.c.value, "rule")
        reasons = func.json_each(quarantine.c.reasons).table_valued("value")
        return reasons, func.json_extract(reasons.c.value, "$.rule")

    def historical_rule_counts(self, dataset: str, batch_id: str) -> dict[str, int]:
        with self.engine.connect() as conn:
            reasons, rule = self._reason_rows(conn)
            query = select(rule, func.count(func.distinct(quarantine.c.row_number))).select_from(
                quarantine.join(reasons, true())
            ).where(quarantine.c.dataset == dataset, quarantine.c.batch_id == batch_id,
                    rule.is_not(None), rule != "etl.batch_rejected").group_by(rule)
            return dict(conn.execute(query).all())

    @staticmethod
    def _join():
        return quarantine.outerjoin(reviews, and_(
            quarantine.c.dataset == reviews.c.dataset,
            quarantine.c.batch_id == reviews.c.batch_id,
            quarantine.c.row_number == reviews.c.row_number,
        ))

    def page(self, dataset: str, batch_id: str, flags: ReviewFilter,
             *, limit: int = 50, offset: int = 0) -> tuple[int, list[dict]]:
        if not 1 <= limit <= 200 or offset < 0:
            raise ValueError("недопустимые параметры страницы")
        with self.engine.connect() as conn:
            has_reviews = inspect(conn).has_table(reviews.name)
            source = self._join() if has_reviews else quarantine
            status = (func.coalesce(reviews.c.decision, "pending")
                      if has_reviews else literal("pending"))
            columns = [quarantine.c.row_number, quarantine.c.payload,
                       quarantine.c.reasons, quarantine.c.event_key, status.label("status")]
            if has_reviews:
                columns.append(reviews.c.action_id)
            where = self._conditions(conn, dataset, batch_id, flags, has_reviews=has_reviews)
            count = conn.scalar(select(func.count()).select_from(source).where(*where))
            query = select(*columns).select_from(source).where(*where).order_by(
                quarantine.c.row_number).offset(offset).limit(limit)
            return count, [dict(row) for row in conn.execute(query).mappings()]

    def correction_template(self, dataset: str, batch_id: str, flags: ReviewFilter) -> list[dict]:
        """Export a pending group, bounded for interactive JSON correction."""
        if flags.status != "pending":
            raise ValueError("выберите записи к разбору")
        with self.engine.connect() as conn:
            has_reviews = inspect(conn).has_table(reviews.name)
            source = self._join() if has_reviews else quarantine
            where = self._conditions(conn, dataset, batch_id, flags, has_reviews=has_reviews)
            query = select(quarantine.c.row_number, quarantine.c.payload).select_from(
                source).where(*where).order_by(quarantine.c.row_number).limit(5001)
            rows = [dict(row) for row in conn.execute(query).mappings()]
        if not rows or len(rows) > 5000:
            raise ValueError("для шаблона группы выберите от 1 до 5000 записей")
        return rows

    def released_payload(self, dataset: str, batch_id: str, row_number: int) -> dict | None:
        with self.engine.connect() as conn:
            return conn.scalar(select(clean.c.payload).where(
                clean.c.dataset == dataset, clean.c.batch_id == batch_id,
                clean.c.row_number == row_number))

    def history(self, dataset: str, batch_id: str) -> list[dict]:
        with self.engine.connect() as conn:
            if not inspect(conn).has_table(actions.name):
                return []
            query = select(actions).where(
                actions.c.dataset == dataset, actions.c.batch_id == batch_id
            ).order_by(actions.c.created_at.desc(), actions.c.action_id).limit(30)
            return [dict(row) for row in conn.execute(query).mappings()]

    def counts(self, dataset: str, batch_id: str) -> dict[str, int]:
        with self.engine.connect() as conn:
            if not inspect(conn).has_table(reviews.name):
                return {}
            return dict(conn.execute(select(reviews.c.decision, func.count()).where(
                reviews.c.dataset == dataset, reviews.c.batch_id == batch_id
            ).group_by(reviews.c.decision)).all())

    @staticmethod
    def _lock_batch(conn: Connection, dataset: str, batch_id: str) -> dict:
        if conn.dialect.name == "sqlite":
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        report = conn.scalar(select(batches.c.report).where(
            batches.c.dataset == dataset, batches.c.batch_id == batch_id).with_for_update())
        if not report:
            raise ValueError("партия не найдена")
        if not inspect(conn).has_table(actions.name):
            # Existing databases may predate the review tables. Serialize the
            # first DDL even when reviewers start with different batches.
            if conn.dialect.name == "postgresql":
                conn.execute(select(func.pg_advisory_xact_lock(426413204)))
            actions.create(conn, checkfirst=True)
            reviews.create(conn, checkfirst=True)
        ensure_outbox(conn)
        return report

    @staticmethod
    def _action(conn: Connection, dataset: str, batch_id: str, decision: str,
                reviewer: str, justification: str, selection: dict, count: int) -> str:
        identifier = uuid4().hex
        conn.execute(actions.insert().values(
            action_id=identifier, dataset=dataset, batch_id=batch_id, decision=decision,
            reviewer=reviewer, justification=justification, selection=selection, row_count=count,
        ))
        return identifier

    @staticmethod
    def _notes(reviewer: str, justification: str) -> tuple[str, str]:
        reviewer, justification = reviewer.strip(), justification.strip()
        if not reviewer or not 1 <= len(justification) <= 2000:
            raise ValueError("укажите оператора и обоснование длиной до 2000 символов")
        return reviewer, justification

    def decide(self, dataset: str, batch_id: str, flags: ReviewFilter, decision: str,
               *, expected: int, reviewer: str, justification: str) -> str:
        """Apply one exception/rejection to the pending rows matching the filter."""
        if flags.status != "pending" or decision not in ("released", "rejected"):
            raise ValueError("решение применяется только к неразобранным записям")
        reviewer, justification = self._notes(reviewer, justification)
        with self.engine.begin() as conn:
            report = self._lock_batch(conn, dataset, batch_id)
            source = self._join()
            where = self._conditions(conn, dataset, batch_id, flags, has_reviews=True)
            count = conn.scalar(select(func.count()).select_from(source).where(*where))
            if not count or count != expected:
                raise ValueError("выборка изменилась. Обновите список и подтвердите решение снова")

            if decision == "released":
                broken_schema = any(
                    v.get("type") == ViolationType.SCHEMA_VIOLATION.value
                    and v.get("severity") in ("ERROR", "CRITICAL")
                    for v in report.get("dataset_verdicts", ())
                )
                malformed = self._conditions(conn, dataset, batch_id,
                                             ReviewFilter(rule="etl.invalid_json"),
                                             has_reviews=True)
                malformed_selected = conn.scalar(select(literal(1)).select_from(source)
                                                  .where(*where, *malformed).limit(1))
                if broken_schema or malformed_selected:
                    raise ValueError("ошибки формата или схемы требуют исправления и перепроверки")
                columns = ["dataset", "batch_id", "row_number", "event_key", "payload", "reasons"]
                payloads = select(*(quarantine.c[name] for name in columns)).select_from(source).where(*where)
                conn.execute(clean.insert().from_select(columns, payloads))

            action_id = self._action(conn, dataset, batch_id, decision, reviewer, justification,
                                     {"rule": flags.rule, "batch_only": flags.batch_only,
                                      "row_number": flags.row_number, "exclusive": flags.exclusive,
                                      "mode": "manual"}, count)
            selected = select(quarantine.c.dataset, quarantine.c.batch_id, quarantine.c.row_number,
                              literal(action_id), literal(decision)).select_from(source).where(*where)
            conn.execute(reviews.insert().from_select(
                ["dataset", "batch_id", "row_number", "action_id", "decision"], selected))
            if decision == "released":
                enqueue_from_reviews(conn, reviews, action_id=action_id)
            return action_id

    def correct(self, dataset: str, batch_id: str, corrections: dict[int, dict],
                pipeline: QualityPipeline, *, reviewer: str, justification: str) -> str:
        """Revalidate corrected rows as a group before loading them."""
        reviewer, justification = self._notes(reviewer, justification)
        if not 1 <= len(corrections) <= 5000 or any(
                type(n) is not int or n < 0 or not isinstance(row, dict)
                for n, row in corrections.items()):
            raise ValueError("требуется от 1 до 5000 исправленных записей с номерами строк")
        json.dumps(corrections, allow_nan=False)
        with self.engine.begin() as conn:
            report = self._lock_batch(conn, dataset, batch_id)
            profile_version = pipeline.profile.version if pipeline.profile else None
            if (report["rules_version"], report["profile_version"]) != (pipeline.rules_version,
                                                                        profile_version):
                raise ValueError("для перепроверки нужны исходные версии правил и эталона")
            positions = sorted(corrections)
            originals = {}
            where = self._conditions(conn, dataset, batch_id, ReviewFilter(status="pending"),
                                     has_reviews=True)
            for start in range(0, len(positions), 400):
                query = select(quarantine).select_from(self._join()).where(
                    *where, quarantine.c.row_number.in_(positions[start:start + 400]))
                originals.update({row["row_number"]: row for row in conn.execute(query).mappings()})
            if len(originals) != len(positions):
                raise ValueError("файл содержит отсутствующие или уже разобранные строки")
            corrected = {}
            for n in positions:
                original = originals[n]
                malformed = any(r.get("rule") == "etl.invalid_json" for r in original["reasons"])
                payload = {} if malformed else original["payload"]
                corrected[n] = {**payload, **corrections[n]}
            frame = pd.DataFrame(corrected[n] for n in positions)
            pipeline = pipeline.with_threshold(report.get("adaptive_threshold"))
            result = pipeline.evaluate(Dataset(frame, name=dataset), drift=False)
            invalid = [positions[i] for i, bad in enumerate(result.result.failed_mask) if bad]
            if invalid or not result.accepted:
                examples = ", ".join(map(str, invalid[:10]))
                raise ValueError(f"перепроверка не пройдена: {len(invalid)} строк. Номера: {examples}")
            action_id = self._action(conn, dataset, batch_id, "released", reviewer,
                                     justification, {"mode": "corrected"}, len(positions))
            conn.execute(clean.insert(), [
                {**originals[n], "payload": corrected[n]} for n in positions
            ])
            conn.execute(reviews.insert(), [
                {"dataset": dataset, "batch_id": batch_id, "row_number": n,
                 "action_id": action_id, "decision": "released"} for n in positions
            ])
            enqueue_from_reviews(conn, reviews, action_id=action_id)
            return action_id
