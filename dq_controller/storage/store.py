"""MetadataStore — доступ к хранилищу метаданных качества.

URLs: postgresql+psycopg://... in Compose and sqlite:///dq.db for local use.
PostgreSQL deployment and legacy data transfer use dq_controller.db.
"""
from __future__ import annotations

import math
import time
from typing import Any, Sequence

from sqlalchemy import create_engine, func, inspect, select, text
from sqlalchemy.orm import Session

from ..engine.types import QualityMetrics, Verdict
from .models import (AlertRow, Base, FeedbackRow, MetricRow, RuleVersionRow,
                     VerdictRow)


class MetadataStore:
    def __init__(self, url: str = "sqlite:///dq_metadata.db"):
        self.engine = create_engine(url, future=True)
        Base.metadata.create_all(self.engine)
        self._migrate()

    def _migrate(self) -> None:
        """Лёгкая автомиграция: create_all не добавляет колонки в уже
        существующие таблицы — добавляем недостающие через ALTER TABLE
        (работает и на SQLite, и на PostgreSQL)."""
        existing = {c["name"] for c in inspect(self.engine)
                    .get_columns(VerdictRow.__tablename__)}
        wanted = {c.name: c for c in VerdictRow.__table__.columns}
        with self.engine.begin() as conn:
            for name, col in wanted.items():
                if name in existing:
                    continue
                ctype = col.type.compile(self.engine.dialect)
                conn.execute(text(
                    f"ALTER TABLE {VerdictRow.__tablename__} "
                    f"ADD COLUMN {name} {ctype}"))

    # вердикты (V)
    def save_verdicts(self, dataset: str, verdicts: Sequence[Verdict],
                      limit: int | None = 10000) -> int:
        rows = [VerdictRow(
            verdict_id=v.verdict_id, dataset=dataset, record_id=str(v.record_id),
            rule_id=v.rule_id, status=v.status.value, severity=int(v.severity),
            violation_type=v.violation_type.value, column_name=v.column,
            detail=v.detail, score=v.score, context=v.context or None, ts=v.ts)
            for v in (verdicts[:limit] if limit else verdicts)]
        with Session(self.engine) as s:
            s.add_all(rows)
            s.commit()
        return len(rows)

    # метрики (Q -> M)
    def save_metrics(self, m: QualityMetrics) -> int:
        ts = time.time()
        rows = [MetricRow(dataset=m.dataset, metric="validity", value=m.validity, ts=ts),
                MetricRow(dataset=m.dataset, metric="anomaly_rate",
                          value=m.anomaly_rate, ts=ts),
                MetricRow(dataset=m.dataset, metric="n_records",
                          value=float(m.n_records), ts=ts)]
        rows += [MetricRow(dataset=m.dataset, metric="completeness",
                           column_name=c, value=v, ts=ts)
                 for c, v in m.completeness.items()]
        rows += [MetricRow(dataset=m.dataset, metric="drift_D", column_name=c,
                           value=r["D"], ts=ts)
                 for c, r in m.drift.items()
                 if r.get("D") is not None and math.isfinite(r["D"])]
        with Session(self.engine) as s:
            s.add_all(rows)
            s.commit()
        return len(rows)

    def metric_history(self, dataset: str, metric: str) -> list[tuple[float, float]]:
        with Session(self.engine) as s:
            q = select(MetricRow.ts, MetricRow.value).where(
                MetricRow.dataset == dataset, MetricRow.metric == metric
            ).order_by(MetricRow.ts)
            return [(ts, value) for ts, value in s.execute(q)
                    if value is not None and math.isfinite(value)]

    # версии правил (RuleSet)
    def save_rule_version(self, rule_id: str, document: dict[str, Any]) -> int:
        with Session(self.engine) as s:
            cur = s.execute(select(func.max(RuleVersionRow.version)).where(
                RuleVersionRow.rule_id == rule_id)).scalar() or 0
            s.query(RuleVersionRow).filter_by(rule_id=rule_id, active=True) \
                .update({"active": False})
            s.add(RuleVersionRow(rule_id=rule_id, version=cur + 1,
                                 document=document, active=True))
            s.commit()
            return cur + 1

    # обратная связь (контур F_a)
    def add_feedback(self, verdict_id: str, dataset: str, score: float,
                     is_true_positive: bool, labeled_by: str = "expert") -> None:
        with Session(self.engine) as s:
            s.add(FeedbackRow(verdict_id=verdict_id, dataset=dataset,
                              score=score, is_true_positive=is_true_positive,
                              labeled_by=labeled_by))
            s.commit()

    def feedback_items(self, dataset: str) -> list[tuple[float, bool]]:
        with Session(self.engine) as s:
            q = select(FeedbackRow.score, FeedbackRow.is_true_positive).where(
                FeedbackRow.dataset == dataset)
            return [(r[0], r[1]) for r in s.execute(q)]

    # оповещения (A)
    def add_alert(self, dataset: str, metric: str, value: float,
                  threshold: float, channel: str = "webhook") -> int:
        with Session(self.engine) as s:
            row = AlertRow(dataset=dataset, metric=metric, value=value,
                           threshold=threshold, channel=channel)
            s.add(row)
            s.flush()
            key = row.id
            s.commit()
            return key

    def mark_delivered(self, key: int) -> None:
        with Session(self.engine) as s:
            s.query(AlertRow).filter_by(id=key).update({"delivered": True})
            s.commit()

    def pending_alerts(self) -> list[AlertRow]:
        with Session(self.engine) as s:
            return list(s.query(AlertRow).filter_by(delivered=False).all())
