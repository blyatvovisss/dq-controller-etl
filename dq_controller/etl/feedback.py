"""Expert sampling and append-only thresholds for a single model and ruleset."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import time

import numpy as np
from sqlalchemy import (Boolean, Column, Float, Integer, JSON, MetaData, Table,
                        Text, and_, func, inspect, select)
from sqlalchemy.exc import IntegrityError

from ..engine import AdaptiveLevel

catalog = MetaData()


def _scope():
    return [Column(k, Text, primary_key=True) for k in ("dataset", "profile_version", "rules_version")]


samples = Table("dq_feedback_samples", catalog, *_scope(),
                Column("batch_id", Text, primary_key=True),
                Column("row_number", Integer, primary_key=True),
                Column("revision", Integer, nullable=False),
                Column("threshold", Float, nullable=False),
                Column("score", Float, nullable=False),
                Column("source", Text, nullable=False),
                Column("features", JSON, nullable=False),
                Column("label", Boolean), Column("operator", Text), Column("labeled_at", Float))
versions = Table("dq_threshold_versions", catalog, *_scope(),
                 Column("revision", Integer, primary_key=True),
                 Column("threshold", Float, nullable=False),
                 Column("operator", Text, nullable=False),
                 Column("published_at", Float, nullable=False),
                 Column("evidence", JSON, nullable=False))


@dataclass(frozen=True)
class Scope:
    dataset: str
    profile_version: str
    rules_version: str

    def where(self, table):
        return and_(*(table.c[k] == v for k, v in vars(self).items()))


def current(conn, scope):
    return conn.execute(select(versions).where(scope.where(versions)).order_by(
        versions.c.revision.desc()).limit(1)).mappings().first()


def resolve(conn, pipeline, dataset):
    if not pipeline.profile or pipeline.profile.adaptive is None:
        return None, 0, None
    if not inspect(conn).has_table(versions.name):
        # Historic installations can run a frozen profile until explicitly upgraded.
        return None, 0, pipeline.engine.adaptive.threshold
    scope = Scope(dataset, pipeline.profile.version, pipeline.rules_version)
    row = current(conn, scope)
    if row:
        return scope, row["revision"], row["threshold"]
    return scope, 0, pipeline.engine.adaptive.threshold


def sample(conn, scope, revision, threshold, batch, signals, limit=40):
    """Sample once in the same transaction as the ETL receipts."""
    if not signals or not scope:
        return 0
    seed = int(sha256(batch.encode()).hexdigest()[:8], 16)
    scores = np.array([v.score for _, v in signals])
    _, groups = AdaptiveLevel.select_for_labeling(
        scores, np.arange(len(signals)), limit, np.random.RandomState(seed), return_parts=True)
    rows = []
    for source, indices in groups.items():
        for i in indices:
            position, v = signals[i]
            rows.append(dict(**vars(scope), revision=revision, threshold=threshold, batch_id=batch,
                             row_number=position, score=float(v.score), source=source,
                             features=[{"name": f["name"], "z": float(f["z"])}
                                       for f in v.context.get("features", []) if np.isfinite(f["z"])]))
    conn.execute(samples.insert(), rows)
    return len(rows)


def _lock(conn, scope, revision):
    if conn.dialect.name == "sqlite":
        conn.exec_driver_sql("BEGIN IMMEDIATE")
    else:
        conn.execute(select(func.pg_advisory_xact_lock(func.hashtext(str(scope)))))
    if (current(conn, scope) or {}).get("revision", 0) != revision:
        raise ValueError("порог уже изменён, обновите страницу")


def label(engine, scope, revision, answers, operator):
    if not operator.strip() or not answers:
        raise ValueError("нужны эксперт и хотя бы одна метка")
    with engine.begin() as conn:
        _lock(conn, scope, revision)
        for (batch, pos), value in answers.items():
            if type(value) is not bool:
                raise ValueError("ожидается двоичная метка")
            result = conn.scalar(samples.update().where(
                scope.where(samples), samples.c.revision == revision,
                samples.c.batch_id == batch, samples.c.row_number == pos,
                samples.c.label.is_(None)).values(
                label=value, operator=operator, labeled_at=time.time()).returning(samples.c.row_number))
            if result is None:
                raise ValueError("запись отсутствует либо уже размечена")


def propose(conn, scope, revision, target=0.05, *, batches=None):
    # The UI fixes a batch cohort before review so new traffic cannot
    # indefinitely postpone publication. Recheck that cohort on publish.
    extra = [] if batches is None else [samples.c.batch_id.in_(batches)]
    rows = conn.execute(select(samples).where(
        scope.where(samples), samples.c.revision == revision,
        samples.c.source == "random", *extra)).mappings().all()
    complete = [r for r in rows if r["label"] is not None]
    level = AdaptiveLevel()
    for r in complete:
        level.add_feedback(r["score"], r["label"])
    threshold = level.recalibrate_from_feedback(target, min_items=20)
    old = rows[0]["threshold"] if rows else None
    if len(complete) != len(rows) or (threshold is not None and threshold <= old):
        threshold = None
    return dict(previous=old, threshold=threshold, target=target, batches=batches, random=len(complete),
                remaining=len(rows) - len(complete), support=sum(
                    r["score"] >= threshold for r in complete) if threshold is not None else 0)


def publish(engine, scope, revision, operator, *, proposal=None, restore=None):
    if not operator.strip() or (proposal is None) == (restore is None):
        raise ValueError("укажите оператора и одно действие")
    try:
        with engine.begin() as conn:
            _lock(conn, scope, revision)
            if restore is not None:
                if not 0 <= restore < revision:
                    raise ValueError("нужна предыдущая версия")
                if restore:
                    value = conn.scalar(select(versions.c.threshold).where(
                        scope.where(versions), versions.c.revision == restore))
                else:
                    value = conn.scalar(select(samples.c.threshold).where(
                        scope.where(samples), samples.c.revision == 0).limit(1))
                if value is None:
                    raise ValueError("версия не найдена")
                evidence = {"restore": restore}
            else:
                evidence = propose(conn, scope, revision, proposal["target"], batches=proposal.get("batches"))
                value = evidence["threshold"]
                if value is None or proposal != evidence:
                    raise ValueError("пересчитайте предложение по актуальным меткам")
            conn.execute(versions.insert().values(**vars(scope), revision=revision + 1,
                         threshold=value, operator=operator, published_at=time.time(), evidence=evidence))
            return revision + 1
    except IntegrityError as exc:
        raise ValueError("версия уже опубликована") from exc

