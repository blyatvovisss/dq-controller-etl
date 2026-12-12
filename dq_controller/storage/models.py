"""Схема Data Quality Metadata Store.

Сущности напрямую отражают формальную постановку:
  verdicts  — V (вердикты по записям и наборам);
  metrics   — Q/M (метрики качества и их история во времени);
  rule_versions — версии правил RuleSet;
  feedback  — разметка срабатываний экспертом (контур F_a);
  alerts    — события-оповещения A.

СУБД: PostgreSQL 14+ (целевая) либо SQLite (локальная разработка/тесты) —
слой SQLAlchemy делает переключение прозрачным через URL подключения.
"""
from __future__ import annotations

import time

from sqlalchemy import (JSON, Boolean, Column, Float, Integer, String, Text)
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class VerdictRow(Base):
    __tablename__ = "verdicts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    verdict_id = Column(String(32), unique=True, index=True)
    dataset = Column(String(128), index=True)
    record_id = Column(String(64))
    rule_id = Column(String(128), index=True)
    status = Column(String(16))
    severity = Column(Integer)
    violation_type = Column(String(32))
    column_name = Column(String(128), nullable=True)
    detail = Column(Text, default="")
    score = Column(Float, nullable=True)          # аномальный score (F_a)
    context = Column(JSON, nullable=True)         # признаки записи для разметки
    ts = Column(Float, default=time.time, index=True)


class MetricRow(Base):
    __tablename__ = "metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset = Column(String(128), index=True)
    metric = Column(String(64), index=True)      # completeness, validity, drift_D...
    column_name = Column(String(128), nullable=True)
    value = Column(Float)
    ts = Column(Float, default=time.time, index=True)


class RuleVersionRow(Base):
    __tablename__ = "rule_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    rule_id = Column(String(128), index=True)
    version = Column(Integer, default=1)
    document = Column(JSON)                       # сериализованное правило
    active = Column(Boolean, default=True)
    ts = Column(Float, default=time.time)


class FeedbackRow(Base):
    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True, autoincrement=True)
    verdict_id = Column(String(32), index=True)
    dataset = Column(String(128))
    score = Column(Float)
    is_true_positive = Column(Boolean)
    labeled_by = Column(String(64), default="expert")
    ts = Column(Float, default=time.time)


class AlertRow(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset = Column(String(128), index=True)
    metric = Column(String(64))
    value = Column(Float)
    threshold = Column(Float)
    channel = Column(String(32), default="webhook")
    delivered = Column(Boolean, default=False)
    ts = Column(Float, default=time.time)
