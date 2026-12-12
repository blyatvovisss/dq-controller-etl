"""Базовые типы движка DQ-Controller.

Обозначения соответствуют формальной постановке задачи:
  D — входные наборы данных, d = <R, S> (записи, схема);
  C — контекст (исторические метрики, эталонные распределения, конфигурация);
  RuleSet — множество правил, r = <p, theta, w>;
  F — гибридный алгоритм: F_d (детерминированный), F_s (статистический),
      F_a (адаптивный);
  V — вердикты, v = <id, rule_id, status, severity>;
  Q — вычисляемые метрики качества;
  M — агрегированные метрики (хранилище метаданных);
  A — события-оповещения.

Отображение: F: (D, S, C, RuleSet) -> (V, Q, M, A).
"""
from __future__ import annotations

import enum
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import pandas as pd


class Severity(enum.IntEnum):
    """Приоритет/тяжесть нарушения (w в тройке правила)."""

    INFO = 1
    WARNING = 2
    ERROR = 3
    CRITICAL = 4


class ViolationType(str, enum.Enum):
    """Тип нарушения качества."""

    SCHEMA_VIOLATION = "schema_violation"        # нарушение схемы/контракта (F_d)
    VALUE_VIOLATION = "value_violation"          # нарушение доменного правила (F_d)
    STATISTICAL_ANOMALY = "statistical_anomaly"  # точечная аномалия (F_a)
    DISTRIBUTION_DRIFT = "distribution_drift"    # дрейф распределения (F_s)
    METRIC_THRESHOLD = "metric_threshold"        # выход агрегированной метрики за порог


class VerdictStatus(str, enum.Enum):
    PASSED = "passed"
    FAILED = "failed"


@dataclass
class Rule:
    """Правило валидации r = <p, theta, w>."""

    rule_id: str
    predicate: str
    params: dict[str, Any] = field(default_factory=dict)
    severity: Severity = Severity.ERROR
    column: Optional[str] = None
    description: str = ""
    violation_type: ViolationType = ViolationType.VALUE_VIOLATION


@dataclass
class Schema:
    """Формальное описание схемы S: имя поля -> тип pandas/логический тип."""

    columns: dict[str, str]
    required: list[str] = field(default_factory=list)


@dataclass
class Dataset:
    """Входной набор данных d = <R, S>."""

    records: pd.DataFrame
    schema: Optional[Schema] = None
    name: str = "dataset"


@dataclass
class Context:
    """Контекст C: эталонные распределения, исторические метрики, конфигурация."""

    reference: Optional[pd.DataFrame] = None      # эталонная (обучающая) выборка
    baseline_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    history: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class Verdict:
    """Вердикт v = <id, rule_id, status, severity>."""

    record_id: Any
    rule_id: str
    status: VerdictStatus
    severity: Severity
    violation_type: ViolationType
    column: Optional[str] = None
    detail: str = ""
    score: Optional[float] = None                 # аномальный score (F_a)
    context: dict[str, Any] = field(default_factory=dict)  # JSON-сериализуемый
    verdict_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ts: float = field(default_factory=time.time)


@dataclass
class QualityMetrics:
    """Метрики качества Q по набору данных."""

    dataset: str
    n_records: int
    completeness: dict[str, float] = field(default_factory=dict)
    validity: float = 1.0
    uniqueness: dict[str, float] = field(default_factory=dict)
    drift: dict[str, dict[str, float]] = field(default_factory=dict)  # col -> {D, p, drifted}
    anomaly_rate: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)


@dataclass
class ValidationResult:
    """Результат F(d): вердикты V и метрики Q; флаги для слоя решений."""

    verdicts: list[Verdict]
    metrics: QualityMetrics
    passed: bool
    failed_mask: Optional[pd.Series] = None       # булева маска записей-нарушителей
    level_masks: dict[str, pd.Series] = field(default_factory=dict)
    elapsed_ms: float = 0.0


Predicate = Callable[[pd.DataFrame, Rule, Context], pd.Series]
