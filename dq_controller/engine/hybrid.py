"""Гибридный движок F = (F_d, F_s, F_a) и слой принятия решений.

Конвейер: вход -> F_d (карантин нарушителей контракта)
-> F_s (дрейф по микропакету) + F_a (точечные аномалии) -> объединение
вердиктов с учётом приоритетов w -> итоговый статус качества набора.
"""
from __future__ import annotations

import time

import pandas as pd

from .adaptive import AdaptiveLevel
from .deterministic import DeterministicLevel
from .statistical import StatisticalLevel
from .types import (Context, Dataset, Rule, Severity, ValidationResult,
                    Verdict, VerdictStatus, ViolationType)


class HybridEngine:
    """F: (D, S, C, RuleSet) -> (V, Q); M и A формируются подсистемами
    хранения и оповещений поверх результата."""

    #: порог размера батча, с которого параллельный IF-скоринг окупает
    #: накладные расходы процессов (вывод эксперимента 4)
    PARALLEL_MIN_ROWS = 200_000

    def __init__(self, rules: list[Rule],
                 statistical: StatisticalLevel | None = None,
                 adaptive: AdaptiveLevel | None = None,
                 fail_severity: Severity = Severity.ERROR,
                 adaptive_n_jobs: int | str = "auto"):
        self.deterministic = DeterministicLevel(rules)
        self.statistical = statistical or StatisticalLevel()
        self.adaptive = adaptive
        self.fail_severity = fail_severity
        self.adaptive_n_jobs = adaptive_n_jobs

    def fit(self, reference: pd.DataFrame,
            feature_columns: list[str] | None = None) -> "HybridEngine":
        """Обучение адаптивного уровня на эталонной выборке."""
        if self.adaptive is not None:
            cols = feature_columns or list(reference.columns)
            self.adaptive.fit(reference[cols])
            self._adaptive_cols = cols
        return self

    def use_adaptive(self, adaptive: AdaptiveLevel) -> "HybridEngine":
        """Подключить подготовленную модель из эталонного профиля."""
        columns = adaptive.feature_columns
        self.adaptive = adaptive
        self._adaptive_cols = columns
        return self

    def validate(self, ds: Dataset, ctx: Context,
                 collect_verdicts: bool = True) -> ValidationResult:
        t0 = time.perf_counter()
        df = ds.records
        level_masks: dict[str, pd.Series] = {}
        verdicts: list[Verdict] = []

        # уровень 1: детерминированный (карантин)
        if collect_verdicts:
            det_verdicts, det_mask = self.deterministic.run(ds, ctx)
            verdicts.extend(det_verdicts)
            blocking = any(v.severity >= self.fail_severity for v in det_verdicts)
        else:
            det_mask, blocking = self.deterministic.run_summary(
                ds, ctx, self.fail_severity)
        level_masks["deterministic"] = det_mask

        # уровень 2: статистический (дрейф, профилирование)
        stat_verdicts, metrics = self.statistical.run(ds, ctx)
        verdicts.extend(stat_verdicts)

        # уровень 3: адаптивный (точечные аномалии)
        adaptive_mask = pd.Series(False, index=df.index)
        if self.adaptive is not None and getattr(self, "_adaptive_cols", None):
            eligible = ~det_mask.to_numpy()
            missing = [c for c in self._adaptive_cols if c not in df.columns]
            if missing:
                adaptive_mask.iloc[eligible] = True
                blocking |= Severity.ERROR >= self.fail_severity
                if collect_verdicts:
                    verdicts.append(Verdict(
                        record_id="__dataset__", rule_id="adaptive.features",
                        status=VerdictStatus.FAILED, severity=Severity.ERROR,
                        violation_type=ViolationType.SCHEMA_VIOLATION,
                        detail=f"отсутствуют признаки модели: {missing}"))
            elif eligible.any():
                n_jobs = self.adaptive_n_jobs
                if n_jobs == "auto":
                    n_jobs = 4 if eligible.sum() >= self.PARALLEL_MIN_ROWS else 1
                sub = df.iloc[eligible][self._adaptive_cols]
                scores, sub_mask = self.adaptive.scores_and_mask(sub, n_jobs=n_jobs)
                adaptive_mask.iloc[eligible] = sub_mask.to_numpy()
                if Severity.WARNING >= self.fail_severity:
                    blocking |= bool(sub_mask.any())
                if collect_verdicts:
                    verdicts.extend(self.adaptive.verdicts_from_mask(
                        sub_mask, scores=scores, X=sub))
        level_masks["adaptive"] = adaptive_mask

        # слой принятия решений
        failed_mask = det_mask | adaptive_mask
        metrics.anomaly_rate = float(failed_mask.mean()) if len(df) else 0.0
        metrics.validity = 1.0 - metrics.anomaly_rate
        blocking |= any(v.severity >= self.fail_severity for v in stat_verdicts)

        return ValidationResult(
            verdicts=verdicts, metrics=metrics, passed=not blocking,
            failed_mask=failed_mask, level_masks=level_masks,
            elapsed_ms=(time.perf_counter() - t0) * 1000)
