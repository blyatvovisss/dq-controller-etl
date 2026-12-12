"""Уровень F_a — адаптивная верификация.

Обнаружение многомерных точечных аномалий (Isolation Forest) с операционной
калибровкой порога и контуром обратной связи:
  - калибровка порога сеточным поиском по квантилям score: максимизация
    Recall при ограничении FPR <= fpr_budget;
  - перекалибровка по накопленной разметке экспертов (TP/FP) без переобучения
    модели — сдвиг рабочей точки на ROC-кривой.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .types import Severity, Verdict, VerdictStatus, ViolationType


@dataclass
class FeedbackItem:
    """Единица обратной связи: эксперт пометил срабатывание как TP или FP.

    source — как срабатывание попало на разметку ("random" — случайный
    отбор, "top" — верхние по score). Для перекалибровки порога пригодна
    только случайная часть: метки, отобранные по score, смещают оценку
    precision (см. эксперимент 2).
    """

    score: float          # аномальный score записи
    is_true_positive: bool
    source: str = "random"


@dataclass
class CalibrationReport:
    threshold: float
    quantile: float
    recall: float
    fpr: float
    n_val: int
    iterations: list[dict[str, float]] = field(default_factory=list)


class AdaptiveLevel:
    """F_a: Isolation Forest + калибровка порога + обратная связь."""

    def __init__(self, n_estimators: int = 200, max_samples: int = 4096,
                 random_state: int = 42, contamination: str | float = "auto"):
        self.model = IsolationForest(
            n_estimators=n_estimators, max_samples=max_samples,
            random_state=random_state, contamination=contamination, n_jobs=-1)
        self.threshold: float | None = None
        self.feedback: list[FeedbackItem] = []
        self._fitted = False

    @staticmethod
    def _impute(values: np.ndarray, medians: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(values), values, medians)

    def fit(self, X: pd.DataFrame) -> "AdaptiveLevel":
        values = X.to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(values)
        medians = np.zeros(values.shape[1])
        for pos in np.flatnonzero(finite.any(axis=0)):
            medians[pos] = np.median(values[finite[:, pos], pos])
        self.model.fit(self._impute(values, medians))
        self._feature_columns = X.columns.copy()
        self._medians = medians
        self._ref_stats = {}
        for pos, column in enumerate(X.columns):
            observed = values[finite[:, pos], pos]
            if observed.size:
                self._ref_stats[column] = (float(observed.mean()),
                                           float(observed.std()) or 1.0)
        self._fitted = True
        return self

    @property
    def feature_columns(self) -> list:
        if not self._fitted:
            raise RuntimeError("AdaptiveLevel не обучен: вызовите fit()")
        return list(self._feature_columns)

    def scores(self, X: pd.DataFrame) -> np.ndarray:
        """Аномальный score: чем больше, тем аномальнее (=-score_samples)."""
        if not self._fitted:
            raise RuntimeError("AdaptiveLevel не обучен: вызовите fit()")
        if len(X) == 0:
            return np.empty(0)
        values = X.loc[:, self._feature_columns].to_numpy(dtype=float, na_value=np.nan)
        return -self.model.score_samples(self._impute(values, self._medians))

    def calibrate(self, X_val: pd.DataFrame, y_val: np.ndarray,
                  fpr_budget: float = 0.01,
                  quantile_grid: np.ndarray | None = None
                  ) -> CalibrationReport:
        """Сеточный поиск порога: max Recall при FPR <= fpr_budget."""
        if quantile_grid is None:
            quantile_grid = np.linspace(0.800, 0.999, 50)
        s = self.scores(X_val)
        y = np.asarray(y_val)
        if not len(s) or y.shape != s.shape or not np.isin(y, [0, 1]).all():
            raise ValueError("нужны непустые данные и одна бинарная метка на строку")
        if not 0 <= fpr_budget <= 1:
            raise ValueError("fpr_budget должен быть между 0 и 1")
        positives = int((y == 1).sum())
        negatives = len(y) - positives
        best = None
        for q in quantile_grid:
            thr = float(np.quantile(s, q))
            pred = s >= thr
            tp = int((pred & (y == 1)).sum())
            fp = int((pred & (y == 0)).sum())
            recall = tp / positives if positives else 0.0
            fpr = fp / negatives if negatives else 0.0
            if fpr <= fpr_budget and (best is None or recall > best[1]):
                best = (thr, recall, fpr, q)
        if best is None:
            # Даже верхний квантиль может включать много равных score.
            best = (float(np.nextafter(s.max(), np.inf)), 0.0, 0.0, 1.0)
        self.threshold = best[0]
        return CalibrationReport(threshold=best[0], quantile=best[3],
                                 recall=best[1], fpr=best[2], n_val=len(y))

    def calibrate_iterative(self, X_val: pd.DataFrame, y_val: np.ndarray,
                            fpr_budgets: tuple[float, ...] = (0.01, 0.02, 0.03)
                            ) -> CalibrationReport:
        """Итерации калибровки с растущей толерантностью к FPR."""
        report = None
        iters = []
        for b in fpr_budgets:
            report = self.calibrate(X_val, y_val, fpr_budget=b)
            iters.append({"fpr_budget": b, "recall": report.recall,
                          "fpr": report.fpr, "threshold": report.threshold})
        assert report is not None
        report.iterations = iters
        return report

    def scores_and_mask(self, X: pd.DataFrame,
                        n_jobs: int = 1) -> tuple[np.ndarray, pd.Series]:
        """Аномальные score и маска срабатываний; n_jobs > 1 — параллельный
        скоринг по чанкам строк (см. parallel.executor.parallel_scores;
        оптимум по эксперименту 4 — 4 воркера на batch >= 200 тыс. записей)."""
        if not self._fitted:
            raise RuntimeError("AdaptiveLevel не обучен: вызовите fit()")
        if n_jobs != 1:
            from ..parallel.executor import parallel_scores
            s = parallel_scores(self, X, n_jobs=n_jobs)
        else:
            s = self.scores(X)
        thr = self.threshold
        if not len(s):
            return s, pd.Series(False, index=X.index)
        if thr is None:
            thr = float(np.quantile(s, 0.99))
        return s, pd.Series(s >= thr, index=X.index)

    def predict_mask(self, X: pd.DataFrame, n_jobs: int = 1) -> pd.Series:
        return self.scores_and_mask(X, n_jobs=n_jobs)[1]

    def _record_context(self, row: pd.Series, top_n: int) -> dict:
        """Топ-`top_n` признаков записи по |z|-отклонению от эталона —
        контекст для экспертной разметки (все значения JSON-сериализуемы)."""
        devs = []
        for name, (mean, std) in getattr(self, "_ref_stats", {}).items():
            if name not in row.index:
                continue
            val = row[name]
            if pd.isna(val) or not np.isfinite(float(val)):
                continue
            val = float(val)
            devs.append({"name": str(name), "value": val,
                         "z": float((val - mean) / std)})
        devs.sort(key=lambda d: abs(d["z"]), reverse=True)
        return {"features": devs[:top_n]}

    def verdicts_from_mask(self, mask: pd.Series,
                           scores: np.ndarray | None = None,
                           X: pd.DataFrame | None = None,
                           top_n: int = 5) -> list[Verdict]:
        """Вердикты по маске срабатываний. При переданных `scores` и `X`
        вердикт дополняется score и контекстом записи (порог, топ
        отклоняющихся признаков) — материал для экспертной разметки."""
        thr = self.threshold
        out = []
        for pos in np.flatnonzero(mask.to_numpy()):
            detail = "многомерная аномалия (Isolation Forest)"
            score = None
            context: dict = {}
            if scores is not None:
                score = float(scores[pos])
                if thr is not None:
                    detail += f": score {score:.3f} при пороге {thr:.3f}"
                else:
                    detail += f": score {score:.3f}"
            if X is not None:
                context = self._record_context(X.iloc[pos], top_n)
                if thr is not None:
                    context["threshold"] = float(thr)
            out.append(Verdict(
                record_id=mask.index[pos], rule_id="adaptive.isolation_forest",
                status=VerdictStatus.FAILED, severity=Severity.WARNING,
                violation_type=ViolationType.STATISTICAL_ANOMALY,
                detail=detail, score=score, context=context))
        return out

    @staticmethod
    def select_for_labeling(scores: np.ndarray, candidates: np.ndarray,
                            n: int, rng: np.random.RandomState,
                            strategy: str = "hybrid",
                            return_parts: bool = False):
        """Отбор срабатываний на экспертную разметку.

        Гибридный отбор сначала выбирает случайную часть из всей очереди,
        затем дополняет её наиболее аномальными из оставшихся записей.
        """
        pool = np.asarray(candidates, dtype=int)
        if n <= 0 or strategy not in ("random", "active", "hybrid"):
            raise ValueError("проверьте размер и стратегию отбора")
        n = min(n, len(pool))
        if strategy == "active":
            sel = pool[np.argsort(scores[pool], kind="stable")[:n]]
            parts = {"active": sel}
        elif strategy == "random" or len(pool) == n:
            sel = rng.choice(pool, n, replace=False)
            parts = {"random": sel}
        else:
            rand = rng.choice(pool, n - n // 2, replace=False)
            rest = pool[~np.isin(pool, rand)]
            top = rest[np.argsort(-scores[rest], kind="stable")[:n // 2]]
            sel = np.concatenate([rand, top])
            parts = {"random": rand, "top": top}
        return (sel, parts) if return_parts else sel

    def add_feedback(self, score: float, is_true_positive: bool,
                     source: str = "random") -> None:
        self.feedback.append(FeedbackItem(score, is_true_positive, source))

    def recalibrate_from_feedback(self, target_precision: float = 0.5,
                                  min_items: int = 20,
                                  sources: tuple[str, ...] | None = None
                                  ) -> float | None:
        """Смещение порога по разметке: минимальный порог, при котором
        precision по размеченным срабатываниям >= target_precision.

        sources — какие метки использовать (по умолчанию все); при
        гибридном отборе передавайте ("random",) — верхние по score метки
        смещают суффиксную оценку precision и раскачивают порог.

        Возвращает новый порог или None, если разметки недостаточно.
        """
        if not 0 < target_precision <= 1 or min_items < 1:
            raise ValueError("проверьте цель и минимум меток")
        pool = [f for f in self.feedback if sources is None or f.source in sources]
        if len(pool) < min_items:
            return None
        values = np.asarray([f.score for f in pool], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("оценки должны быть конечными")
        order = np.argsort(values)
        scores = values[order]
        labels = np.asarray([f.is_true_positive for f in pool], dtype=int)[order]
        # При равных оценках порог включает всю группу. Запрещаем выбор
        # порога по единственной положительной метке на конце ряда.
        starts = np.flatnonzero(np.r_[True, scores[1:] != scores[:-1]])
        support = len(scores) - starts
        hits = np.cumsum(labels[::-1])[::-1][starts]
        eligible = (support >= min_items) & (hits >= target_precision * support)
        if not eligible.any():
            return None
        self.threshold = float(scores[starts[eligible][0]])
        return self.threshold
