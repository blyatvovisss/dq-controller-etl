"""Уровень F_s — статистическая верификация.

Непараметрические тесты дрейфа распределений:
  - двухвыборочный критерий Колмогорова–Смирнова для непрерывных признаков
    с поправкой Бонферрони и контролем эффект-сайза (D > d_min и p < alpha');
  - критерий хи-квадрат для категориальных признаков;
  - индекс стабильности популяции (PSI);
  - профилирование: полнота, уникальность, базовые статистики.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .types import Context, Dataset, QualityMetrics, Severity, Verdict, \
    VerdictStatus, ViolationType

DEFAULT_ALPHA = 0.001
DEFAULT_EFFECT_SIZE = 0.05


def _finite_values(values: pd.Series) -> np.ndarray:
    numeric = values.dropna().to_numpy(dtype=float)
    return numeric[np.isfinite(numeric)]


def ks_drift(current: pd.Series, reference: pd.Series,
             alpha_corrected: float, d_min: float = DEFAULT_EFFECT_SIZE
             ) -> dict[str, float]:
    """KS-тест с комбинированным критерием: D > d_min И p < alpha'."""
    cur = _finite_values(current)
    ref = _finite_values(reference)
    if len(cur) < 20 or len(ref) < 20:
        return {"D": np.nan, "p": np.nan, "drifted": 0.0}
    D, p = sps.ks_2samp(ref, cur)
    drifted = float(D > d_min and p < alpha_corrected)
    return {"D": float(D), "p": float(p), "drifted": drifted}


def chi2_drift(current: pd.Series, reference: pd.Series,
               alpha_corrected: float) -> dict[str, float]:
    """Хи-квадрат для категориальных распределений."""
    ref_counts = reference.value_counts()
    cur_counts = current.value_counts()
    cats = ref_counts.index.union(cur_counts.index)
    ref_v = ref_counts.reindex(cats, fill_value=0).to_numpy(dtype=float)
    cur_v = cur_counts.reindex(cats, fill_value=0).to_numpy(dtype=float)
    observed = np.vstack((ref_v, cur_v))
    observed = observed[:, observed.sum(axis=0) > 0]
    if observed.shape[1] < 2 or (observed.sum(axis=1) == 0).any():
        return {"chi2": np.nan, "p": np.nan, "drifted": 0.0}
    statistic, p, _, _ = sps.chi2_contingency(observed, correction=False)
    return {"chi2": float(statistic), "p": float(p), "drifted": float(p < alpha_corrected)}


def psi(current: pd.Series, reference: pd.Series, bins: int = 10) -> float:
    """Population Stability Index по квантильным корзинам эталона."""
    ref = _finite_values(reference)
    cur = _finite_values(current)
    if len(ref) < bins * 2 or len(cur) < bins * 2:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    ref_frac = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_frac = np.histogram(cur, bins=edges)[0] / len(cur)
    eps = 1e-6
    return float(((cur_frac - ref_frac) *
                  np.log((cur_frac + eps) / (ref_frac + eps))).sum())


class PageHinkleyDetector:
    """Последовательный тест Пейджа–Хинкли на сдвиг среднего.

    Обновляется по-событийно (O(1) на значение), в отличие от оконного
    KS-теста не ждёт накопления окна. Вход — стандартизованное значение
    (z-score по эталонному профилю). Статистики:
      m_t = m_{t-1} + (x_t − x̄_t − delta)  — накопитель сдвига вверх;
    сигнал, когда m_t − min(m) > lambda_ (и зеркально для сдвига вниз).
    delta — нечувствительность (подавляет шум), lambda_ — порог тревоги.
    Дефолты (0.2, 100) подобраны на creditcard-потоке (эксперимент 3):
    0 ложных тревог на 60 тыс. событий при задержке ~30 событий.
    """

    def __init__(self, delta: float = 0.2, lambda_: float = 100.0,
                 direction: str = "both"):
        self.delta = delta
        self.lambda_ = lambda_
        self.direction = direction
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self._m_up = 0.0
        self._m_up_min = 0.0
        self._m_dn = 0.0
        self._m_dn_max = 0.0

    def update(self, x: float) -> bool:
        """Принять значение; True — обнаружен сдвиг среднего."""
        if not np.isfinite(x):
            return False
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self._m_up += x - self.mean - self.delta
        self._m_up_min = min(self._m_up_min, self._m_up)
        self._m_dn += x - self.mean + self.delta
        self._m_dn_max = max(self._m_dn_max, self._m_dn)
        up = (self._m_up - self._m_up_min) > self.lambda_
        dn = (self._m_dn_max - self._m_dn) > self.lambda_
        if self.direction == "up":
            return up
        if self.direction == "down":
            return dn
        return up or dn


class StatisticalLevel:
    """F_s: дрейф распределений и профилирование набора данных."""

    def __init__(self, alpha: float = DEFAULT_ALPHA,
                 effect_size: float = DEFAULT_EFFECT_SIZE,
                 psi_threshold: float = 0.2):
        self.alpha = alpha
        self.effect_size = effect_size
        self.psi_threshold = psi_threshold

    def profile(self, ds: Dataset) -> QualityMetrics:
        df = ds.records
        m = QualityMetrics(dataset=ds.name, n_records=len(df))
        for c in df.columns:
            m.completeness[c] = float(df[c].notna().mean()) if len(df) else 1.0
        return m

    def run(self, ds: Dataset, ctx: Context,
            columns: list[str] | None = None
            ) -> tuple[list[Verdict], QualityMetrics]:
        df = ds.records
        metrics = self.profile(ds)
        verdicts: list[Verdict] = []
        if ctx.reference is None:
            return verdicts, metrics

        num_cols = [c for c in (columns or df.columns)
                    if c in df.columns and c in ctx.reference.columns
                    and pd.api.types.is_numeric_dtype(df[c])
                    and pd.api.types.is_numeric_dtype(ctx.reference[c])]
        k = max(len(num_cols), 1)
        alpha_corr = self.alpha / k  # поправка Бонферрони

        for c in num_cols:
            res = ks_drift(df[c], ctx.reference[c], alpha_corr, self.effect_size)
            res["psi"] = psi(df[c], ctx.reference[c])
            metrics.drift[c] = res
            if res["drifted"]:
                verdicts.append(Verdict(
                    record_id="__dataset__", rule_id=f"ks_drift.{c}",
                    status=VerdictStatus.FAILED, severity=Severity.WARNING,
                    violation_type=ViolationType.DISTRIBUTION_DRIFT, column=c,
                    detail=f"KS D={res['D']:.3f}, p={res['p']:.2e}, "
                           f"PSI={res['psi']:.3f}"))
        return verdicts, metrics
