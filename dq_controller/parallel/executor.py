"""Параллельное выполнение проверок.

Батч разбивается на чанки по строкам; детерминированные и адаптивные проверки
выполняются пословно-независимо, поэтому распараллеливаются тривиально.
Используется joblib (процессы loky) — тот же бэкенд, что у scikit-learn;
переход на Dask/Spark — замена map-вызова, интерфейс сохраняется.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..engine.deterministic import DeterministicLevel
from ..engine.types import Context, Dataset


def parallel_scores(ada, X: pd.DataFrame, n_jobs: int = 4,
                    chunk_size: int = 125_000) -> np.ndarray:
    """Параллельный IF-скоринг по чанкам строк.

    Скоринг Isolation Forest — ~95 % времени гибридного конвейера
    (эксперимент 4); ускорение до 1,9x на 4 воркерах. На малых батчах
    накладные расходы процессов съедают выигрыш — тогда скорим
    последовательно. `ada` — любой объект с методом scores(X).
    """
    if n_jobs == 1 or len(X) <= chunk_size:
        return ada.scores(X)
    chunks = [X.iloc[i:i + chunk_size]
              for i in range(0, len(X), chunk_size)]
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(ada.scores)(ch) for ch in chunks)
    return np.concatenate(results)


def _run_chunk(rules_level: DeterministicLevel, chunk: pd.DataFrame,
               ctx: Context) -> np.ndarray:
    ds = Dataset(records=chunk)
    return rules_level.run_mask_only(ds, ctx).to_numpy()


class ParallelExecutor:
    """Параллельный запуск детерминированного уровня по чанкам."""

    def __init__(self, level: DeterministicLevel, n_jobs: int = -1,
                 chunk_size: int = 50_000):
        self.level = level
        self.n_jobs = n_jobs
        self.chunk_size = chunk_size

    def run_mask(self, df: pd.DataFrame, ctx: Context) -> pd.Series:
        if len(df) <= self.chunk_size or self.n_jobs == 1:
            return self.level.run_mask_only(Dataset(records=df), ctx)
        global_rules = [r for r in self.level.rules if r.predicate == "unique"]
        chunk_rules = DeterministicLevel(
            [r for r in self.level.rules if r.predicate != "unique"])
        if not chunk_rules.rules:
            return self.level.run_mask_only(Dataset(records=df), ctx)
        chunks = [df.iloc[i:i + self.chunk_size]
                  for i in range(0, len(df), self.chunk_size)]
        results = Parallel(n_jobs=self.n_jobs, backend="loky")(
            delayed(_run_chunk)(chunk_rules, ch, ctx) for ch in chunks)
        mask = pd.Series(np.concatenate(results), index=df.index)
        if global_rules:
            mask |= DeterministicLevel(global_rules).run_mask_only(
                Dataset(records=df), ctx)
        return mask
