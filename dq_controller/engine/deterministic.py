"""Уровень F_d — детерминированная верификация.

Статически заданные формальные правила: контроль схемы, Null-значений,
диапазонов, регулярных выражений, уникальности, sigma-правила.
Вычислительная сложность O(n*m), где n — записи, m — правила.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .types import (Context, Dataset, Rule, Severity, Verdict, VerdictStatus,
                    ViolationType)


def _null_check(df: pd.DataFrame, rule: Rule, ctx: Context) -> pd.Series:
    cols = rule.params.get("columns") or [rule.column]
    mask = pd.Series(False, index=df.index)
    for c in cols:
        if c in df.columns:
            mask |= df[c].isna()
    return mask


def _range_check(df: pd.DataFrame, rule: Rule, ctx: Context) -> pd.Series:
    c = rule.column
    lo = rule.params.get("min")
    hi = rule.params.get("max")
    values = df[c]
    s = pd.to_numeric(values, errors="coerce")
    mask = pd.Series(False, index=df.index)
    if lo is not None:
        mask |= s < lo
    if hi is not None:
        mask |= s > hi
    return mask.fillna(False) | (values.notna() & ~np.isfinite(s))


def _chronology(df: pd.DataFrame, rule: Rule, ctx: Context) -> pd.Series:
    start, end = rule.params["columns"]
    a = pd.to_datetime(df[start], errors="coerce", utc=True, format="mixed")
    b = pd.to_datetime(df[end], errors="coerce", utc=True, format="mixed")
    return ((b < a) | (df[start].notna() & a.isna()) | (df[end].notna() & b.isna()))


def _regex_check(df: pd.DataFrame, rule: Rule, ctx: Context) -> pd.Series:
    c = rule.column
    pattern = re.compile(rule.params["pattern"])
    s = df[c].astype("string")
    ok = s.str.match(pattern, na=False)
    return ~ok & s.notna()


def _unique_check(df: pd.DataFrame, rule: Rule, ctx: Context) -> pd.Series:
    c = rule.column
    return df[c].duplicated(keep="first") & df[c].notna()


def _allowed_values(df: pd.DataFrame, rule: Rule, ctx: Context) -> pd.Series:
    c = rule.column
    allowed = set(rule.params["values"])
    return ~df[c].isin(allowed) & df[c].notna()


def _sigma_rule(df: pd.DataFrame, rule: Rule, ctx: Context) -> pd.Series:
    """Отклонение признака от эталонного среднего более чем на k*sigma.

    Эталонные mean/std берутся из ctx.baseline_stats (профиль обучающей
    выборки), а не из проверяемого набора — иначе выбросы маскируют сами себя.
    """
    k = float(rule.params.get("k", 6.0))
    cols = rule.params.get("columns") or [rule.column]
    mask = pd.Series(False, index=df.index)
    for c in cols:
        if c not in df.columns:
            continue
        stats = ctx.baseline_stats.get(c)
        if stats is None:
            continue
        mu, sd = stats["mean"], stats["std"]
        if sd == 0 or np.isnan(sd):
            continue
        values = df[c]
        numeric = pd.to_numeric(values, errors="coerce")
        dev = (numeric - mu).abs() / sd
        mask |= (dev > k).fillna(False) | (values.notna() & ~np.isfinite(numeric))
    return mask


def _dtype_check(df: pd.DataFrame, rule: Rule, ctx: Context) -> pd.Series:
    """Проверка приводимости значений к заявленному типу схемы."""
    c = rule.column
    expected = rule.params.get("dtype", "float")
    s = df[c]
    if expected in ("float", "int", "number"):
        coerced = pd.to_numeric(s, errors="coerce")
        invalid = ~np.isfinite(coerced)
        if expected == "int":
            invalid |= coerced != np.floor(coerced)
        return (invalid & s.notna()).fillna(False)
    return pd.Series(False, index=df.index)


PREDICATES = {
    "null_check": _null_check,
    "range": _range_check,
    "chronology": _chronology,
    "regex": _regex_check,
    "unique": _unique_check,
    "allowed_values": _allowed_values,
    "sigma_rule": _sigma_rule,
    "dtype": _dtype_check,
}


class DeterministicLevel:
    """F_d: применяет детерминированные правила, возвращает вердикты и маску."""

    def __init__(self, rules: list[Rule]):
        self.rules = [r for r in rules if r.predicate in PREDICATES]

    def check_schema(self, ds: Dataset) -> list[Verdict]:
        """Верификация контракта: обязательные поля присутствуют в R."""
        verdicts: list[Verdict] = []
        if ds.schema is None:
            return verdicts
        for col in ds.schema.required:
            if col not in ds.records.columns:
                verdicts.append(Verdict(
                    record_id="__dataset__", rule_id="schema.required",
                    status=VerdictStatus.FAILED, severity=Severity.CRITICAL,
                    violation_type=ViolationType.SCHEMA_VIOLATION,
                    column=col, detail=f"обязательное поле '{col}' отсутствует"))
        return verdicts

    def _evaluate(self, ds: Dataset, ctx: Context, *,
                  collect_verdicts: bool, fail_severity: Severity
                  ) -> tuple[list[Verdict], pd.Series, bool]:
        df = ds.records
        total_mask = pd.Series(False, index=df.index)
        verdicts = self.check_schema(ds)
        blocking = any(v.severity >= fail_severity for v in verdicts)
        if verdicts:
            total_mask[:] = True

        for rule in self.rules:
            columns = (rule.params.get("columns") or [rule.column]
                       if rule.predicate in ("null_check", "sigma_rule", "chronology")
                       else [rule.column])
            missing = [c for c in columns if c is not None and c not in df.columns]
            if missing:
                total_mask[:] = True
                blocking |= rule.severity >= fail_severity
                if collect_verdicts:
                    verdicts.extend(
                        Verdict(record_id="__dataset__", rule_id=rule.rule_id,
                                status=VerdictStatus.FAILED, severity=rule.severity,
                                violation_type=ViolationType.SCHEMA_VIOLATION,
                                column=c, detail=f"поле '{c}' отсутствует")
                        for c in missing
                    )
                continue

            mask = PREDICATES[rule.predicate](df, rule, ctx)
            total_mask |= mask
            if rule.severity >= fail_severity:
                blocking |= bool(mask.any())
            if collect_verdicts:
                for idx in df.index[mask]:
                    verdicts.append(Verdict(
                        record_id=idx, rule_id=rule.rule_id,
                        status=VerdictStatus.FAILED, severity=rule.severity,
                        violation_type=rule.violation_type, column=rule.column,
                        detail=rule.description or rule.predicate))
        return verdicts if collect_verdicts else [], total_mask, blocking

    def run(self, ds: Dataset, ctx: Context) -> tuple[list[Verdict], pd.Series]:
        verdicts, mask, _ = self._evaluate(
            ds, ctx, collect_verdicts=True, fail_severity=Severity.ERROR)
        return verdicts, mask

    def run_mask_only(self, ds: Dataset, ctx: Context) -> pd.Series:
        """Быстрый режим: только маска нарушителей."""
        return self.run_summary(ds, ctx)[0]

    def run_summary(self, ds: Dataset, ctx: Context,
                    fail_severity: Severity = Severity.ERROR
                    ) -> tuple[pd.Series, bool]:
        """Маска нарушителей и блокирующий статус без вердиктов по строкам."""
        _, mask, blocking = self._evaluate(
            ds, ctx, collect_verdicts=False, fail_severity=fail_severity)
        return mask, blocking
