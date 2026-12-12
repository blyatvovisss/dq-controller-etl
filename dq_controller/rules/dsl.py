"""YAML-DSL для декларативного описания правил валидации.

Формат файла правил:

    dataset: sales
    rules:
      - id: R_amount_range
        predicate: range
        column: amount
        params: {min: 0, max: 100000}
        severity: error
        description: "Сумма в допустимом диапазоне"
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import yaml

from ..engine.types import Rule, Severity, ViolationType
from ..engine.deterministic import PREDICATES

_SEVERITIES = {s.name.lower(): s for s in Severity}

_REQUIRED_PARAMS: dict[str, set[str]] = {
    "regex": {"pattern"},
    "allowed_values": {"values"},
}
_NUMERIC_TYPES = ("float", "int", "number")
_NEEDS_COLUMN = {"range", "regex", "unique", "allowed_values", "dtype"}


class RuleSyntaxError(ValueError):
    """Ошибка синтаксиса YAML-правила."""


def _finite_number(value: object) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def validate_document(doc: dict[str, Any]) -> list[str]:
    """Проверка документа правил. Возвращает список ошибок (пустой = ок)."""
    errors: list[str] = []
    if not isinstance(doc, dict) or "rules" not in doc:
        return ["документ должен содержать ключ 'rules'"]
    rules = doc["rules"]
    if not isinstance(rules, list):
        return ["'rules' должен быть списком"]
    seen_ids = set()
    for i, r in enumerate(rules):
        where = f"rules[{i}]"
        if not isinstance(r, dict):
            errors.append(f"{where}: правило должно быть словарём")
            continue
        rid = r.get("id")
        if not isinstance(rid, str) or not rid.strip():
            errors.append(f"{where}: отсутствует 'id'")
        elif rid in seen_ids:
            errors.append(f"{where}: повторяющийся id '{rid}'")
        else:
            seen_ids.add(rid)
        pred = r.get("predicate")
        if not isinstance(pred, str) or pred not in PREDICATES:
            errors.append(f"{where}: неизвестный предикат '{pred}' "
                          f"(допустимо: {sorted(PREDICATES)})")
            continue
        col = r.get("column")
        if pred in _NEEDS_COLUMN and (not isinstance(col, str) or not col):
            errors.append(f"{where}: предикат '{pred}' требует 'column'")
        params = r.get("params", {})
        if not isinstance(params, dict):
            errors.append(f"{where}: 'params' должен быть словарём")
            continue
        missing = _REQUIRED_PARAMS.get(pred, set()) - params.keys()
        if missing:
            errors.append(f"{where}: не хватает параметров {sorted(missing)}")
        elif pred == "chronology":
            pair = params.get("columns")
            if (not isinstance(pair, list) or len(pair) != 2 or not all(
                    isinstance(c, str) and c.strip() for c in pair) or pair[0] == pair[1]):
                errors.append(f"{where}: требуются два разных поля начала и окончания")
        elif pred == "regex":
            try:
                re.compile(params["pattern"])
            except (TypeError, re.error):
                errors.append(f"{where}: некорректное регулярное выражение")
        elif pred == "range":
            lo, hi = params.get("min"), params.get("max")
            if lo is None and hi is None:
                errors.append(f"{where}: укажите 'min' или 'max'")
            elif any(v is not None and not _finite_number(v) for v in (lo, hi)):
                errors.append(f"{where}: границы диапазона должны быть конечными числами")
            elif lo is not None and hi is not None and lo > hi:
                errors.append(f"{where}: 'min' превышает 'max'")
        elif pred == "allowed_values":
            values = params["values"]
            if not isinstance(values, list) or any(
                    v is not None and not isinstance(v, (str, bool)) and not _finite_number(v)
                    for v in values):
                errors.append(f"{where}: 'values' должен быть списком скалярных значений")
        elif pred == "dtype" and params.get("dtype", "float") not in _NUMERIC_TYPES:
            errors.append(f"{where}: поддерживаются типы {', '.join(_NUMERIC_TYPES)}")
        elif pred in ("null_check", "sigma_rule"):
            if pred == "sigma_rule":
                k = params.get("k", 6.0)
                if not _finite_number(k) or k <= 0:
                    errors.append(f"{where}: параметр 'k' должен быть положительным числом")
            columns = params.get("columns")
            if columns is not None and (not isinstance(columns, list)
                                        or any(not isinstance(c, str) or not c for c in columns)):
                errors.append(f"{where}: 'columns' должен быть списком имён полей")
            elif not columns and (not isinstance(col, str) or not col):
                errors.append(f"{where}: требуется 'column' или 'params.columns'")
        sev = r.get("severity", "error")
        if not isinstance(sev, str) or sev not in _SEVERITIES:
            errors.append(f"{where}: неизвестная severity '{sev}'")
    return errors


def load_rules(path: str | Path) -> list[Rule]:
    """Загрузка и валидация YAML-файла правил -> список Rule."""
    return parse_rules(Path(path).read_text(encoding="utf-8"), str(path))


def parse_rules(content: str, source: str = "<rules>") -> list[Rule]:
    """Декодировать правила из уже загруженного YAML."""
    try:
        doc = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise RuleSyntaxError(f"{source}: {exc}") from exc
    errors = validate_document(doc)
    if errors:
        raise RuleSyntaxError(f"{source}: " + "; ".join(errors))
    rules = []
    for r in doc["rules"]:
        vt = (ViolationType.SCHEMA_VIOLATION
              if r["predicate"] in ("null_check", "dtype")
              else ViolationType.VALUE_VIOLATION)
        rules.append(Rule(
            rule_id=r["id"], predicate=r["predicate"],
            params=r.get("params", {}),
            severity=_SEVERITIES[r.get("severity", "error")],
            column=r.get("column"),
            description=r.get("description", ""),
            violation_type=vt))
    return rules


def from_json_schema(schema: dict[str, Any],
                     severity: Severity = Severity.ERROR) -> list[Rule]:
    """Импорт контракта данных из JSON Schema -> детерминированные правила."""
    rules: list[Rule] = []
    props = schema.get("properties", {})
    required = set(schema.get("required", []))
    for col, spec in props.items():
        if col in required:
            rules.append(Rule(f"js.{col}.required", "null_check",
                              {"columns": [col]}, severity, column=col,
                              description=f"{col}: обязательное поле",
                              violation_type=ViolationType.SCHEMA_VIOLATION))
        lo, hi = spec.get("minimum"), spec.get("maximum")
        if lo is not None or hi is not None:
            rules.append(Rule(f"js.{col}.range", "range",
                              {"min": lo, "max": hi}, severity, column=col,
                              description=f"{col}: диапазон [{lo}; {hi}]"))
        if "pattern" in spec:
            rules.append(Rule(f"js.{col}.pattern", "regex",
                              {"pattern": spec["pattern"]}, severity,
                              column=col))
        if "enum" in spec:
            rules.append(Rule(f"js.{col}.enum", "allowed_values",
                              {"values": spec["enum"]}, severity, column=col))
    return rules
