"""REST API (FastAPI): валидация, вердикты, обратная связь, оповещения.

Запуск:  uvicorn dq_controller.api.app:app --port 8000
"""
from __future__ import annotations

import os
from threading import Lock
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from ..engine import Context, Dataset, HybridEngine, StatisticalLevel
from ..rules.dsl import RuleSyntaxError, load_rules, validate_document
from ..storage.store import MetadataStore

DB_URL = os.environ.get("DQ_DB_URL", "sqlite:///dq_metadata.db")
RULES_PATH = os.environ.get("DQ_RULES", "rules/examples/basic.yaml")

app = FastAPI(title="DQ-Controller API", version="0.1.0")
store = MetadataStore(DB_URL)

# состояние процесса для Prometheus-эндпоинта /metrics:
# счётчики накапливаются, гейджи отражают последнюю валидацию датасета
_prom_lock = Lock()
_prom: dict[str, dict[str, float]] = {
    "dq_validations_total": {}, "dq_verdicts_total": {},
    "dq_validity": {}, "dq_anomaly_rate": {},
}


class ValidateRequest(BaseModel):
    dataset: str
    records: list[dict[str, Any]]


class FeedbackRequest(BaseModel):
    verdict_id: str
    dataset: str
    score: float = 0.0
    is_true_positive: bool


class RulesDocument(BaseModel):
    document: dict[str, Any]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/validate")
def validate(req: ValidateRequest) -> dict:
    try:
        rules = load_rules(RULES_PATH)
    except (OSError, RuleSyntaxError, UnicodeError) as exc:
        raise HTTPException(status_code=503, detail="Правила проверки недоступны") from exc
    df = pd.DataFrame(req.records)
    engine = HybridEngine(rules, statistical=StatisticalLevel())
    result = engine.validate(Dataset(records=df, name=req.dataset), Context())
    store.save_verdicts(req.dataset, result.verdicts)
    store.save_metrics(result.metrics)
    d = req.dataset
    with _prom_lock:
        _prom["dq_validations_total"][d] = \
            _prom["dq_validations_total"].get(d, 0) + 1
        _prom["dq_verdicts_total"][d] = \
            _prom["dq_verdicts_total"].get(d, 0) + len(result.verdicts)
        _prom["dq_validity"][d] = result.metrics.validity
        _prom["dq_anomaly_rate"][d] = result.metrics.anomaly_rate
    return {
        "dataset": req.dataset, "passed": result.passed,
        "n_records": len(df), "n_verdicts": len(result.verdicts),
        "validity": result.metrics.validity,
        "verdicts": [
            {"verdict_id": v.verdict_id, "record_id": str(v.record_id),
             "rule_id": v.rule_id, "severity": int(v.severity),
             "type": v.violation_type.value, "detail": v.detail}
            for v in result.verdicts[:100]],
    }


@app.post("/feedback")
def feedback(req: FeedbackRequest) -> dict:
    """Разметка срабатывания экспертом (контур адаптивной калибровки)."""
    store.add_feedback(req.verdict_id, req.dataset, req.score,
                       req.is_true_positive)
    return {"accepted": True}


@app.post("/rules/validate")
def rules_validate(req: RulesDocument) -> dict:
    errors = validate_document(req.document)
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    return {"valid": True}


_PROM_META = {
    "dq_validations_total": ("counter", "Число вызовов /validate"),
    "dq_verdicts_total": ("counter", "Число вынесенных вердиктов"),
    "dq_validity": ("gauge", "Validity последней валидации"),
    "dq_anomaly_rate": ("gauge", "Доля аномалий последней валидации"),
}


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> str:
    """Prometheus exposition format (text/plain, version 0.0.4)."""
    lines: list[str] = []
    with _prom_lock:
        snapshot = {name: values.copy() for name, values in _prom.items()}
    for name, values in snapshot.items():
        mtype, help_ = _PROM_META[name]
        lines.append(f"# HELP {name} {help_}")
        lines.append(f"# TYPE {name} {mtype}")
        for ds_name, v in values.items():
            escape = chr(92)
            label = ds_name.replace(escape, escape * 2)
            label = label.replace('"', escape + '"').replace(chr(10), escape + "n")
            lines.append(f'{name}{{dataset="{label}"}} {v}')
    return "\n".join(lines) + "\n"


@app.get("/metrics/{dataset}/{metric}")
def metric_history(dataset: str, metric: str) -> dict:
    hist = store.metric_history(dataset, metric)
    return {"dataset": dataset, "metric": metric,
            "points": [{"ts": t, "value": v} for t, v in hist]}
