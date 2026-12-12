"""Тесты подсистем: DSL правил, хранилище, PII, параллелизм, CLI-gate."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dq_controller.engine import Context, Dataset, DeterministicLevel, \
    QualityMetrics
from dq_controller.parallel.executor import ParallelExecutor
from dq_controller.rules.dsl import (RuleSyntaxError, from_json_schema,
                                     load_rules, validate_document)
from dq_controller.security.pii import PIIMasker
from dq_controller.storage.store import MetadataStore

ROOT = Path(__file__).resolve().parents[1]


# DSL правил
def test_load_example_rules():
    rules = load_rules(ROOT / "rules" / "examples" / "basic.yaml")
    assert {r.rule_id for r in rules} == \
        {"R_time_amount_notnull", "R_amount_range", "R_amount_sigma"}


def test_all_examples_valid():
    for f in (ROOT / "rules" / "examples").glob("*.yaml"):
        assert load_rules(f), f


def test_dsl_syntax_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("rules:\n  - id: x\n    predicate: nope\n", encoding="utf-8")
    with pytest.raises(RuleSyntaxError):
        load_rules(bad)


def test_validate_document_reports_missing_params():
    errs = validate_document(
        {"rules": [{"id": "r", "predicate": "regex", "column": "c"}]})
    assert any("pattern" in e for e in errs)


def test_json_schema_import():
    schema = {"properties": {"age": {"minimum": 0, "maximum": 120},
                             "email": {"pattern": "^.+@.+$"}},
              "required": ["email"]}
    rules = from_json_schema(schema)
    ids = {r.rule_id for r in rules}
    assert {"js.age.range", "js.email.pattern", "js.email.required"} <= ids


# хранилище метаданных
def test_store_roundtrip(tmp_path):
    store = MetadataStore(f"sqlite:///{tmp_path / 'm.db'}")
    m = QualityMetrics(dataset="d1", n_records=10, validity=0.9,
                       completeness={"a": 0.95}, anomaly_rate=0.1)
    assert store.save_metrics(m) >= 4
    hist = store.metric_history("d1", "validity")
    assert len(hist) == 1 and hist[0][1] == 0.9
    v1 = store.save_rule_version("r1", {"predicate": "range"})
    v2 = store.save_rule_version("r1", {"predicate": "range", "min": 0})
    assert (v1, v2) == (1, 2)
    store.add_feedback("v1", "d1", 0.7, True)
    assert store.feedback_items("d1") == [(0.7, True)]
    store.add_alert("d1", "validity", 0.8, 0.95)
    assert len(store.pending_alerts()) == 1


def test_store_verdict_score_context_roundtrip(tmp_path):
    from sqlalchemy.orm import Session

    from dq_controller.engine.types import (Severity, Verdict, VerdictStatus,
                                            ViolationType)
    from dq_controller.storage.models import VerdictRow

    store = MetadataStore(f"sqlite:///{tmp_path / 'c.db'}")
    v = Verdict(record_id=7, rule_id="adaptive.isolation_forest",
                status=VerdictStatus.FAILED, severity=Severity.WARNING,
                violation_type=ViolationType.STATISTICAL_ANOMALY,
                detail="аномалия", score=0.62,
                context={"threshold": 0.5,
                         "features": [{"name": "a", "value": 9.0, "z": 8.1}]})
    store.save_verdicts("d1", [v])
    with Session(store.engine) as s:
        row = s.query(VerdictRow).one()
    assert row.score == 0.62
    assert row.context["features"][0]["name"] == "a"


def test_store_automigration_adds_columns(tmp_path):
    """Открытие БД со старой схемой verdicts (без score/context)
    добавляет недостающие колонки через ALTER TABLE."""
    from sqlalchemy import create_engine, inspect, text

    url = f"sqlite:///{tmp_path / 'old.db'}"
    eng = create_engine(url)
    with eng.begin() as c:
        c.execute(text(
            "CREATE TABLE verdicts (id INTEGER PRIMARY KEY, "
            "verdict_id VARCHAR(32), dataset VARCHAR(128), "
            "record_id VARCHAR(64), rule_id VARCHAR(128), "
            "status VARCHAR(16), severity INTEGER, "
            "violation_type VARCHAR(32), column_name VARCHAR(128), "
            "detail TEXT, ts FLOAT)"))
    eng.dispose()
    store = MetadataStore(url)
    cols = {c["name"] for c in inspect(store.engine).get_columns("verdicts")}
    assert {"score", "context"} <= cols


# PII-маскирование
def test_pii_detect_and_mask():
    df = pd.DataFrame({"email": ["ivan@mail.ru", "p@q.com"],
                       "card_number": ["4276 1600 1234 5678", "5555444433332222"],
                       "amount": [10.5, 20.0]})
    masker = PIIMasker()
    cols = masker.detect_columns(df)
    assert "email" in cols and "card_number" in cols and "amount" not in cols
    masked = masker.mask_dataframe(df)
    assert masked["email"].str.startswith("pii_").all()
    assert (masked["amount"] == df["amount"]).all()


def test_pii_mask_text():
    t = PIIMasker().mask_text("клиент ivan@mail.ru, карта 4276160012345678")
    assert "ivan@mail.ru" not in t and "4276160012345678" not in t


# параллельное исполнение
def test_parallel_equals_serial():
    rng = np.random.RandomState(0)
    df = pd.DataFrame({"v": rng.normal(0, 1, 20000)})
    df.loc[::1000, "v"] = np.nan
    from dq_controller.engine import Rule
    det = DeterministicLevel([Rule("r", "null_check", {"columns": ["v"]})])
    serial = det.run_mask_only(Dataset(records=df), Context())
    par = ParallelExecutor(det, n_jobs=2, chunk_size=5000).run_mask(df, Context())
    assert (serial.to_numpy() == par.to_numpy()).all()


# CLI gate
def test_cli_gate_pass_and_fail(tmp_path):
    good = tmp_path / "good.csv"
    pd.DataFrame({"Time": [1, 2, 3], "Amount": [10, 20, 30]}).to_csv(
        good, index=False)
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"Time": [1, None, 3],
                  "Amount": [10, -5, 200000]}).to_csv(bad, index=False)
    rules = ROOT / "rules" / "examples" / "basic.yaml"
    junit = tmp_path / "report.xml"

    r_ok = subprocess.run(
        [sys.executable, "-m", "dq_controller.cli", "gate", "--data",
         str(good), "--rules", str(rules)], capture_output=True, cwd=ROOT)
    assert r_ok.returncode == 0, r_ok.stdout.decode(errors="replace")

    r_bad = subprocess.run(
        [sys.executable, "-m", "dq_controller.cli", "gate", "--data",
         str(bad), "--rules", str(rules), "--junit", str(junit)],
        capture_output=True, cwd=ROOT)
    assert r_bad.returncode == 1
    assert junit.exists() and b"failure" in junit.read_bytes()


def test_parallel_unique_catches_duplicates_between_chunks():
    from dq_controller.engine import Rule

    df = pd.DataFrame({"id": [1, 2, 1, 3], "value": [0, -1, 0, 0]})
    det = DeterministicLevel([
        Rule("unique", "unique", column="id"),
        Rule("range", "range", {"min": 0}, column="value"),
    ])
    executor = ParallelExecutor(det, n_jobs=2, chunk_size=2)
    assert executor.run_mask(df, Context()).tolist() == [False, True, True, False]


@pytest.mark.parametrize("document", [
    {"rules": None},
    {"rules": [{"id": "r", "predicate": []}]},
    {"rules": [{"id": "r", "predicate": "range", "params": None}]},
    {"rules": [{"id": "r", "predicate": "regex", "column": "x",
                "params": {"pattern": "["}}]},
])
def test_invalid_rule_document_is_reported(document):
    assert validate_document(document)


@pytest.mark.parametrize("rule", [
    {"id": "range", "predicate": "range", "column": "x", "params": {"min": "zero"}},
    {"id": "range", "predicate": "range", "column": "x", "params": {"min": 5, "max": 2}},
    {"id": "domain", "predicate": "allowed_values", "column": "x", "params": {"values": "yes"}},
    {"id": "domain", "predicate": "allowed_values", "column": "x", "params": {"values": [[]]}},
    {"id": "dtype", "predicate": "dtype", "column": "x", "params": {"dtype": "other"}},
    {"id": "sigma", "predicate": "sigma_rule", "column": "x", "params": {"k": 0}},
])
def test_rule_configuration_rejects_invalid_values(rule):
    assert validate_document({"rules": [rule]})


def test_missing_drift_is_not_persisted_as_measurement(tmp_path):
    store = MetadataStore(f"sqlite:///{tmp_path / 'metrics.db'}")
    metrics = QualityMetrics(dataset="sales", n_records=2,
                             drift={"x": {"D": float("nan")}})
    store.save_metrics(metrics)
    assert store.metric_history("sales", "drift_D") == []
