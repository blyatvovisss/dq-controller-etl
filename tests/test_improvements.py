"""Unit-тесты улучшений: отбор разметки, Page-Hinkley, параллельный
скоринг, карантин CLI, Prometheus-эндпоинт."""
import numpy as np
import pandas as pd
import pytest

from dq_controller.engine import AdaptiveLevel, PageHinkleyDetector
from dq_controller.parallel.executor import parallel_scores


# отбор срабатываний на разметку
def test_select_for_labeling_strategies():
    rng = np.random.RandomState(0)
    scores = rng.uniform(0, 1, 1000)
    candidates = np.arange(100, 400)

    for strategy in ("random", "active", "hybrid"):
        pick = AdaptiveLevel.select_for_labeling(
            scores, candidates, 40, np.random.RandomState(1), strategy)
        assert len(pick) == 40
        assert len(set(pick.tolist())) == 40          # без дубликатов
        assert set(pick.tolist()) <= set(candidates.tolist())

    # hybrid содержит верхние по score элементы пула
    pick = AdaptiveLevel.select_for_labeling(
        scores, candidates, 40, np.random.RandomState(1), "hybrid")
    top20 = candidates[np.argsort(scores[candidates])[-20:]]
    assert set(top20.tolist()) <= set(pick.tolist())

    # active — наименее уверенные
    pick = AdaptiveLevel.select_for_labeling(
        scores, candidates, 40, np.random.RandomState(1), "active")
    bottom40 = candidates[np.argsort(scores[candidates])[:40]]
    assert set(pick.tolist()) == set(bottom40.tolist())


def test_select_for_labeling_small_pool_and_errors():
    scores = np.arange(10.0)
    pool = np.array([1, 2, 3])
    pick = AdaptiveLevel.select_for_labeling(
        scores, pool, 40, np.random.RandomState(0), "hybrid")
    assert set(pick.tolist()) == {1, 2, 3}            # пул меньше партии
    with pytest.raises(ValueError):
        AdaptiveLevel.select_for_labeling(
            scores, np.arange(10), 5, np.random.RandomState(0), "unknown")


# Page-Hinkley
def test_page_hinkley_detects_mean_shift():
    rng = np.random.RandomState(42)
    det = PageHinkleyDetector()
    fired_at = None
    for i in range(20_000):
        x = rng.normal(0, 1) + (3.0 if i >= 10_000 else 0.0)
        if det.update(x):
            fired_at = i
            break
    assert fired_at is not None and fired_at >= 10_000
    assert fired_at - 10_000 < 500                    # задержка << окна KS


def test_page_hinkley_silent_on_stationary():
    rng = np.random.RandomState(7)
    det = PageHinkleyDetector()
    assert not any(det.update(rng.normal(0, 1)) for _ in range(50_000))


def test_page_hinkley_detects_downward_shift():
    rng = np.random.RandomState(3)
    det = PageHinkleyDetector()
    fired = False
    for i in range(5_000):
        if det.update(rng.normal(0, 1) - (3.0 if i >= 1_000 else 0.0)):
            fired = True
            break
    assert fired


# параллельный IF-скоринг
def test_parallel_scores_equivalent_to_sequential():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(0, 1, (600, 5)),
                     columns=list("abcde"))
    ada = AdaptiveLevel(n_estimators=50, max_samples=256).fit(X)
    seq = ada.scores(X)
    par = parallel_scores(ada, X, n_jobs=2, chunk_size=100)
    assert np.allclose(seq, par)

    ada.threshold = float(np.quantile(seq, 0.95))
    m1 = ada.predict_mask(X, n_jobs=1)
    assert m1.sum() > 0
    # малый батч: parallel-путь короткого замыкания эквивалентен
    m2 = ada.predict_mask(X, n_jobs=2)
    assert m1.equals(m2)


# карантин CLI
@pytest.fixture
def batch_files(tmp_path):
    def make(n_bad: int, n: int = 100):
        df = pd.DataFrame({"Time": np.arange(n, dtype=float),
                           "Amount": np.full(n, 10.0)})
        df.loc[: n_bad - 1, "Amount"] = -1.0          # нарушение R_amount_range
        data = tmp_path / "batch.csv"
        df.to_csv(data, index=False)
        return (str(data), str(tmp_path / "bad.csv"),
                str(tmp_path / "clean.csv"))
    return make


def test_gate_quarantine_soft_fail(batch_files):
    from dq_controller.cli import main
    data, bad, clean = batch_files(n_bad=5)
    rc = main(["gate", "--data", data, "--rules",
               "rules/examples/basic.yaml", "--min-validity", "0.9",
               "--quarantine", bad, "--output", clean])
    assert rc == 0                                    # мягкий режим
    assert len(pd.read_csv(bad)) == 5
    assert len(pd.read_csv(clean)) == 95
    assert (pd.read_csv(clean)["Amount"] >= 0).all()


def test_gate_quarantine_dirty_batch_still_fails(batch_files):
    from dq_controller.cli import main
    data, bad, clean = batch_files(n_bad=50)
    rc = main(["gate", "--data", data, "--rules",
               "rules/examples/basic.yaml", "--min-validity", "0.9",
               "--quarantine", bad])
    assert rc == 1                                    # аварийная партия


def test_gate_hard_fail_without_quarantine(batch_files):
    from dq_controller.cli import main
    data, _, _ = batch_files(n_bad=5)
    rc = main(["gate", "--data", data, "--rules",
               "rules/examples/basic.yaml", "--min-validity", "0.9"])
    assert rc == 1                                    # блокирующие вердикты


def test_gate_persists_to_metadata_store(batch_files, tmp_path):
    from sqlalchemy.orm import Session

    from dq_controller.cli import main
    from dq_controller.storage.models import MetricRow, VerdictRow
    from dq_controller.storage.store import MetadataStore

    data, bad, clean = batch_files(n_bad=5)
    db_url = f"sqlite:///{tmp_path / 'meta.db'}"
    rc = main(["gate", "--data", data, "--rules",
               "rules/examples/basic.yaml", "--min-validity", "0.9",
               "--quarantine", bad, "--output", clean,
               "--name", "gate_batch", "--db-url", db_url])
    assert rc == 0
    store = MetadataStore(db_url)
    with Session(store.engine) as s:
        n_verdicts = s.query(VerdictRow).filter_by(
            dataset="gate_batch").count()
        validity = s.query(MetricRow.value).filter_by(
            dataset="gate_batch", metric="validity").scalar()
    assert n_verdicts >= 5                            # нарушители записаны
    assert validity == pytest.approx(0.95)


# Prometheus-эндпоинт
def test_prometheus_metrics_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("DQ_DB_URL", f"sqlite:///{tmp_path / 'api.db'}")
    from fastapi.testclient import TestClient
    from dq_controller.api.app import app
    client = TestClient(app)
    r = client.post("/validate", json={
        "dataset": "prom_test",
        "records": [{"Time": 1, "Amount": -5}, {"Time": 2, "Amount": 10}]})
    assert r.status_code == 200
    body = client.get("/metrics").text
    assert 'dq_validations_total{dataset="prom_test"} 1' in body
    assert 'dq_validity{dataset="prom_test"}' in body
    assert "# TYPE dq_validity gauge" in body


def test_api_does_not_pass_when_rules_are_missing(tmp_path, monkeypatch):
    from importlib import import_module

    from fastapi.testclient import TestClient

    monkeypatch.setenv("DQ_DB_URL", f"sqlite:///{tmp_path / 'api.db'}")
    module = import_module("dq_controller.api.app")
    monkeypatch.setattr(module, "RULES_PATH", tmp_path / "not-found.yml")
    client = TestClient(module.app)
    response = client.post("/validate", json={"dataset": "sales", "records": [{"Time": 1}]})
    assert response.status_code == 503


def test_prometheus_escapes_dataset_label(tmp_path, monkeypatch):
    from importlib import import_module

    from fastapi.testclient import TestClient

    monkeypatch.setenv("DQ_DB_URL", f"sqlite:///{tmp_path / 'api.db'}")
    module = import_module("dq_controller.api.app")
    monkeypatch.setattr(module, "store", module.MetadataStore(f"sqlite:///{tmp_path / 'label.db'}"))
    client = TestClient(module.app)
    dataset = 'sales"north\\south\n2026'
    assert client.post("/validate", json={
        "dataset": dataset, "records": [{"Time": 1, "Amount": 7}],
    }).status_code == 200
    assert r'dq_validations_total{dataset="sales\"north\\south\n2026"} 1' in client.get("/metrics").text
