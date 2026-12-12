import os
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from dq_controller.engine import AdaptiveLevel, Dataset
from dq_controller.etl import feedback as fb
from dq_controller.etl.pipeline import QualityPipeline, QualityPolicy
from dq_controller.etl.profile import build_profile
from dq_controller.etl.sql import SQLLanding
from dq_controller.security.pii import PIIMasker


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_operator_roundtrip(tmp_path, backend):
    url = os.getenv("DQ_TEST_POSTGRES_URL") if backend == "postgres" else (
        "sqlite:///" + (tmp_path / "test.db").as_posix())
    if not url:
        pytest.skip("нужен тестовый PostgreSQL")
    sink = SQLLanding(url)
    try:
        if backend == "sqlite":
            fb.catalog.create_all(sink.engine)
        else:
            from dq_controller.db.migrate import upgrade
            upgrade(sink.engine)
        profile = tmp_path / "profile.zip"
        rules = tmp_path / "rules.yml"
        rules.write_text("rules: []")
        frame = pd.DataFrame({"x": np.linspace(0, 10, 300)})
        build_profile(frame, profile, ["x"], quantile=0.25)

        def fresh():
            return QualityPipeline.from_files(rules, QualityPolicy("quarantine", 0), profile)

        name = "expert_" + uuid4().hex
        ds = Dataset(frame, name=name)
        old = sink.process(ds, "before", fresh())
        assert old["sampled"] == 40 and old["threshold_revision"] == 0
        scope = fb.Scope(name, old["profile_version"], old["rules_version"])
        with sink.engine.connect() as conn:
            rows = conn.execute(select(fb.samples).where(scope.where(fb.samples))).mappings().all()
        assert sum(r["source"] == "random" for r in rows) == 20
        # A second batch lets the candidate retain at least 20 reviewed labels.
        sink.process(ds, "more", fresh())
        with sink.engine.connect() as conn:
            rows = conn.execute(select(fb.samples).where(scope.where(fb.samples))).mappings().all()
        cut = np.median([r["score"] for r in rows if r["source"] == "random"])
        answers = {(r["batch_id"], r["row_number"]): bool(r["score"] >= cut)
                   for r in rows if r["source"] == "random"}
        fb.label(sink.engine, scope, 0, answers, "test")
        with pytest.raises(ValueError):
            fb.label(sink.engine, scope, 0, answers, "other")
        with sink.engine.connect() as conn:
            proposal = fb.propose(conn, scope, 0, 1, batches=["before", "more"])
        sink.process(ds, "during_review", fresh())
        with sink.engine.connect() as conn:
            assert fb.propose(conn, scope, 0, 1)["remaining"] == 20
        assert proposal["threshold"] >= cut and proposal["support"] >= 20
        assert fb.publish(sink.engine, scope, 0, "test", proposal=proposal) == 1
        with pytest.raises(ValueError):
            fb.publish(sink.engine, scope, 0, "other", proposal=proposal)
        sink.close()
        sink = SQLLanding(url)
        new = sink.process(ds, "after", fresh())
        assert new["threshold_revision"] == 1
        assert new["quarantine"] < old["quarantine"]
        assert sink.process(ds, "before", fresh())["threshold_revision"] == 0
        assert sink.process(Dataset(frame, name=name + "_new"), "1", fresh())["threshold_revision"] == 0
        assert fb.publish(sink.engine, scope, 1, "test", restore=0) == 2
        restored = sink.process(ds, "restored", fresh())
        assert restored["threshold_revision"] == 2
        assert restored["quarantine"] == old["quarantine"]
        print(backend, [(r["threshold_revision"], r["adaptive_threshold"], r["quarantine"])
                        for r in [old, new, restored]])
    finally:
        sink.close()


def test_ties_and_support():
    model = AdaptiveLevel()
    for i in range(40):
        model.add_feedback(0.5, i >= 20)
    assert model.recalibrate_from_feedback(1) is None
    assert model.recalibrate_from_feedback(0.5) == 0.5


def test_chronology():
    pipeline = QualityPipeline.from_files("rules/examples/nyc_tlc.yaml", QualityPolicy("quarantine", 0))
    df = pd.DataFrame({"trip_distance": [1] * 4, "tpep_pickup_datetime": ["2024-01-02"] * 4,
                       "tpep_dropoff_datetime": ["2024-01-01", "2024-01-02", "invalid", None]})
    assert pipeline.evaluate(Dataset(df)).clean_mask.tolist() == [False, True, False, False]


def test_preview_redaction_and_retry(tmp_path, monkeypatch):
    from dq_controller.alerts import AlertManager
    from dq_controller.storage.store import MetadataStore
    value = {"inner": [{"email": "test@example.invalid", "amount": 12}], "raw_base64": "sample"}
    safe = PIIMasker().mask_payload(value)
    assert safe["inner"] == [{"email": "[PII]", "amount": 12}] and safe["raw_base64"] == "[PII]"
    assert value["raw_base64"] == "sample"
    store = MetadataStore("sqlite:///" + (tmp_path / "meta.db").as_posix())
    store.add_alert("ds", "validity", 0.8, 0.9)
    mgr = AlertManager(store)
    assert mgr.retry_pending() == 0
    monkeypatch.setattr(mgr, "_deliver", lambda alert: True)
    assert mgr.retry_pending() == 1 and mgr.retry_pending() == 0
    store.engine.dispose()

def test_chunk_global_policy_and_replay(tmp_path):
    from dq_controller.etl.chunks import file_chunks, load_chunks
    from dq_controller.etl.sql import batches, quarantine
    sink = SQLLanding("sqlite:///" + (tmp_path / "chunks.db").as_posix())
    file = tmp_path / "f.csv"
    pd.DataFrame({"Amount": [10, 11, -1, 13], "Time": [1, 2, 3, 4]}).to_csv(file, index=False)
    rules = tmp_path / "range.yml"
    rules.write_text("rules: [{id: r, predicate: range, params: {min: 0}, column: Amount}]")
    pipe = QualityPipeline.from_files(rules, QualityPolicy("quarantine", 0.8))
    r = load_chunks(sink, file_chunks(file, 2), "d", "b", pipe)
    assert r["quarantine"] == 4 and r["metrics"]["validity"] == 0.75
    assert load_chunks(sink, file_chunks(file, 3), "d", "b", pipe)["replayed"]
    with sink.engine.connect() as conn:
        assert sorted(conn.scalars(select(quarantine.c.row_number))) == [0, 1, 2, 3]
    pipe = QualityPipeline.from_files(rules, QualityPolicy("quarantine", 0.7))
    ok = load_chunks(sink, file_chunks(file, 2), "d", "b2", pipe)
    assert ok["clean"] == 3 and ok["quarantine"] == 1

    def broken():
        yield pd.DataFrame({"Amount": [1]})
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        load_chunks(sink, broken(), "d", "failed", pipe)
    with sink.engine.connect() as conn:
        assert set(conn.scalars(select(batches.c.batch_id))) == {"b", "b2"}
    sink.close()


def test_selection_and_chronological_split():
    from experiments.exp1_creditcard import split
    from experiments.exp2_calibration import choose
    frame = pd.DataFrame({"Time": np.repeat(np.arange(100), 5)})
    blocks = split(frame)
    assert sum(map(len, blocks)) == len(frame)
    assert all(a.Time.max() < b.Time.min() for a, b in zip(blocks, blocks[1:]))
    scores = np.arange(600) / 600
    _, groups = AdaptiveLevel.select_for_labeling(
        scores, np.arange(600), 40, np.random.RandomState(9), return_parts=True)
    assert np.array_equal(groups["random"], np.random.RandomState(9).choice(600, 20, replace=False))
    assert not set(groups["random"]) & set(groups["top"])
    assert choose(scores, np.zeros(600), 0.1, 11, "hybrid") == 0.1


def test_ui_feedback(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    from dq_controller.etl.feedback import samples
    path = Path(__file__).resolve().parents[1] / "ui/app.py"
    url = "sqlite:///" + (tmp_path / "ui.db").as_posix()
    sink = SQLLanding(url)
    fb.catalog.create_all(sink.engine)
    with sink.engine.begin() as conn:
        conn.execute(samples.insert(), [dict(dataset="ds", profile_version="prof", rules_version="r",
                     batch_id="batch", row_number=i, score=0.6 + i / 100, source="random",
                     label=True if i else None, threshold=0.5, revision=0, features=[]) for i in range(20)])
    monkeypatch.setenv("DQ_DB_URL", url)
    monkeypatch.setenv("DQ_TARGET_URL", url)
    monkeypatch.setenv("DQ_QUARANTINE_REVIEW_TOKEN", "test-token")
    app = AppTest.from_string(
        f"import sys, os\nsys.path.insert(0, {str(path.parent)!r})\n"
        "from views import expert\nfrom sqlalchemy import create_engine\n"
        "expert.render(create_engine(os.environ['DQ_TARGET_URL']))"
    ).run(timeout=45)
    assert not app.exception
    app.text_input(key="quarantine_token").set_value("test-token").run(timeout=45)
    assert not app.exception
    next(box for box in app.selectbox if box.label == "Метка эксперта").set_value("Аномалия")
    next(btn for btn in app.button if btn.label == "Сохранить метки").click().run(timeout=45)
    assert not app.exception
    next(btn for btn in app.button if btn.label.startswith("Опубликовать")).click().run(timeout=45)
    assert not app.exception
    with sink.engine.connect() as conn:
        assert conn.scalar(select(fb.versions.c.revision)) == 1
    sink.close()
