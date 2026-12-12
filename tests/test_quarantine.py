"""Regression cases for quarantine triage, decisions and correction replay."""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest
from sqlalchemy import select

from dq_controller.engine import Dataset
from dq_controller.etl.pipeline import QualityPipeline, QualityPolicy
from dq_controller.etl.review import QuarantineReview, ReviewFilter, actions, reviews
from dq_controller.etl.sql import SQLLanding, batches, clean


@pytest.fixture
def setup(tmp_path):
    rules = tmp_path / "rules.yml"
    rules.write_text("""rules:
  - {id: required, predicate: null_check, column: amount}
  - {id: range, predicate: range, column: amount, params: {min: 0}}
""", encoding="utf-8")
    sink = SQLLanding(f"sqlite:///{tmp_path / 'etl.db'}")
    try:
        # Simulate a database written before review tables were introduced.
        with sink.engine.begin() as conn:
            reviews.drop(conn)
            actions.drop(conn)
        yield sink, rules, QuarantineReview(sink.engine)
    finally:
        sink.close()


def test_bulk_decision_uses_full_filtered_group(setup):
    sink, rules, queue = setup
    pipeline = QualityPipeline.from_files(rules, QualityPolicy("quarantine", 0))
    frame = pd.DataFrame({"amount": [-1] * 120 + [None] * 5 + [10]})
    sink.process(Dataset(frame, name="sales"), "load-1", pipeline)

    flags = ReviewFilter(rule="range")
    total, page = queue.page("sales", "load-1", flags, limit=50, offset=50)
    assert total == 120
    assert queue.historical_rule_counts("sales", "load-1") == {"range": 120, "required": 5}
    assert len(queue.correction_template("sales", "load-1", flags)) == 120
    assert [row["row_number"] for row in page] == list(range(50, 100))

    def release():
        return queue.decide("sales", "load-1", flags, "released", expected=total,
                            reviewer="operator", justification="Допустимый возврат")

    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(release) for _ in range(2)]
        outcomes = [call.exception(timeout=10) for call in calls]
    assert sum(error is None for error in outcomes) == 1
    assert sum(isinstance(error, ValueError) for error in outcomes) == 1
    assert queue.page("sales", "load-1", ReviewFilter())[0] == 5
    assert queue.page("sales", "load-1", ReviewFilter(status="released"))[0] == 120
    assert queue.history("sales", "load-1")[0]["row_count"] == 120
    with sink.engine.connect() as conn:
        assert len(conn.execute(select(clean)).all()) == 121
        assert conn.scalar(select(batches.c.report))["quarantine"] == 125


def test_rechecks_corrections_with_original_rules_and_keeps_source(setup):
    sink, rules, queue = setup
    pipeline = QualityPipeline.from_files(rules, QualityPolicy("quarantine", 0))
    sink.process(Dataset(pd.DataFrame({"amount": [-1, -2], "currency": ["RUB", "RUB"]}), name="sales"),
                 "load-2", pipeline)
    notes = {"reviewer": "operator", "justification": "Сверено с системой-источником"}
    with pytest.raises(ValueError, match="перепроверка не пройдена"):
        queue.correct("sales", "load-2", {0: {"amount": 5}, 1: {"amount": -2}}, pipeline,
                      **notes)
    assert queue.counts("sales", "load-2") == {}
    rules.write_text(rules.read_text(encoding="utf-8") + "\n# new version", encoding="utf-8")
    changed = QualityPipeline.from_files(rules, QualityPolicy("quarantine", 0))
    with pytest.raises(ValueError, match="исходные версии"):
        queue.correct("sales", "load-2", {0: {"amount": 5}}, changed, **notes)
    queue.correct("sales", "load-2", {0: {"amount": 5}}, pipeline, **notes)
    queue.decide("sales", "load-2", ReviewFilter(row_number=1), "rejected",
                 expected=1, **notes)
    assert queue.counts("sales", "load-2") == {"released": 1, "rejected": 1}
    _, source = queue.page("sales", "load-2", ReviewFilter(status="released"))
    assert source[0]["payload"] == {"amount": -1, "currency": "RUB"}
    with sink.engine.connect() as conn:
        assert conn.scalar(select(clean.c.payload)) == {"amount": 5, "currency": "RUB"}


def test_only_batch_block_and_cannot_override_broken_schema(setup):
    sink, rules, queue = setup
    pipeline = QualityPipeline.from_files(rules, QualityPolicy("strict", 0))
    sink.process(Dataset(pd.DataFrame({"amount": [-1, 5, 6]}), name="sales"),
                 "strict", pipeline)
    flags = ReviewFilter(batch_only=True)
    total, rows = queue.page("sales", "strict", flags)
    assert total == 2 and [row["row_number"] for row in rows] == [1, 2]
    queue.decide("sales", "strict", flags, "released", expected=2,
                 reviewer="operator", justification="Строки чистые")
    sink.process(Dataset(pd.DataFrame({"wrong": [1]}), name="sales"),
                 "schema", pipeline)
    with pytest.raises(ValueError, match="требуют исправления"):
        queue.decide("sales", "schema", ReviewFilter(), "released", expected=1,
                     reviewer="operator", justification="Не должно пройти")
