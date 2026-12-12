"""Acceptance tests for downstream release delivery and crash-safe retries."""
from dataclasses import asdict

import pandas as pd
import pytest
from sqlalchemy import (CheckConstraint, Column, Integer, MetaData, Table, Text,
                        create_engine, event, select)

from dq_controller.cli import main
from dq_controller.engine import Dataset
from dq_controller.etl.delivery import ReleaseDelivery, delivery_counts, outbox
from dq_controller.etl.pipeline import QualityPipeline, QualityPolicy
from dq_controller.etl.review import QuarantineReview, ReviewFilter
from dq_controller.etl.sql import SQLLanding, clean


@pytest.fixture
def flow(tmp_path):
    rules = tmp_path / "rules.yml"
    rules.write_text("""rules:
  - {id: required, predicate: null_check, column: amount}
  - {id: range, predicate: range, column: amount, params: {min: 0}}
""", encoding="utf-8")
    pipeline = QualityPipeline.from_files(rules, QualityPolicy("quarantine", 0))
    landing = SQLLanding(f"sqlite:///{(tmp_path / 'landing.db').as_posix()}")
    target = create_engine(f"sqlite:///{(tmp_path / 'end.db').as_posix()}")
    tables = MetaData()
    purchases = Table("purchases", tables, Column("amount", Integer, nullable=False),
                      Column("currency", Text, nullable=False),
                      CheckConstraint("amount >= -20"))
    tables.create_all(target)
    queue = QuarantineReview(landing.engine)
    notes = {"reviewer": "operator", "justification": "проверено"}
    try:
        yield pipeline, landing, target, purchases, queue, notes
    finally:
        landing.close()
        target.dispose()


def _rows(target, table):
    with target.connect() as conn:
        return conn.execute(select(table)).all()


def test_delivers_a_correction_after_original_run(flow, monkeypatch):
    pipeline, landing, target, purchases, queue, notes = flow
    batch = Dataset(pd.DataFrame({"amount": [-30, 75], "currency": ["RUB", "RUB"]}), name="sales")
    landing.process(batch, "yesterday", pipeline)
    delivery = ReleaseDelivery(landing.engine, target, purchases.name,
                               {"amount": "amount", "currency": "currency"})
    assert delivery.run("sales").delivered == 0
    queue.correct("sales", "yesterday", {0: {"amount": 30}}, pipeline, **notes)
    assert delivery_counts(landing.engine, "sales", "yesterday")["pending"] == 1

    def crash(*args):
        raise RuntimeError("interrupted after target commit")

    with monkeypatch.context() as patch:
        patch.setattr(delivery, "_acknowledge", crash)
        with pytest.raises(RuntimeError, match="interrupted"):
            delivery.run("sales")
    assert _rows(target, purchases) == [(30, "RUB")]
    assert delivery_counts(landing.engine, "sales", "yesterday")["pending"] == 1
    assert delivery.run("sales").delivered == 1
    assert delivery.run("sales").delivered == 0
    assert _rows(target, purchases) == [(30, "RUB")]
    assert delivery_counts(landing.engine, "sales", "yesterday")["delivered"] == 1


def test_bad_row_does_not_block_later_delivery(flow, monkeypatch):
    from dq_controller.etl import delivery as worker

    pipeline, landing, target, purchases, queue, notes = flow
    batch = Dataset(pd.DataFrame({"amount": [-10, -30], "currency": ["RUB", "RUB"]}), name="sales")
    landing.process(batch, "batch", pipeline)
    queue.decide("sales", "batch", ReviewFilter(), "released", expected=2, **notes)
    delivery = ReleaseDelivery(landing.engine, target, purchases.name,
                               {"amount": "amount", "currency": "currency"})
    monkeypatch.setattr(worker, "clock", lambda: 100.0)
    assert asdict(delivery.run("sales")) == {"delivered": 1, "retry": 1}
    assert _rows(target, purchases) == [(-10, "RUB")]
    assert delivery_counts(landing.engine, "sales", "batch") == {
        "delivered": 1, "pending": 0, "retry": 1,
    }
    assert delivery.run("sales").retry == 0
    monkeypatch.setattr(worker, "clock", lambda: 103.0)
    assert delivery.run("sales").retry == 1


def test_release_rolls_back_if_enqueue_fails(flow):
    pipeline, landing, target, purchases, queue, notes = flow
    landing.process(Dataset(pd.DataFrame({"amount": [-1]}), name="sales"), "batch", pipeline)

    def fail(conn, cursor, statement, params, context, executemany):
        if statement.startswith("INSERT INTO dq_etl_release_outbox"):
            raise RuntimeError("cannot enqueue")

    event.listen(landing.engine, "before_cursor_execute", fail)
    with pytest.raises(RuntimeError, match="cannot enqueue"):
        queue.decide("sales", "batch", ReviewFilter(), "released", expected=1, **notes)
    event.remove(landing.engine, "before_cursor_execute", fail)
    assert queue.counts("sales", "batch") == {}
    assert _rows(landing.engine, clean) == []
    assert _rows(landing.engine, outbox) == []


def test_cli_backfills_existing_approvals_without_duplicates(flow, capsys):
    import json

    pipeline, landing, target, purchases, queue, notes = flow
    landing.process(Dataset(pd.DataFrame({"amount": [-4], "currency": ["RUB"]}), name="sales"),
                    "old", pipeline)
    queue.decide("sales", "old", ReviewFilter(), "released", expected=1, **notes)
    # Simulate decisions created before the outbox was added.
    with landing.engine.begin() as conn:
        conn.execute(outbox.delete())
    args = ["deliver-releases", "--landing-url", str(landing.engine.url),
            "--final-url", str(target.url), "--dataset", "sales", "--table", purchases.name,
            "--mapping", '{"amount":"amount","currency":"currency"}', "--backfill"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["backfilled"] == 1
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["delivered"] == 0
    assert _rows(target, purchases) == [(-4, "RUB")]
