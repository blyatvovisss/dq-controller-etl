"""Regression cases for the ETL entry points and transaction boundaries."""
from __future__ import annotations

from collections import namedtuple
import json

import pandas as pd
import pytest
from sqlalchemy import event, select

from dq_controller.cli import main
from dq_controller.engine import Dataset
from dq_controller.etl.kafka import KafkaETL
from dq_controller.etl.pipeline import QualityPipeline, QualityPolicy
from dq_controller.etl.sql import SQLLanding, batches, clean, events, quarantine, windows


@pytest.fixture
def rules(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("""rules:
  - {id: required, predicate: null_check, column: amount}
  - {id: range, predicate: range, column: amount, params: {min: 0}}
""", encoding="utf-8")
    return path


@pytest.fixture
def landing(tmp_path):
    sink = SQLLanding(f"sqlite:///{tmp_path / 'target.db'}")
    try:
        yield sink
    finally:
        sink.close()


def rows(landing, table):
    with landing.engine.connect() as conn:
        return conn.execute(select(table)).mappings().all()


def test_batch_cli_routes_and_replays(rules, landing, tmp_path, capsys):
    data = tmp_path / "data.csv"
    pd.DataFrame({"amount": [1, -3, 5]}).to_csv(data, index=False)
    args = ["batch", "--data", str(data), "--rules", str(rules), "--name", "sales",
            "--batch-id", "source/01", "--min-validity", "0.5",
            "--target-url", str(landing.engine.url)]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["clean"], report["quarantine"], report["replayed"]) == (2, 1, False)
    assert report["quarantine_by_rule"] == {"range": 1}
    assert rows(landing, quarantine)[0]["reasons"][0]["rule"] == "range"
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["replayed"]
    assert len(rows(landing, clean)) == 2
    assert len(rows(landing, batches)) == 1

    data.write_text("amount\n9\n", encoding="utf-8")
    assert main(args) == 2
    assert len(rows(landing, clean)) == 2


@pytest.mark.parametrize("mode,accepted,count", [("strict", False, 0), ("observe", True, 2)])
def test_policy_is_shared_for_sql_routing(rules, landing, mode, accepted, count):
    pipe = QualityPipeline.from_files(rules, QualityPolicy(mode, 0.75))
    report = landing.process(Dataset(pd.DataFrame({"amount": [1, -1]}, index=[3, 3])),
                             "batch", pipe)
    assert report["accepted"] is accepted
    assert report["clean"] == count
    routed = rows(landing, clean if accepted else quarantine)
    assert routed[1]["reasons"][0]["rule"] == "range"


def test_failed_write_rolls_back_receipts_and_rows(rules, landing):
    pipe = QualityPipeline.from_files(rules, QualityPolicy("quarantine", 0.5))
    dataset = Dataset(pd.DataFrame({"amount": [2, -1]}))

    def fail(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("INSERT INTO dq_etl_quarantine"):
            raise RuntimeError("sink unavailable")

    event.listen(landing.engine, "before_cursor_execute", fail)
    with pytest.raises(RuntimeError, match="sink unavailable"):
        landing.process(dataset, "poll", pipe, event_keys=["0", "1"])
    event.remove(landing.engine, "before_cursor_execute", fail)
    for table in (batches, events, clean, quarantine):
        assert rows(landing, table) == []
    assert landing.process(dataset, "poll", pipe, event_keys=["0", "1"])["clean"] == 1


def test_profile_uses_same_saved_model_in_gate_and_etl(rules, landing, tmp_path):
    reference = tmp_path / "reference.csv"
    profile = tmp_path / "profile.zip"
    current = tmp_path / "current.csv"
    pd.DataFrame({"amount": range(40)}).to_csv(reference, index=False)
    pd.DataFrame({"amount": range(1000, 1040)}).to_csv(current, index=False)
    assert main(["build-profile", "--reference", str(reference), "--output",
                 str(profile), "--features", "amount"]) == 0
    args = ["--data", str(current), "--rules", str(rules), "--profile", str(profile)]
    assert main(["gate", *args, "--policy", "observe"]) == 0
    pipe = QualityPipeline.from_files(rules, QualityPolicy("observe"), profile)
    data = Dataset(pd.read_csv(current))
    first = pipe.evaluate(data)
    other = QualityPipeline.from_files(rules, QualityPolicy("observe"), profile).evaluate(data)
    assert first.result.metrics.drift["amount"]["drifted"] == 1
    assert first.result.failed_mask.equals(other.result.failed_mask)
    report = landing.process(data, "profiled", pipe)
    assert report["profile_version"] == pipe.profile.version
    assert report["metrics"]["drift"]["amount"]["drifted"] == 1.0


Partition = namedtuple("Partition", "topic partition")
Message = namedtuple("Message", "offset value")


class Consumer:
    def __init__(self, offsets, *, fail_commit=False):
        self.offsets = offsets
        self.fail_commit = fail_commit
        self.commits = []

    def poll(self, **kwargs):
        return {Partition("transactions", 0): [
            Message(i, b'{"amount": 10}' if i != 3 else b'{invalid') for i in self.offsets
        ]}

    def commit(self, offsets):
        if self.fail_commit:
            raise RuntimeError("broker unavailable")
        self.commits.append(offsets)


def test_kafka_replay_rechunking_and_poison_record(rules, landing):
    pytest.importorskip("kafka")
    pipe = QualityPipeline.from_files(rules, QualityPolicy("observe"))
    runner = KafkaETL(landing, pipe, "sales", "test-broker")

    failed_ack = Consumer([0, 1], fail_commit=True)
    with pytest.raises(RuntimeError, match="broker unavailable"):
        runner.process_poll(failed_ack, timeout_ms=100, max_records=4)
    assert len(rows(landing, clean)) == 2

    consumer = Consumer([0, 1, 2, 3])
    report, = runner.process_poll(consumer, timeout_ms=100, max_records=4)
    assert (report["duplicates"], report["clean"], report["quarantine"]) == (2, 1, 1)
    assert next(iter(consumer.commits[0].values())).offset == 4
    invalid, = rows(landing, quarantine)
    assert invalid["reasons"][0]["rule"] == "etl.invalid_json"
    assert invalid["payload"]["raw_base64"]
    assert len(rows(landing, events)) == 4


def test_kafka_drift_window_survives_restart(rules, landing, tmp_path):
    pytest.importorskip("kafka")
    from dq_controller.etl.profile import build_profile

    path = tmp_path / "reference.zip"
    build_profile(pd.DataFrame({"amount": [1] * 30}), path)
    pipe = QualityPipeline.from_files(rules, QualityPolicy("observe"), path)
    first = KafkaETL(landing, pipe, "sales", "test-broker", drift_window=20)
    first_report, = first.process_poll(Consumer(range(4, 14)), timeout_ms=100, max_records=20)
    assert first_report["drift_windows"] == []
    second = KafkaETL(landing, pipe, "sales", "test-broker", drift_window=20)
    second_report, = second.process_poll(Consumer(range(10, 25)), timeout_ms=100, max_records=20)
    assert second_report["duplicates"] == 4
    assert second_report["drift_windows"][0]["records"] == 20
    assert second_report["drift_windows"][0]["drifted"] == ["amount"]
    assert len(rows(landing, windows)[0]["pending"]) == 1


def test_concurrent_batch_retry_writes_once(rules, landing):
    from concurrent.futures import ThreadPoolExecutor

    pipe = QualityPipeline.from_files(rules, QualityPolicy("quarantine", 0.5))
    dataset = Dataset(pd.DataFrame({"amount": [1, -1]}), name="same")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(landing.process, dataset, "batch", pipe) for _ in range(2)]
        reports = [f.result(timeout=10) for f in futures]
    assert sorted(report["replayed"] for report in reports) == [False, True]
    assert len(rows(landing, clean)) == len(rows(landing, quarantine)) == 1


def test_live_postgres_and_kafka(rules):
    import os
    from time import monotonic
    from uuid import uuid4

    url = os.environ.get("DQ_TEST_POSTGRES_URL")
    broker = os.environ.get("DQ_TEST_KAFKA")
    if not url or not broker:
        pytest.skip("нужны PostgreSQL и Kafka для интеграционного сценария")
    from kafka import KafkaConsumer, KafkaProducer, TopicPartition
    from kafka.admin import KafkaAdminClient, NewTopic

    topic = f"dq-integration-{uuid4().hex}"
    admin = KafkaAdminClient(bootstrap_servers=broker)
    try:
        admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)])
    finally:
        admin.close()
    producer = KafkaProducer(bootstrap_servers=broker)
    try:
        for payload in (b'{"amount": 1}', b'{"amount": -1}', b'{invalid'):
            producer.send(topic, value=payload, partition=0).get(timeout=15)
    finally:
        producer.close()

    pipe = QualityPipeline.from_files(rules, QualityPolicy("quarantine", 0.0))
    sink = SQLLanding(url)
    consumer = KafkaConsumer(
        topic, bootstrap_servers=broker, group_id=topic,
        enable_auto_commit=False, auto_offset_reset="earliest",
    )
    try:
        runner = KafkaETL(sink, pipe, topic, "integration")
        committed = 0
        deadline = monotonic() + 30
        while committed < 3 and monotonic() < deadline:
            reports = runner.process_poll(consumer, timeout_ms=1000, max_records=3)
            if reports:
                committed = consumer.committed(TopicPartition(topic, 0))
        assert committed == 3
        with sink.engine.connect() as conn:
            assert len(conn.execute(select(clean).where(clean.c.dataset == topic)).all()) == 1
            bad = conn.execute(select(quarantine).where(quarantine.c.dataset == topic))
            assert {row.reasons[0]["rule"] for row in bad} == {"range", "etl.invalid_json"}
        from dq_controller.etl.review import QuarantineReview, ReviewFilter

        review = QuarantineReview(sink.engine)
        # Reuse the Kafka receipt batch without assuming poll boundaries.
        with sink.engine.connect() as conn:
            keys = conn.execute(select(quarantine.c.batch_id)
                                .where(quarantine.c.dataset == topic)).scalars().all()
        batch_id = next(key for key in keys
                        if review.page(topic, key, ReviewFilter(rule="range"))[0])
        review.decide(topic, batch_id, ReviewFilter(rule="range"), "released",
                      expected=1, reviewer="integration", justification="QA")
        assert review.counts(topic, batch_id) == {"released": 1}
        with sink.engine.connect() as conn:
            assert len(conn.execute(select(clean).where(clean.c.dataset == topic)).all()) == 2
        from sqlalchemy import Column, Integer, MetaData, Table
        from dq_controller.etl.delivery import ReleaseDelivery

        destination = Table("result_" + uuid4().hex, MetaData(),
                            Column("amount", Integer, nullable=False))
        destination.create(sink.engine)
        try:
            delivery = ReleaseDelivery(sink.engine, sink.engine, destination.name,
                                       {"amount": "amount"})
            assert delivery.run(topic).delivered == 1
            assert delivery.run(topic).delivered == 0
            with sink.engine.connect() as conn:
                assert conn.execute(select(destination.c.amount)).scalars().all() == [-1]
        finally:
            destination.drop(sink.engine)
    finally:
        consumer.close(autocommit=False)
        sink.close()
