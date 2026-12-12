"""Measure Kafka publication to PostgreSQL commit with the production ETL runner."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter_ns, sleep
from uuid import uuid4

from kafka import KafkaConsumer, KafkaProducer, TopicPartition
from kafka.admin import KafkaAdminClient, NewTopic
import numpy as np
import pandas as pd
from sqlalchemy import select

from dq_controller.etl.kafka import KafkaETL
from dq_controller.etl.pipeline import QualityPipeline, QualityPolicy
from dq_controller.etl.sql import SQLLanding, clean, quarantine


PICKUP = "tpep_pickup_datetime"
DROPOFF = "tpep_dropoff_datetime"
DISTANCE = "trip_distance"
COLUMNS = [PICKUP, DROPOFF, DISTANCE]
RULES = [
    {"id": "required", "predicate": "null_check", "params": {"columns": COLUMNS}},
    {"id": "distance_nonnegative", "predicate": "range", "column": DISTANCE,
     "params": {"min": 0}},
    {"id": "duration_nonnegative", "predicate": "range", "column": "duration_seconds",
     "params": {"min": 0}},
]
POLL_LIMIT = 500
POLL_TIMEOUT_MS = 1000
LINGER_MS = 5


def build_payloads(path: Path, warmup: int, n: int) -> tuple[list[bytes], set[int]]:
    frame = pd.read_parquet(path, columns=COLUMNS).dropna(subset=COLUMNS)
    frame = frame.loc[(frame[DISTANCE] >= 0) & (frame[DROPOFF] >= frame[PICKUP])]
    frame = frame.sample(n=warmup + n, random_state=42)
    payloads, defects = [], set()
    for event_id, (pickup, dropoff, distance) in enumerate(frame.itertuples(index=False, name=None)):
        record = {
            "bench_id": event_id, PICKUP: pickup.isoformat(), DROPOFF: dropoff.isoformat(),
            DISTANCE: float(distance), "duration_seconds": (dropoff - pickup).total_seconds(),
        }
        relative_id = event_id - warmup
        if relative_id >= 0 and relative_id % 200 in (0, 100):
            if relative_id % 200 == 0:
                record[DISTANCE] = -1
            else:
                record[PICKUP] = None
            defects.add(event_id)
        payloads.append(json.dumps(record, separators=(",", ":"), allow_nan=False).encode())
    return payloads, defects


class TimedLanding(SQLLanding):
    def __init__(self, url: str, total: int):
        super().__init__(url)
        self.committed_ns = np.zeros(total, dtype=np.int64)

    def process(self, dataset, batch_id, pipeline, **kwargs):
        result = super().process(dataset, batch_id, pipeline, **kwargs)
        # The context manager in SQLLanding has returned after PostgreSQL COMMIT.
        finished_ns = perf_counter_ns()
        event_ids = [record["bench_id"] for record in kwargs["raw_records"]]
        self.committed_ns[event_ids] = finished_ns
        return result


def consume(sink, pipeline, bootstrap, topic, warmup, total, warmed, stop):
    runner = KafkaETL(sink, pipeline, topic, "bench")
    reports = []
    processed = 0
    partition = TopicPartition(topic, 0)
    with KafkaConsumer(bootstrap_servers=bootstrap, group_id=topic,
                       auto_offset_reset="earliest", enable_auto_commit=False) as consumer:
        # A fresh topic has one partition. Exclude group rebalances from the benchmark.
        consumer.assign([partition])
        consumer.seek(partition, 0)
        while processed < total and not stop.is_set():
            batch = runner.process_poll(consumer, timeout_ms=POLL_TIMEOUT_MS,
                                        max_records=POLL_LIMIT)
            reports.extend(batch)
            processed += sum(r["clean"] + r["quarantine"] for r in batch)
            if processed >= warmup and not warmed.is_set():
                warmed.set()
        return reports, consumer.committed(partition)


def publish(producer, topic, payloads, sent_ns, first, last, rate):
    started = perf_counter_ns()
    pending = []
    for event_id in range(first, last):
        if rate:
            due = started + (event_id - first) * 1_000_000_000 // rate
            remaining = due - perf_counter_ns()
            if remaining > 0:
                sleep(remaining / 1_000_000_000)
        sent_ns[event_id] = perf_counter_ns()
        pending.append(producer.send(topic, value=payloads[event_id], partition=0))
    producer.flush(timeout=45)
    for event_id, future in enumerate(pending, first):
        if future.get(timeout=5).offset != event_id:
            raise RuntimeError(f"Kafka offset mismatch for event {event_id}")


def verify(sink, topic, total, defects, final_offset, reports):
    with sink.engine.connect() as conn:
        for table, expected in ((clean, set(range(total)) - defects), (quarantine, defects)):
            payloads = conn.scalars(select(table.c.payload).where(table.c.dataset == topic)).all()
            if len(payloads) != len(expected) or {r["bench_id"] for r in payloads} != expected:
                raise RuntimeError(f"PostgreSQL routing mismatch in {table.name}")
    if final_offset != total or any(r["duplicates"] or not r["accepted"] for r in reports):
        raise RuntimeError("Unexpected offset, duplicate or rejected micro-batch")


def benchmark(bootstrap, url, admin, pipeline, payloads, defects, warmup, n, rate):
    total = warmup + n
    topic = f"dq-benchmark-{uuid4().hex}"
    admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)])
    sent = np.zeros(total, dtype=np.int64)
    sink = TimedLanding(url, total)
    warmed = Event()
    stop = Event()
    try:
        with KafkaProducer(bootstrap_servers=bootstrap, linger_ms=LINGER_MS, acks="all") as producer:
            with ThreadPoolExecutor(max_workers=1) as executor:
                worker = executor.submit(consume, sink, pipeline, bootstrap, topic, warmup,
                                         total, warmed, stop)
                try:
                    publish(producer, topic, payloads, sent, 0, warmup, 0)
                    if not warmed.wait(timeout=45):
                        if worker.done():
                            worker.result()
                        raise TimeoutError("Warm-up was not committed to PostgreSQL")
                    publish(producer, topic, payloads, sent, warmup, total, rate)
                    reports, offset = worker.result(timeout=90)
                finally:
                    stop.set()
        actual_defects = {i for i in defects if i < total}
        verify(sink, topic, total, actual_defects, offset, reports)
        measured_sent = sent[warmup:]
        measured_commit = sink.committed_ns[warmup:]
        latency_ms = (measured_commit - measured_sent) / 1_000_000
        if (latency_ms <= 0).any():
            raise RuntimeError("PostgreSQL commit timestamps are missing or out of order")
        observed_duration = (measured_commit.max() - measured_sent[0]) / 1e9
        in_flight = np.arange(1, n + 1) - np.searchsorted(
            np.sort(measured_commit), measured_sent, side="right")
        return {
            "offered_rps": rate or None, "records": n, "clean": n - len(actual_defects),
            "quarantine": len(actual_defects), "duplicates": 0, "final_offset_with_warmup": offset,
            "publication_rps": round((n - 1) * 1e9 / (measured_sent[-1] - measured_sent[0]), 2),
            "effective_rps": round(n / observed_duration, 2),
            "duration_s": round(observed_duration, 4),
            "drain_after_last_send_ms": round((measured_commit.max() - measured_sent[-1]) / 1e6, 3),
            "peak_submitted_uncommitted": int(in_flight.max()),
            "commit_latency_ms": {
                f"p{q}": round(float(np.percentile(latency_ms, q)), 3) for q in (50, 95, 99, 100)
            },
        }
    finally:
        sink.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--bootstrap", default="127.0.0.1:19092")
    parser.add_argument("--kafka-version", help="Broker version for the experiment record")
    parser.add_argument("--seconds", type=int, default=8)
    parser.add_argument("--rates", type=int, nargs="+", default=[250, 750, 2000])
    parser.add_argument("--burst-records", type=int, default=20000)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    url = os.environ.get("DQ_TEST_POSTGRES_URL", "")
    if not url.startswith("postgresql+psycopg://"):
        parser.error("Set DQ_TEST_POSTGRES_URL to a dedicated PostgreSQL database")
    if min(args.seconds, *args.rates, args.warmup, args.repeats) < 1 or args.burst_records < 0:
        parser.error("Provide positive rates, seconds, warmup and repeats, and a nonnegative burst size")
    scenarios = [(rate, rate * args.seconds) for rate in args.rates]
    if args.burst_records:
        scenarios.append((0, args.burst_records))
    if min(n for _, n in scenarios) < 2:
        parser.error("Each scenario needs at least two measured events")

    payloads, defects = build_payloads(args.parquet, args.warmup, max(n for _, n in scenarios))
    with TemporaryDirectory(prefix="dq-kafka-rules-") as temp, KafkaAdminClient(
        bootstrap_servers=args.bootstrap
    ) as admin:
        rules = Path(temp) / "rules.json"
        rules.write_text(json.dumps({"rules": RULES}), encoding="utf-8")
        pipeline = QualityPipeline.from_files(rules, QualityPolicy("quarantine", 0.0))
        probe = SQLLanding(url)
        try:
            with probe.engine.connect() as conn:
                pg_details = {setting: conn.exec_driver_sql(f"SHOW {setting}").scalar_one()
                              for setting in ("server_version", "synchronous_commit", "fsync")}
        finally:
            probe.close()
        outcome = {
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "dependencies": {key: version(key) for key in (
                "kafka-python", "psycopg", "sqlalchemy", "pandas", "pyarrow", "numpy")},
            "postgresql": pg_details, "kafka_broker_version": args.kafka_version,
            "parquet": args.parquet.name, "parquet_sha256": sha256(args.parquet.read_bytes()).hexdigest(),
            "sample_seed": 42, "partitions": 1, "replication_factor": 1,
            "partition_assignment": "manual, offset zero in each new topic",
            "measurement": "Immediately before producer.send to return of SQLLanding.process after COMMIT",
            "producer_acks": "all", "producer_linger_ms": LINGER_MS,
            "poll_timeout_ms": POLL_TIMEOUT_MS, "max_records_per_poll": POLL_LIMIT,
            "warmup_records_per_run": args.warmup, "policy": "quarantine", "min_validity": 0.0,
            "rules": RULES, "runs": [],
        }
        for repeat in range(1, args.repeats + 1):
            for rate, n in scenarios:
                result = benchmark(args.bootstrap, url, admin, pipeline, payloads, defects,
                                   args.warmup, n, rate)
                outcome["runs"].append({"repeat": repeat, **result})
                args.output.write_text(json.dumps(outcome, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
                print(json.dumps({"repeat": repeat, **result}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
