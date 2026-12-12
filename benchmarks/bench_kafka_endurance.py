"""Run sustained Kafka ETL and a post-COMMIT worker crash on a test database."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep
from uuid import uuid4

from kafka import KafkaConsumer, KafkaProducer, TopicPartition
from kafka.admin import KafkaAdminClient, NewTopic
import numpy as np
from sqlalchemy import func, select

from benchmarks.bench_kafka_postgres import build_payloads, LINGER_MS, POLL_LIMIT, RULES
from dq_controller.etl.kafka import KafkaETL
from dq_controller.etl.pipeline import QualityPipeline, QualityPolicy
from dq_controller.etl.sql import SQLLanding, clean, events, quarantine


SOURCE_ID = "endurance"
CRASH_EXIT_CODE = 73
SESSION_TIMEOUT_MS = 8000
HEARTBEAT_MS = 2000
DRAIN_TIMEOUT_S = 120


class ObservedLanding(SQLLanding):
    def __init__(self, url, timestamps, duplicates, slot):
        super().__init__(url)
        self.timestamps = np.frombuffer(timestamps, dtype=np.int64)
        self.duplicates = duplicates
        self.slot = slot

    def process(self, dataset, batch_id, pipeline, **kwargs):
        report = super().process(dataset, batch_id, pipeline, **kwargs)
        finished_ns = perf_counter_ns()
        ids = np.array([record["bench_id"] for record in kwargs["raw_records"]], dtype=np.intp)
        first = ids[self.timestamps[ids] == 0]
        self.timestamps[first] = finished_ns
        self.duplicates[self.slot] += len(ids) if report["replayed"] else report["duplicates"]
        return report


def worker(config, slot, timestamps, duplicates, assignments, acknowledgements,
           stopped, fault_requested, fault_path):
    topic, bootstrap, url, rules_path = config
    pipeline = QualityPipeline.from_files(rules_path, QualityPolicy("quarantine", 0.0))
    sink = ObservedLanding(url, timestamps, duplicates, slot)
    try:
        consumer = KafkaConsumer(topic, bootstrap_servers=bootstrap, group_id=topic,
                                 enable_auto_commit=False, auto_offset_reset="earliest",
                                 session_timeout_ms=SESSION_TIMEOUT_MS,
                                 heartbeat_interval_ms=HEARTBEAT_MS)
        try:
            commit = consumer.commit

            def observed_commit(offsets):
                # KafkaETL calls this only after all SQL transactions from the poll return.
                if fault_requested is not None and fault_requested.is_set():
                    marker = {
                        "at_ns": perf_counter_ns(), "worker_pid": os.getpid(),
                        "partitions": [
                            {"partition": part.partition,
                             "last_acknowledged": int(acknowledgements[part.partition]),
                             "durable_next_offset": value.offset}
                            for part, value in offsets.items()
                        ],
                    }
                    with fault_path.open("w", encoding="utf-8") as file:
                        json.dump(marker, file)
                        file.flush()
                        os.fsync(file.fileno())
                    os._exit(CRASH_EXIT_CODE)
                commit(offsets)
                for part, value in offsets.items():
                    acknowledgements[part.partition] = value.offset

            consumer.commit = observed_commit
            runner = KafkaETL(sink, pipeline, topic, SOURCE_ID)
            while not stopped.is_set():
                runner.process_poll(consumer, timeout_ms=1000, max_records=POLL_LIMIT)
                assignments[slot] = sum(1 << part.partition for part in consumer.assignment())
        finally:
            consumer.close(autocommit=False, timeout_ms=5000)
    finally:
        sink.close()


def publish(bootstrap, topic, partitions, payloads, sent, first, last, rate, stopped):
    pending = deque()
    with KafkaProducer(bootstrap_servers=bootstrap, linger_ms=LINGER_MS, acks="all") as producer:
        epoch = perf_counter_ns()
        for event_id in range(first, last):
            if stopped.is_set():
                return
            if rate:
                remaining = epoch + (event_id - first) * 10**9 // rate - perf_counter_ns()
                if remaining > 0:
                    sleep(remaining / 10**9)
            part = event_id % partitions
            sent[event_id] = perf_counter_ns()
            pending.append((event_id, producer.send(topic, value=payloads[event_id], partition=part)))
            if len(pending) >= 2048:
                validate_ack(*pending.popleft(), partitions)
        producer.flush(timeout=45)
        while pending:
            validate_ack(*pending.popleft(), partitions)


def validate_ack(event_id, future, partitions):
    stamp = future.get(timeout=10)
    if (stamp.partition, stamp.offset) != (event_id % partitions, event_id // partitions):
        raise RuntimeError(f"Kafka acknowledgement mismatch for event {event_id}")


def workers_cover_partitions(assignments, partitions):
    covered = 0
    for mask in assignments:
        if not mask or covered & mask:
            return False
        covered |= mask
    return covered == (1 << partitions) - 1


def check_workers(processes):
    for process in processes:
        if process.exitcode is not None:
            raise RuntimeError(f"ETL worker PID {process.pid} exited with {process.exitcode}")


def wait_for(predicate, processes, timeout_s, description):
    deadline = perf_counter_ns() + timeout_s * 10**9
    while not predicate():
        check_workers(processes)
        if perf_counter_ns() > deadline:
            raise TimeoutError(description)
        sleep(0.1)


def audit_storage(url, bootstrap, topic, partitions, total, defects):
    sink = SQLLanding(url)
    seen = bytearray(total)
    counts = []
    try:
        with sink.engine.connect().execution_options(yield_per=10000) as conn:
            for table, is_bad in ((clean, False), (quarantine, True)):
                count = 0
                query = select(table.c.payload["bench_id"].as_integer(), table.c.event_key).where(
                    table.c.dataset == topic)
                for event_id, key in conn.execute(query):
                    if not isinstance(event_id, int) or not 0 <= event_id < total or seen[event_id]:
                        raise RuntimeError(f"Unexpected or duplicate event id {event_id}")
                    part, offset = event_id % partitions, event_id // partitions
                    if json.loads(key) != [SOURCE_ID, topic, part, offset] or (event_id in defects) != is_bad:
                        raise RuntimeError(f"PostgreSQL routing or receipt mismatch for event {event_id}")
                    seen[event_id] = 1
                    count += 1
                counts.append(count)
            receipts = conn.scalar(select(func.count()).select_from(events).where(events.c.dataset == topic))
    finally:
        sink.close()
    with KafkaConsumer(bootstrap_servers=bootstrap, group_id=topic,
                       enable_auto_commit=False) as consumer:
        offsets = [consumer.committed(TopicPartition(topic, p)) for p in range(partitions)]
    expected_offsets = [len(range(p, total, partitions)) for p in range(partitions)]
    if offsets != expected_offsets or sum(counts) != total or receipts != total:
        raise RuntimeError(f"Expected {total} rows and offsets {expected_offsets}, got {counts}, {offsets}")
    return {"total_with_warmup": total, "clean_with_warmup": counts[0], "quarantine": counts[1],
            "durable_receipts": receipts, "committed_offsets": offsets, "missing": 0, "duplicates": 0}


def timing(sent, committed):
    if np.any(committed <= sent) or np.any(sent == 0):
        raise RuntimeError("Invalid submission or PostgreSQL commit timestamps")
    latencies = (committed - sent) / 1e6
    duration_s = (int(committed.max()) - int(sent[0])) / 1e9
    outstanding = np.arange(1, len(sent) + 1) - np.searchsorted(np.sort(committed), sent, side="right")
    windows = []
    for idx, start in enumerate(range(int(sent[0]), int(sent[-1]) + 1, 30 * 10**9), 1):
        indices = np.searchsorted(sent, [start, start + 30 * 10**9])
        a, b = indices
        if a < b:
            windows.append({"window": idx, "events": int(b - a),
                            "p99_ms": round(float(np.percentile(latencies[a:b], 99)), 2),
                            "peak_submitted_uncommitted": int(outstanding[a:b].max())})
    return {"publication_rps": round((len(sent) - 1) * 1e9 / (sent[-1] - sent[0]), 2),
            "effective_rps": round(len(sent) / duration_s, 2), "duration_s": round(duration_s, 3),
            "drain_after_last_send_ms": round((committed.max() - sent[-1]) / 1e6, 2),
            "latency_ms": {f"p{q}": round(float(np.percentile(latencies, q)), 2)
                           for q in (50, 95, 99, 100)},
            "peak_submitted_uncommitted": int(outstanding.max()), "windows_30s": windows}


def recovery(marker, sent, committed, partitions, restarted_ns, warmup):
    crash_ns = marker["at_ns"]
    affected = {part["partition"] for part in marker["partitions"]}
    if not affected:
        raise RuntimeError("Fault did not intercept a Kafka offset commit")
    affected_ids = np.flatnonzero(np.isin(np.arange(len(sent)) % partitions, list(affected)))
    first_write = committed[affected_ids][committed[affected_ids] > crash_ns].min()
    timeline = np.unique(np.concatenate([sent[warmup:], committed[warmup:]]))
    backlog = (np.searchsorted(sent[warmup:], timeline, side="right") -
               np.searchsorted(np.sort(committed[warmup:]), timeline, side="right"))
    first_drained = timeline[(timeline >= first_write) & (backlog <= POLL_LIMIT)][0]
    ticks = np.arange(-3, min(35, int((timeline[-1] - crash_ns) / 1e9)) + 1)
    indices = np.searchsorted(timeline, crash_ns + ticks * 10**9, side="right") - 1
    trace = [{"second": int(t), "outstanding": int(backlog[i])}
             for t, i in zip(ticks, indices) if i >= 0]
    return {"backlog_samples": trace, "fault_at_s": round((crash_ns - int(sent[warmup])) / 1e9, 3),
            "worker_pid": marker["worker_pid"], "offsets_at_crash": marker["partitions"],
            "replacement_launched_after_s": round((restarted_ns - crash_ns) / 1e9, 3),
            "first_new_commit_on_affected_partitions_s": round((first_write - crash_ns) / 1e9, 3),
            "first_backlog_at_most_500_s": round((first_drained - crash_ns) / 1e9, 3),
            "peak_backlog_before_recovery": int(backlog[(timeline >= crash_ns) & (timeline <= first_drained)].max()),
            "submitted_after_crash_before_replacement": int(np.count_nonzero((sent >= crash_ns) & (sent < restarted_ns)))}


def run(args, url, payloads, defects, rules_path, scratch):
    context = mp.get_context("spawn")
    n = args.rate * args.seconds
    total = n + args.warmup
    topic = f"dq-endurance-{uuid4().hex}"
    with KafkaAdminClient(bootstrap_servers=args.bootstrap) as admin:
        admin.create_topics([NewTopic(topic, num_partitions=args.partitions, replication_factor=1)])
    sent = np.zeros(total, dtype=np.int64)
    timestamps = context.RawArray("q", total)
    committed = np.frombuffer(timestamps, dtype=np.int64)
    assignments = context.RawArray("Q", args.workers)
    acknowledgements = context.RawArray("q", [-1] * args.partitions)
    duplicates = context.RawArray("q", args.workers)
    stopped, fault_requested = context.Event(), context.Event()
    config = (topic, args.bootstrap, url, rules_path)
    fault_path = scratch / "fault.json"

    def start_worker(slot, may_crash=False):
        process = context.Process(target=worker, args=(config, slot, timestamps, duplicates,
                                  assignments, acknowledgements, stopped,
                                  fault_requested if may_crash else None, fault_path))
        process.start()
        return process

    processes = []
    marker = None
    restarted_ns = None
    try:
        for slot in range(args.workers):
            processes.append(start_worker(slot, slot == 0 and args.fault_after is not None))
        wait_for(lambda: workers_cover_partitions(assignments, args.partitions), processes, 60,
                 "Kafka consumer group did not get distinct partition assignments")
        initial_assignments = [[p for p in range(args.partitions) if mask & (1 << p)] for mask in assignments]
        publish(args.bootstrap, topic, args.partitions, payloads, sent, 0, args.warmup, 0, stopped)
        wait_for(lambda: all(acknowledgements[p] >= len(range(p, args.warmup, args.partitions))
                             for p in range(args.partitions)), processes, 60, "Warm-up was not committed")
        print(f"Warm-up complete: {initial_assignments}", flush=True)
        with ThreadPoolExecutor(max_workers=1) as executor:
            publishing = executor.submit(publish, args.bootstrap, topic, args.partitions, payloads,
                                          sent, args.warmup, total, args.rate, stopped)
            next_progress = 30
            try:
                while not publishing.done():
                    check_workers(processes[1:])
                    now = perf_counter_ns()
                    exit_code = processes[0].exitcode
                    if exit_code is not None:
                        if exit_code != CRASH_EXIT_CODE or args.fault_after is None or restarted_ns is not None:
                            raise RuntimeError(f"ETL worker PID {processes[0].pid} exited with {exit_code}")
                        if marker is None:
                            marker = json.loads(fault_path.read_text(encoding="utf-8"))
                            print(f"Worker interrupted after PostgreSQL COMMIT: {marker['partitions']}", flush=True)
                        if now - marker["at_ns"] >= args.restart_delay * 10**9:
                            restarted_ns = perf_counter_ns()
                            processes[0] = start_worker(0)
                            print("Replacement worker started while producer was active", flush=True)
                    if sent[args.warmup]:
                        elapsed = (now - sent[args.warmup]) / 1e9
                        if args.fault_after is not None and elapsed >= args.fault_after:
                            fault_requested.set()
                        if elapsed >= next_progress:
                            print(f"{args.partitions} partition(s), {next_progress}s: "
                                  f"{np.count_nonzero(committed[args.warmup:])} events committed", flush=True)
                            next_progress += 30
                    sleep(0.05)
                publishing.result()
                if args.fault_after is not None and (not marker or restarted_ns is None):
                    raise RuntimeError("Test did not interrupt and restart the worker during publication")
                wait_for(lambda: all(acknowledgements[p] == len(range(p, total, args.partitions))
                                     for p in range(args.partitions)), processes, DRAIN_TIMEOUT_S,
                         "Kafka consumer offsets did not reach the topic end")
            except BaseException:
                stopped.set()
                raise
    finally:
        stopped.set()
        for process in processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    result = {"partitions": args.partitions, "consumer_processes": args.workers,
              "initial_assignments": initial_assignments, "offered_rps": args.rate,
              "offered_duration_s": args.seconds, "records": n, "warmup": args.warmup,
              "postgresql_audit": audit_storage(url, args.bootstrap, topic, args.partitions, total, defects),
              "replayed_events": sum(duplicates), **timing(sent[args.warmup:], committed[args.warmup:])}
    if marker:
        result["recovery"] = recovery(marker, sent, committed, args.partitions, restarted_ns, args.warmup)
        unacknowledged = sum(p["durable_next_offset"] - p["last_acknowledged"]
                             for p in marker["partitions"])
        if unacknowledged <= 0 or result["replayed_events"] < unacknowledged:
            raise RuntimeError("Replay did not cover the committed but unacknowledged offsets")
    elif result["replayed_events"]:
        raise RuntimeError("Unexpected replays in a healthy consumer group")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--bootstrap", default="127.0.0.1:19092")
    parser.add_argument("--kafka-version", help="Broker version for the experiment record")
    parser.add_argument("--rate", type=int, default=2000)
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("--partitions", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--fault-after", type=int)
    parser.add_argument("--restart-delay", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    url = os.environ.get("DQ_TEST_POSTGRES_URL", "")
    if not url.startswith("postgresql+psycopg://"):
        parser.error("Set DQ_TEST_POSTGRES_URL to a dedicated test database")
    if min(args.rate, args.seconds, args.workers, args.warmup, args.restart_delay) <= 0:
        parser.error("Rates, durations, workers, warm-up and restart delay must be positive")
    if not args.workers <= args.partitions <= min(63, args.warmup) or args.seconds * args.rate < 2:
        parser.error("Use 1–63 partitions, enough warm-up events, and at least one partition per worker")
    if args.fault_after is not None and not 0 < args.fault_after < args.seconds - args.restart_delay:
        parser.error("Set the fault and replacement times within the publication interval")

    started = datetime.now().astimezone().isoformat(timespec="seconds")
    payloads, defects = build_payloads(args.parquet, args.warmup, args.rate * args.seconds)
    sink = SQLLanding(url)
    try:
        with sink.engine.connect() as conn:
            pg_settings = {setting: conn.exec_driver_sql(f"SHOW {setting}").scalar_one()
                           for setting in ("server_version", "synchronous_commit", "fsync")}
    finally:
        sink.close()
    with TemporaryDirectory(prefix="dq-endurance-") as temp:
        scratch = Path(temp)
        rules_path = scratch / "rules.json"
        rules_path.write_text(json.dumps({"rules": RULES}), encoding="utf-8")
        result = run(args, url, payloads, defects, rules_path, scratch)
    record = {"started_at": started, "platform": platform.platform(), "cpu": platform.processor(),
              "python": platform.python_version(), "dependencies": {key: version(key) for key in (
                  "kafka-python", "psycopg", "sqlalchemy", "pandas", "pyarrow", "numpy")},
              "postgresql": pg_settings, "kafka_broker_version": args.kafka_version,
              "replication_factor": 1, "session_timeout_ms": SESSION_TIMEOUT_MS,
              "heartbeat_interval_ms": HEARTBEAT_MS, "max_records_per_poll": POLL_LIMIT,
              "producer_acks": "all", "producer_linger_ms": LINGER_MS,
              "dataset_sha256": sha256(args.parquet.read_bytes()).hexdigest(), "seed": 42,
              "rules": RULES, "policy": "quarantine", "min_validity": 0.0,
              "measurement": "Producer.send to PostgreSQL COMMIT with monotonic clock across local processes",
              **result}
    args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
