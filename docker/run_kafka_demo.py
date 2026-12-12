"""Прогон потокового режима через реальный брокер Apache Kafka
(KRaft-режим, из docker-compose).

    pip install kafka-python
    docker compose -f docker/docker-compose.yml up -d kafka
    python docker/run_kafka_demo.py

Скрипт: публикует 20 000 событий (эмулятор с аномалиями и дрейфом) в топик
raw-data, вычитывает их через kafka-python и прогоняет через WindowedProcessor —
тот же процессор, что в exp3, транспорт заменён с внутрипроцессной очереди
на брокер. Печатает латентности и метрики обнаружения.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dq_controller.engine import (AdaptiveLevel, Context,  # noqa: E402
                                  DeterministicLevel, Rule, Severity)
from dq_controller.streaming.emulator import (StreamEmulator,  # noqa: E402
                                              WindowedProcessor)

BOOTSTRAP = "127.0.0.1:19092"
TOPIC = "raw-data"
N_EVENTS = 20_000
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def produce() -> None:
    """Публикация событий с эталонной разметкой для оценки."""
    from kafka import KafkaProducer
    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP,
        value_serializer=lambda d: json.dumps(d).encode())
    ref = pd.read_parquet(ROOT / "data" / "creditcard.parquet")
    ref = ref[ref["Class"] == 0][FEATURES].head(30_000).reset_index(drop=True)
    emulator = StreamEmulator(ref, anomaly_rate=0.01, drift_after=12_000)
    for ev in emulator.generate(N_EVENTS):
        payload = dict(ev.payload)
        payload["__is_anomaly"] = ev.is_anomaly     # только для оценки
        producer.send(TOPIC, payload)
    producer.flush()
    print(f"опубликовано {N_EVENTS} событий в '{TOPIC}'")


def consume_and_validate() -> None:
    from dq_controller.streaming.emulator import StreamEvent
    from kafka import KafkaConsumer
    consumer = KafkaConsumer(
        TOPIC, bootstrap_servers=BOOTSTRAP, group_id="dq-demo",
        value_deserializer=lambda b: json.loads(b.decode()),
        auto_offset_reset="earliest",
        consumer_timeout_ms=10_000)

    ref = pd.read_parquet(ROOT / "data" / "creditcard.parquet")
    ref = ref[ref["Class"] == 0][FEATURES].head(30_000).reset_index(drop=True)
    ada = AdaptiveLevel(max_samples=4096).fit(ref)
    ada.threshold = float(np.quantile(
        ada.scores(ref.sample(10_000, random_state=42)), 0.995))
    baseline = {c: {"mean": float(ref[c].mean()), "std": float(ref[c].std())}
                for c in FEATURES}
    ctx = Context(reference=ref, baseline_stats=baseline)
    det = DeterministicLevel([
        Rule("K1", "range", {"min": 0, "max": 99999}, Severity.ERROR,
             column="Amount"),
        Rule("K2", "sigma_rule", {"k": 6.0, "columns": FEATURES},
             Severity.WARNING),
    ])
    proc = WindowedProcessor(det, ada, ctx, ref, micro_batch=200,
                             drift_window=2000)

    def events():
        for msg in consumer:
            d = dict(msg.value)
            is_anom = bool(d.pop("__is_anomaly", False))
            yield StreamEvent(payload=d, ts_produced=time.perf_counter(),
                              is_anomaly=is_anom)

    stats = proc.process(events())
    print("латентность p50/p99, мс:",
          stats["latency_p50_ms"], "/", stats["latency_p99_ms"])
    print("обнаружение аномалий:", proc.detection_metrics())
    print("дрейф-событий:", len(stats["drift_events"]),
          "первое:", stats["drift_events"][0] if stats["drift_events"] else None)
    print("Kafka-прогон успешен.")


if __name__ == "__main__":
    produce()
    consume_and_validate()
