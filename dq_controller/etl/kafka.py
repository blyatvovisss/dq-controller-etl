"""Kafka micro-batches with durable SQL receipts and manual acknowledgements."""
from __future__ import annotations

from base64 import b64encode
from hashlib import sha256
import json

import pandas as pd

from ..engine import Dataset
from .pipeline import QualityPipeline
from .sql import SQLLanding


def _key(*parts) -> str:
    return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))


class KafkaETL:
    def __init__(self, sink: SQLLanding, pipeline: QualityPipeline,
                 dataset: str, source_id: str, drift_window: int = 0):
        self.sink = sink
        self.pipeline = pipeline
        self.dataset = dataset
        self.source_id = source_id
        self.drift_window = drift_window

    def process_poll(self, consumer, *, timeout_ms: int, max_records: int) -> list[dict]:
        from kafka.structs import OffsetAndMetadata

        reports = []
        offsets = {}
        for partition, messages in consumer.poll(
                timeout_ms=timeout_ms, max_records=max_records).items():
            if not messages:
                continue
            messages = sorted(messages, key=lambda message: message.offset)
            stream = _key(self.source_id, partition.topic, partition.partition)
            keys = [_key(self.source_id, partition.topic, partition.partition, message.offset)
                    for message in messages]
            batch_id = "kafka:" + sha256(_key(*keys).encode()).hexdigest()
            records, raw_records = [], []
            errors = {}
            for pos, message in enumerate(messages):
                try:
                    record = json.loads(message.value, parse_constant=_reject_constant)
                    if not isinstance(record, dict):
                        raise ValueError("ожидается JSON-объект")
                except (TypeError, ValueError):
                    errors[pos] = "сообщение не является корректным JSON-объектом"
                    raw_records.append({"raw_base64": (b64encode(message.value).decode()
                                                       if message.value is not None else None)})
                    records.append({})
                else:
                    raw_records.append(record)
                    records.append(record)

            report = self.sink.process(
                Dataset(pd.DataFrame(records, index=range(len(records))), name=self.dataset),
                batch_id, self.pipeline, event_keys=keys, stream_key=stream,
                drift_window=self.drift_window, raw_records=raw_records,
                input_errors=errors)
            reports.append({"batch_id": batch_id, **report})
            offset = messages[-1].offset + 1
            if "leader_epoch" in OffsetAndMetadata._fields:
                offsets[partition] = OffsetAndMetadata(offset, "", -1)
            else:
                offsets[partition] = OffsetAndMetadata(offset, "")
        if offsets:
            consumer.commit(offsets)
        return reports


def _reject_constant(literal: str) -> None:
    raise ValueError(f"неподдерживаемая JSON-константа: {literal}")
