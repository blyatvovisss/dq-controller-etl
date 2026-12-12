"""Bound memory by one chunk. Decide once, commit the entire batch once."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter

import pandas as pd
from sqlalchemy import create_engine, select

from ..engine.types import Dataset, QualityMetrics, ViolationType
from .sql import _insert_once, _json_value, batches, clean, quarantine


def file_chunks(path, size):
    path = Path(path)
    if size < 1:
        raise ValueError("chunk-size должен быть положительным")
    if path.suffix.lower() == ".csv":
        with pd.read_csv(path, chunksize=size) as reader:
            yield from reader
    elif path.suffix.lower() in (".parquet", ".pq"):
        from pyarrow.parquet import ParquetFile
        with ParquetFile(path) as source:
            for block in source.iter_batches(batch_size=size):
                yield block.to_pandas()
    else:
        raise ValueError("нужен CSV или Parquet")


def sql_chunks(url, query, size):
    engine = create_engine(url, hide_parameters=True)
    try:
        with engine.connect().execution_options(stream_results=True) as conn:
            yield from pd.read_sql(query, conn, chunksize=size)
    finally:
        engine.dispose()


def load_chunks(sink, frames, name, batch_id, pipeline, contract=None):
    if not name or not batch_id:
        raise ValueError("нужны имя и batch_id")
    if pipeline.profile or any(r.predicate in ("unique", "sigma_rule")
                               for r in pipeline.engine.deterministic.rules):
        raise ValueError("режим частями поддерживает только построчные правила без эталона")
    started = perf_counter()
    policy = pipeline.policy
    total = bad = 0
    passed = schema_ok = True
    counts, short = Counter(), Counter()
    digest = sha256(b"chunked-v1")
    columns = None
    dataset_reasons = {}
    with TemporaryFile(mode="w+t", encoding="utf-8") as spool:
        for frame in frames:
            if frame.empty:
                continue
            if columns is None:
                columns = list(frame.columns)
                if not frame.columns.is_unique or not all(isinstance(c, str) for c in columns):
                    raise ValueError("имена полей должны быть уникальными строками")
                digest.update(json.dumps(columns).encode())
            if list(frame.columns) != columns:
                raise ValueError("изменились поля источника")
            data = Dataset(frame.reset_index(drop=True), name=name)
            if contract:
                issues = contract.completeness(data)
                if issues.get("missing_columns"):
                    return {"issues": {"missing_columns": issues["missing_columns"]}, "rows": None}
                for c, info in issues.get("incomplete_text", {}).items():
                    short[c] += info["rows"]
            result = pipeline.evaluate(data).result
            passed &= result.passed
            counts.update(frame.count().to_dict())
            reasons = defaultdict(list)
            for verdict in result.verdicts:
                reason = dict(rule=verdict.rule_id, field=verdict.column, severity=verdict.severity.name,
                              type=verdict.violation_type.value, detail=verdict.detail, score=verdict.score)
                if verdict.record_id == "__dataset__":
                    dataset_reasons[(verdict.rule_id, verdict.column)] = reason
                    if (verdict.violation_type == ViolationType.SCHEMA_VIOLATION
                            and verdict.severity >= pipeline.engine.fail_severity):
                        schema_ok = False
                else:
                    reasons[int(verdict.record_id)].append(reason)
            bad += int(result.failed_mask.sum())
            for i, values in enumerate(data.records.itertuples(index=False, name=None)):
                payload = _json_value(dict(zip(columns, values)))
                raw = json.dumps(payload, ensure_ascii=False, allow_nan=False)
                digest.update((raw + "\n").encode())
                spool.write(json.dumps([payload, reasons.get(i, []), bool(result.failed_mask.iat[i])],
                                       ensure_ascii=False, allow_nan=False) + "\n")
            total += len(frame)
        if not total:
            return {"rows": 0, "issues": {"empty": True}}
        if contract and (short or total < contract.min_rows):
            problems = {}
            if short:
                problems["incomplete_text"] = {c: {"rows": n, "min_chars": contract.required_text[c]}
                                               for c, n in short.items()}
            if total < contract.min_rows:
                problems["min_rows"] = contract.min_rows
            return {"rows": total, "issues": problems}
        validity = 1 - bad / total
        accepted = policy.mode == "observe" or (validity >= policy.min_validity and (
            passed if policy.mode == "strict" else schema_ok))
        metrics = QualityMetrics(dataset=name, n_records=total, anomaly_rate=bad / total,
                                 validity=validity, completeness={k: int(v) / total for k, v in counts.items()})
        key = dict(dataset=name, batch_id=batch_id)
        where = (batches.c.dataset == name, batches.c.batch_id == batch_id)
        with sink.engine.begin() as conn:
            insert = _insert_once(conn, batches, **key, input_hash=digest.hexdigest())
            if conn.scalar(insert.returning(batches.c.batch_id)) is None:
                row = conn.execute(select(batches).where(*where)).one()
                if row.input_hash != digest.hexdigest():
                    raise ValueError("batch_id уже использован для другой партии")
                return {**row.report, "replayed": True}
            spool.seek(0)
            buffers = {clean: [], quarantine: []}
            rejected = 0
            by_rule = Counter()
            global_reasons = list(dataset_reasons.values())
            for index, line in enumerate(spool):
                payload, why, failed = json.loads(line)
                destination = clean if accepted and (policy.mode != "quarantine" or not failed) else quarantine
                if not accepted:
                    why += global_reasons + [{"rule": "etl.batch_rejected"}]
                if destination is quarantine:
                    rejected += 1
                    by_rule.update({r["rule"] for r in why if r["rule"] != "etl.batch_rejected"})
                buf = buffers[destination]
                buf.append(dict(**key, row_number=index, payload=payload, reasons=why, event_key=None))
                if len(buf) == 1000:
                    conn.execute(destination.insert(), buf)
                    buf.clear()
            for table, buf in buffers.items():
                if buf:
                    conn.execute(table.insert(), buf)
            report = dict(accepted=accepted, mode=policy.mode, min_validity=policy.min_validity,
                          clean=total - rejected, quarantine=rejected, duplicates=0, chunked=True,
                          rules_version=pipeline.rules_version, profile_version=None, metrics=asdict(metrics),
                          dataset_verdicts=global_reasons, drift_windows=[], quarantine_by_rule=dict(by_rule),
                          elapsed_ms=round((perf_counter() - started) * 1000, 3))
            conn.execute(batches.update().where(*where).values(report=report))
            return {**report, "replayed": False}

