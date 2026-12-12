"""Configured batch orchestration over the existing transactional landing."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

import yaml
from pandas.errors import EmptyDataError
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints, model_validator

from ..engine.types import Dataset
from ..ingestion.connectors import SQLConnector, read_any
from .pipeline import QualityPipeline, QualityPolicy
from .sql import SQLLanding

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")]
EnvName = Annotated[str, StringConstraints(pattern=r"^[A-Z_][A-Z_0-9]*$")]


class SourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    id: Identifier
    kind: Literal["file", "sql"] = "file"
    path: Name | None = None
    query_file: Name | None = None
    url_env: EnvName | None = None
    rules: Name
    profile: Name | None = None
    policy: Literal["strict", "quarantine", "observe"] = "quarantine"
    min_validity: float = Field(default=0.95, ge=0, le=1)
    chunk_size: PositiveInt | None = None
    min_rows: PositiveInt = 1
    required_columns: list[Name] = Field(default_factory=list)
    required_text: dict[Name, PositiveInt] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_location(self) -> SourceConfig:
        if self.kind == "file":
            if not self.path or self.query_file or self.url_env:
                raise ValueError("file требует path и не принимает query_file или url_env")
        elif self.path or not self.query_file or not self.url_env:
            raise ValueError("sql требует query_file и url_env и не принимает path")
        return self

    def read(self, root: Path) -> Dataset:
        if self.kind == "file":
            return read_any(root / self.path, self.id)
        url = os.environ.get(self.url_env)
        if not url:
            raise KeyError(self.url_env)
        query = (root / self.query_file).read_text(encoding="utf-8-sig")
        return SQLConnector(url, query).read(self.id)

    def completeness(self, dataset: Dataset) -> dict:
        frame = dataset.records
        missing = sorted((set(self.required_columns) | set(self.required_text)) - set(frame.columns))
        issues = {}
        if missing:
            issues["missing_columns"] = missing
        if len(frame) < self.min_rows:
            issues["min_rows"] = self.min_rows
        short_text = {}
        for column, min_chars in self.required_text.items():
            if column not in missing:
                valid = frame[column].map(
                    lambda value: isinstance(value, str) and len(value.strip()) >= min_chars
                )
                missing_count = int((~valid).sum())
                if missing_count:
                    short_text[column] = {"rows": missing_count, "min_chars": min_chars}
        if short_text:
            issues["incomplete_text"] = short_text
        return issues


class BatchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    target_url_env: EnvName = "DQ_TARGET_URL"
    log_dir: Name = "logs"
    sources: list[SourceConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def check_unique_ids(self) -> BatchConfig:
        if len({source.id for source in self.sources}) != len(self.sources):
            raise ValueError("идентификаторы источников должны быть уникальными")
        return self


def _process(source: SourceConfig, root: Path, url: str, batch_id: str) -> dict:
    if source.chunk_size is None:
        try:
            dataset = source.read(root)
        except EmptyDataError:
            return {"status": "empty", "rows": 0}
        if not len(dataset.records):
            return {"status": "empty", "rows": 0}
        issues = source.completeness(dataset)
        if issues:
            return {"status": "partial", "rows": len(dataset.records), "issues": issues}
    pipeline = QualityPipeline.from_files(
        root / source.rules,
        QualityPolicy(source.policy, source.min_validity),
        root / source.profile if source.profile else None,
    )
    sink = SQLLanding(url)
    try:
        if source.chunk_size is not None:
            from .chunks import file_chunks, load_chunks, sql_chunks
            if source.kind == "file":
                frames = file_chunks(root / source.path, source.chunk_size)
            else:
                frames = sql_chunks(os.environ[source.url_env],
                                    (root / source.query_file).read_text(encoding="utf-8-sig"), source.chunk_size)
            try:
                report = load_chunks(sink, frames, source.id, batch_id, pipeline, contract=source)
            except EmptyDataError:
                return {"status": "empty", "rows": 0}
            finally:
                frames.close()
            if "issues" in report:
                return {"status": "empty" if report["rows"] == 0 else "partial", **report}
        else:
            report = sink.process(dataset, batch_id, pipeline)
    finally:
        sink.close()
    incomplete = not report["accepted"] or report["quarantine"] or report["metrics"]["validity"] < 1
    return {
        "status": "partial" if incomplete else "ok",
        "rows": report["metrics"]["n_records"],
        "accepted": report["accepted"],
        "clean": report["clean"],
        "quarantine": report["quarantine"],
        "validity": report["metrics"]["validity"],
        "replayed": report["replayed"],
    }


def run_sources(path: Path, batch_id: str) -> tuple[dict, int]:
    try:
        config = BatchConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8-sig")))
    except yaml.YAMLError as exc:
        raise ValueError("некорректный YAML конфига источников") from exc
    url = os.environ.get(config.target_url_env)
    if not url:
        raise ValueError(f"задайте переменную {config.target_url_env} для приёмника")
    if not batch_id.strip():
        raise ValueError("batch-id не должен быть пустым")
    root = path.resolve().parent
    log_dir = root / config.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"batch-{stamp}-{uuid4().hex}.log"
    logger = logging.Logger(__name__)
    handler = logging.FileHandler(log_path, mode="x", encoding="utf-8")
    logger.addHandler(handler)

    def log(level: int, event: str, **fields) -> None:
        logger.log(level, json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": logging.getLevelName(level),
            "event": event,
            "batch_id": batch_id,
            **fields,
        }, ensure_ascii=False))

    results = []
    try:
        log(logging.INFO, "batch_started", sources=len(config.sources))
        for source in config.sources:
            started = perf_counter()
            try:
                result = _process(source, root, url, batch_id)
            except Exception as exc:
                # The per-source boundary isolates failures and keeps SQL parameters out of logs.
                result = {"status": "failed", "error_type": type(exc).__name__}
            result = {"source_id": source.id, **result,
                      "elapsed_ms": round((perf_counter() - started) * 1000, 3)}
            level = {"ok": logging.INFO, "partial": logging.WARNING,
                     "empty": logging.WARNING, "failed": logging.ERROR}
            log(level[result["status"]], "source_finished", **result)
            results.append(result)
        statuses = {result["status"] for result in results}
        exit_code = 2 if "failed" in statuses else int(statuses != {"ok"})
        log(logging.INFO, "batch_finished", exit_code=exit_code)
    finally:
        handler.close()
    return {"batch_id": batch_id, "log": str(log_path), "sources": results}, exit_code
