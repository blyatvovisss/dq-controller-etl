"""CLI commands for the transactional ETL runners."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ..ingestion.connectors import read_any
from .pipeline import QualityPipeline, QualityPolicy
from .profile import build_profile
from .sql import SQLLanding


def _profile(args: argparse.Namespace) -> int:
    reference = read_any(args.reference).records
    build_profile(reference, args.output, args.features, args.quantile)
    print(f"[profile] сохранён: {args.output}")
    return 0


def _target(args: argparse.Namespace) -> str:
    url = args.target_url or os.environ.get("DQ_TARGET_URL")
    if not url:
        raise ValueError("укажите --target-url или DQ_TARGET_URL")
    return url


def _pipeline(args: argparse.Namespace) -> QualityPipeline:
    return QualityPipeline.from_files(args.rules, QualityPolicy(args.policy, args.min_validity),
                                      args.profile)


def _print_report(report: dict) -> None:
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)


def _batch(args: argparse.Namespace) -> int:
    pipeline = _pipeline(args)
    sink = SQLLanding(_target(args))
    try:
        if args.chunk_size is None:
            report = sink.process(read_any(args.data, args.name), args.batch_id, pipeline)
        else:
            from .chunks import file_chunks, load_chunks
            report = load_chunks(sink, file_chunks(args.data, args.chunk_size),
                                 args.name or Path(args.data).stem, args.batch_id, pipeline)
            if "issues" in report:
                raise ValueError("пустая выгрузка")
        _print_report({"batch_id": args.batch_id, **report})
        return 0 if report["accepted"] else 1
    finally:
        sink.close()


def _batch_sources(args: argparse.Namespace) -> int:
    try:
        from .source_batch import run_sources
    except ModuleNotFoundError as exc:
        if exc.name != "pydantic":
            raise
        raise ValueError("для batch-sources установите пакет с дополнением [batch]") from exc
    report, exit_code = run_sources(Path(args.config), args.batch_id)
    _print_report(report)
    return exit_code


def _kafka(args: argparse.Namespace) -> int:
    from kafka import KafkaConsumer

    from .kafka import KafkaETL

    pipeline = _pipeline(args)
    url = _target(args)
    drift_window = args.drift_window
    if drift_window is None:
        drift_window = 1000 if pipeline.profile else 0
    if drift_window < 0 or (drift_window and pipeline.profile is None):
        raise ValueError("--drift-window требует профиль и неотрицательный размер")
    if args.max_records <= 0 or args.poll_timeout_ms <= 0:
        raise ValueError("размер и время ожидания микропакета должны быть положительными")
    sink = SQLLanding(url)
    try:
        consumer = KafkaConsumer(
            args.topic, bootstrap_servers=args.bootstrap_servers,
            group_id=args.group_id, enable_auto_commit=False,
            auto_offset_reset=args.offset_reset,
        )
        try:
            runner = KafkaETL(sink, pipeline, args.name or args.topic,
                             args.source_id, drift_window)
            while True:
                for report in runner.process_poll(consumer, timeout_ms=args.poll_timeout_ms,
                                                  max_records=args.max_records):
                    _print_report(report)
                if args.once:
                    return 0
        except KeyboardInterrupt:
            return 0
        finally:
            consumer.close(autocommit=False)
    finally:
        sink.close()


def _deliver_releases(args: argparse.Namespace) -> int:
    from sqlalchemy import create_engine, inspect
    from sqlalchemy.exc import SQLAlchemyError

    from .delivery import ReleaseDelivery, enqueue_from_reviews, ensure_outbox
    from .review import reviews

    landing = args.landing_url or os.environ.get("DQ_TARGET_URL")
    downstream = args.final_url or os.environ.get("DQ_FINAL_URL")
    dataset = args.dataset or os.environ.get("DQ_RELEASE_DATASET")
    table = args.table or os.environ.get("DQ_FINAL_TABLE")
    raw_mapping = args.mapping or os.environ.get("DQ_FINAL_MAPPING")
    schema = args.schema or os.environ.get("DQ_FINAL_SCHEMA")
    if not all((landing, downstream, dataset, table, raw_mapping)):
        raise ValueError("укажите БД ETL и назначения, набор данных, таблицу и соответствие столбцов")
    mapping = json.loads(raw_mapping)
    if not isinstance(mapping, dict) or not mapping or any(
            not key or not isinstance(value, str) or not value for key, value in mapping.items()):
        raise ValueError("mapping должен быть JSON-объектом вида {целевой_столбец: поле_записи}")

    if not 1 <= args.max_batches <= 100:
        raise ValueError("max-batches должен быть от 1 до 100")
    source = create_engine(landing, hide_parameters=True, pool_pre_ping=True)
    target = create_engine(downstream, hide_parameters=True, pool_pre_ping=True)
    try:
        try:
            delivery = ReleaseDelivery(source, target, table, mapping, schema=schema)
            backfilled = 0
            if args.backfill:
                with source.begin() as conn:
                    if conn.dialect.name == "sqlite":
                        conn.exec_driver_sql("BEGIN IMMEDIATE")
                    ensure_outbox(conn)
                    if inspect(conn).has_table(reviews.name):
                        backfilled = enqueue_from_reviews(conn, reviews, dataset=dataset)
            delivered = retry = 0
            for _ in range(args.max_batches):
                result = delivery.run(dataset, limit=args.limit)
                delivered += result.delivered
                retry += result.retry
                if result.delivered + result.retry < args.limit:
                    break
        except SQLAlchemyError as exc:
            raise ValueError(f"не удалось выполнить доставку ({type(exc).__name__})") from exc
        _print_report({"dataset": dataset, "backfilled": backfilled,
                       "delivered": delivered, "retry": retry})
        return 1 if retry else 0
    finally:
        source.dispose()
        target.dispose()


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rules", required=True, help="YAML-файл правил")
    parser.add_argument("--profile", help="доверенный эталонный профиль")
    parser.add_argument("--name", help="имя набора данных")
    parser.add_argument("--target-url", help="URL PostgreSQL/SQLite (или DQ_TARGET_URL)")
    parser.add_argument("--policy", choices=("strict", "quarantine", "observe"),
                        default="quarantine")
    parser.add_argument("--min-validity", type=float, default=0.95)


def _retry_alerts(args):
    from ..alerts import AlertManager
    from ..storage.store import MetadataStore
    url = os.environ.get("DQ_DB_URL")
    webhook = os.environ.get("DQ_ALERT_WEBHOOK")
    if not url or not webhook:
        raise ValueError("задайте DQ_DB_URL и DQ_ALERT_WEBHOOK")
    store = MetadataStore(url)
    try:
        count = AlertManager(store, webhook).retry_pending()
        pending = len(store.pending_alerts())
        _print_report({"delivered": count, "pending": pending})
        return int(pending > 0)
    finally:
        store.engine.dispose()


def register_commands(sub) -> None:
    sub.add_parser("retry-alerts", help="повторить доставку уведомлений").set_defaults(fn=_retry_alerts)
    profile = sub.add_parser("build-profile", help="собрать эталонный профиль")
    profile.add_argument("--reference", required=True, help="эталонный CSV/Parquet")
    profile.add_argument("--output", required=True, help="выходной ZIP-профиль")
    profile.add_argument("--features", nargs="+", help="признаки для Isolation Forest")
    profile.add_argument("--quantile", type=float, default=0.99)
    profile.set_defaults(fn=_profile)

    batch = sub.add_parser("batch", help="проверить файл и загрузить его в SQL")
    _common(batch)
    batch.add_argument("--data", required=True, help="входной CSV/Parquet")
    batch.add_argument("--batch-id", required=True, help="стабильный идентификатор партии")
    batch.add_argument("--chunk-size", type=int, help="число строк в части файла")
    batch.set_defaults(fn=_batch)

    sources = sub.add_parser("batch-sources", help="проверить источники из YAML и загрузить в SQL")
    sources.add_argument("--config", required=True, help="YAML-конфиг источников")
    sources.add_argument("--batch-id", required=True, help="стабильный идентификатор выгрузки")
    sources.set_defaults(fn=_batch_sources)

    kafka = sub.add_parser("kafka", help="читать Kafka и загружать микропакеты в SQL")
    _common(kafka)
    kafka.add_argument("--topic", required=True)
    kafka.add_argument("--bootstrap-servers", required=True)
    kafka.add_argument("--group-id", required=True)
    kafka.add_argument("--source-id", required=True, help="постоянное имя кластера/потока")
    kafka.add_argument("--max-records", type=int, default=500)
    kafka.add_argument("--poll-timeout-ms", type=int, default=1000)
    kafka.add_argument("--offset-reset", choices=("earliest", "latest"), default="earliest")
    kafka.add_argument("--drift-window", type=int, help="окно дрейфа на партицию (0 отключает)")
    kafka.add_argument("--once", action="store_true", help="обработать один poll и завершиться")
    kafka.set_defaults(fn=_kafka)

    delivery = sub.add_parser("deliver-releases", help="доставить записи, одобренные после карантина")
    delivery.add_argument("--landing-url", help="БД ETL (или DQ_TARGET_URL)")
    delivery.add_argument("--final-url", help="целевая БД (или DQ_FINAL_URL)")
    delivery.add_argument("--dataset", help="набор данных (или DQ_RELEASE_DATASET)")
    delivery.add_argument("--table", help="целевая таблица (или DQ_FINAL_TABLE)")
    delivery.add_argument("--schema", help="схема назначения (или DQ_FINAL_SCHEMA)")
    delivery.add_argument("--mapping", help="JSON: целевой столбец -> поле записи (или DQ_FINAL_MAPPING)")
    delivery.add_argument("--limit", type=int, default=200)
    delivery.add_argument("--max-batches", type=int, default=1, help="число порций за один запуск")
    delivery.add_argument("--backfill", action="store_true", help="поставить в очередь прежние решения")
    delivery.set_defaults(fn=_deliver_releases)
