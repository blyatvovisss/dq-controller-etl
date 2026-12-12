"""Пакетный ETL: ClickHouse -> Parquet -> DQ-Controller -> PostgreSQL."""
from __future__ import annotations

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

PY = "/opt/dq-venv/bin/python"
STEPS = "/opt/dq-pipeline"
RUN_ENV = {"DQ_BATCH_ID": "airflow-{{ dag_run.id }}"}

with DAG(
    dag_id="dq_pipeline",
    description="ClickHouse -> DQ-Controller -> PostgreSQL",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["dq-controller"],
) as dag:
    seed_source = BashOperator(
        task_id="seed_source",
        bash_command=f"{PY} {STEPS}/seed_source.py",
    )
    extract = BashOperator(
        task_id="extract",
        bash_command=f"{PY} {STEPS}/extract.py",
        env=RUN_ENV,
        append_env=True,
    )
    validate_and_load = BashOperator(
        task_id="validate_and_load",
        bash_command=(
            'set -e; export DQ_TARGET_URL="$DQ_META_URL"; '
            'profile=(); if [ -n "${DQ_PROFILE:-}" ]; then profile=(--profile "$DQ_PROFILE"); fi; '
            f'{PY} -m dq_controller.cli batch '
            '--data "$DQ_STAGING/$DQ_BATCH_ID.parquet" '
            '--rules /opt/dq-src/rules/examples/basic.yaml '
            '--min-validity 0.95 --policy quarantine '
            '--name transactions_airflow --batch-id "$DQ_BATCH_ID" "${profile[@]}"'
        ),
        env=RUN_ENV,
        append_env=True,
        doc_md="В одной транзакции сохраняет чистые записи, карантин и отчёт.",
    )

    seed_source >> extract >> validate_and_load
