"""Deliver late quarantine approvals independently of the original ETL run."""
import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="dq_quarantine_delivery",
    description="Доставка одобренных записей в конечную таблицу",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule="* * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["dq-controller"],
) as dag:
    BashOperator(
        task_id="deliver_releases",
        bash_command=(
            'if [ -z "${DQ_FINAL_URL:-}" ]; then exit 99; fi; '
            'export DQ_TARGET_URL="${DQ_TARGET_URL:-$DQ_META_URL}"; '
            'exec /opt/dq-venv/bin/python -m dq_controller.cli deliver-releases --limit 500 --max-batches 20'
        ),
        skip_on_exit_code=99,
    )
