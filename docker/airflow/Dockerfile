# Airflow-оркестратор конвейера DQ-Controller.
#
# dq-controller ставится в ОТДЕЛЬНЫЙ venv (/opt/dq-venv): Airflow требует
# SQLAlchemy < 2.0, dq-controller — >= 2.0; в одном окружении они
# несовместимы. Задачи DAG вызывают /opt/dq-venv/bin/python.
#
# Сборка (из корня репозитория):
#   docker build -f docker/airflow/Dockerfile -t dq-airflow:0.1.0 .
FROM apache/airflow:2.10.4-python3.12

USER root
RUN mkdir -p /opt/dq-venv /opt/dq-src && chown -R airflow: /opt/dq-venv /opt/dq-src
USER airflow

COPY --chown=airflow:root pyproject.toml /opt/dq-src/pyproject.toml
COPY --chown=airflow:root dq_controller /opt/dq-src/dq_controller
COPY --chown=airflow:root rules /opt/dq-src/rules

RUN python -m venv /opt/dq-venv \
    && /opt/dq-venv/bin/pip install --no-cache-dir "/opt/dq-src[pg,clickhouse]"
