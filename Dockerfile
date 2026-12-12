# Образ DQ-Controller: REST API (uvicorn) по умолчанию; тот же образ
# используется CronJob'ом качественных ворот (см. deploy/k8s/dq-gate-cronjob.yaml).
#
# Сборка:  docker build -t dq-controller:0.1.0 .
# Запуск:  docker run -p 8000:8000 dq-controller:0.1.0
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

WORKDIR /app

ENV UV_PROJECT_ENVIRONMENT=/opt/dq-venv \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/dq-venv/bin:$PATH

RUN pip install --no-cache-dir uv==0.13.14 \
    && groupadd --system --gid 10001 dq \
    && useradd --system --uid 10001 --gid dq --no-create-home dq \
    && install -d -o dq -g dq /app/logs

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --extra api --extra pg --extra batch

COPY dq_controller ./dq_controller
RUN uv sync --locked --no-editable --extra api --extra pg --extra batch

COPY rules ./rules
COPY config.yaml ./config.yaml
COPY docker/batch-smoke ./docker/batch-smoke

ENV DQ_DB_URL=sqlite:////tmp/dq_metadata.db \
    DQ_RULES=/app/rules/examples/basic.yaml

USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "dq_controller.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
