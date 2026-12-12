"""Operational dashboard for committed batch and streaming ETL runs."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from sqlalchemy.engine import Engine
import streamlit as st

import common
import etl_reader
from views import quarantine_review

MODES = {"strict": "Строгая проверка", "quarantine": "Карантин", "observe": "Наблюдение"}


def _integer(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.2%}".replace(".", ",")


def _time(value) -> str:
    if value is None:
        return "—"
    return pd.to_datetime(value, utc=True).strftime("%d.%m.%Y %H:%M:%S UTC")


def _label(row: dict) -> str:
    kind = "Kafka" if row["batch_id"].startswith("kafka:") else "Пакет"
    code = row["batch_id"]
    short = code if len(code) < 30 else code[:27] + "…"
    return f"{_time(row['created_at'])} · {kind} · {short}"


def _status(report: dict) -> str:
    if report["metrics"] is None:
        return "Только повторы"
    if not report["accepted"]:
        return "Партия заблокирована"
    if report["quarantine"]:
        return "Загрузка с карантином"
    return "Партия загружена"


def render(engine: Engine, datasets: list[str]) -> None:
    common.page_header("Мониторинг ETL")
    left, right = st.columns([1, 2], vertical_alignment="bottom")
    dataset = left.selectbox("Набор данных", datasets, key="etl_dataset")
    runs = etl_reader.recent_runs(engine, dataset)
    if not runs:
        st.info("У выбранного набора пока нет записанных запусков.")
        return
    by_id = {row["batch_id"]: row for row in runs}
    batch_id = right.selectbox("Запуск", list(by_id),
                               format_func=lambda key: _label(by_id[key]), key="etl_run")
    run = by_id[batch_id]
    report = run["report"]
    metrics = report["metrics"] or {}
    mode = MODES.get(report.get("mode"), "—")

    summary = f"{mode} · Порог {_percent(report.get('min_validity'))}"
    if report.get("duplicates"):
        summary += f" · Повторов пропущено: {_integer(report['duplicates'])}"
    tone = "neutral" if report["metrics"] is None else (
        "fail" if not report["accepted"] else "warn" if report["quarantine"] else "ok")
    common.status_banner(_status(report), summary, tone)

    cols = st.columns(4)
    for col, label, value in zip(
        cols,
        ("Проверено", "Загружено", "В карантине", "Валидность"),
        (_integer(metrics.get("n_records", 0)), _integer(report["clean"]),
         _integer(report["quarantine"]), _percent(metrics.get("validity"))),
    ):
        with col:
            common.stat_card(label, value)

    history = st.container(border=True)
    with history:
        _history(runs, batch_id)

    records_tab, quality_tab = st.tabs(["Карантин", "Диагностика запуска"])
    with records_tab:
        quarantine_review.render(engine, dataset, batch_id, report)
    with quality_tab:
        _diagnostics(report, batch_id)


def _history(runs: list[dict], selected: str) -> None:
    st.subheader("История загрузок", help="Последние 20 запусков. Время и ID доступны при наведении.")
    history = list(reversed(runs[:20]))
    p = common.pal()
    fig = go.Figure()
    for field, name, color in (("clean", "Загружено", p["blue"]),
                               ("quarantine", "Карантин", p["red"])):
        fig.add_bar(
            x=list(range(len(history))),
            y=[r["report"][field] for r in history],
            name=name,
            customdata=[_label(r) for r in history],
            marker=dict(color=color, opacity=[1 if r["batch_id"] == selected else 0.6
                                              for r in history]),
            hovertemplate="%{customdata}<br>%{y:,} записей",
        )
    common.style_fig(fig, height=245)
    fig.update_layout(barmode="stack", showlegend=True,
                      legend=dict(orientation="h", x=0, y=1.14),
                      margin=dict(l=8, r=8, t=30, b=24))
    step = max(1, len(history) // 5)
    tick_positions = list(range(0, len(history), step))
    fig.update_xaxes(
        tickmode="array", tickvals=tick_positions,
        ticktext=[f"№ {i + 1}" for i in tick_positions],
    )
    fig.update_yaxes(rangemode="tozero")
    common.show(fig)


def _diagnostics(report: dict, batch_id: str) -> None:
    contexts = [
        {"Показатель": "Идентификатор запуска", "Значение": batch_id},
        {"Показатель": "Источник", "Значение": "Kafka" if batch_id.startswith("kafka:") else "Пакет"},
        {"Показатель": "Версия порога", "Значение": str(report.get("threshold_revision", 0))},
        {"Показатель": "Порог модели", "Значение": str(report.get("adaptive_threshold") or "—")},
        {"Показатель": "На разметку", "Значение": str(report.get("sampled", 0))},
        {"Показатель": "Версия правил", "Значение": report.get("rules_version") or "—"},
        {"Показатель": "Эталонный профиль", "Значение": report.get("profile_version") or "—"},
    ]
    elapsed = report.get("elapsed_ms")
    if elapsed is not None:
        contexts.append({"Показатель": "Обработка и подготовка записи",
                         "Значение": f"{elapsed / 1000:.3f} с"})
    st.dataframe(pd.DataFrame(contexts), hide_index=True, width="stretch")
    if report.get("dataset_verdicts"):
        st.markdown("**Вердикты уровня партии**")
        st.dataframe(pd.DataFrame(report["dataset_verdicts"]), hide_index=True, width="stretch")
    windows = report.get("drift_windows", [])
    drift = (report.get("metrics") or {}).get("drift", {})
    rows = [{"Окно": w["number"], "Признак": c, "KS D": m.get("D"),
             "p-value": m.get("p"), "Дрейф": bool(m.get("drifted"))}
            for w in windows for c, m in w["metrics"].items()]
    rows += [{"Окно": "Партия", "Признак": c, "KS D": m.get("D"),
              "p-value": m.get("p"), "Дрейф": bool(m.get("drifted"))}
             for c, m in drift.items()]
    if rows:
        st.markdown("**Дрейф распределений**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
