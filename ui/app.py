"""Веб-интерфейс DQ-Controller (Streamlit): обзор, метрики, вердикты,
правила, разметка срабатываний.

Запуск:  streamlit run ui/app.py
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

import common
import etl_reader
from views import etl, expert, feedback, metrics, overview, rules, verdicts

st.set_page_config(page_title="DQ-Controller", page_icon=":material/verified:",
                   layout="wide")
st.logo(str(Path(__file__).parent / "assets" / "logo.svg"), size="large")
common.inject_css()

with st.sidebar:
    with st.expander("Подключения"):
        db_url = st.text_input(
            "База метаданных", os.environ.get("DQ_DB_URL", common.DEFAULT_DB_URL),
            type="password",
            help="SQLAlchemy URL. Используется для метрик, правил и разметки.")
        target_url = st.text_input(
            "Приёмник ETL", os.environ.get("DQ_TARGET_URL", ""),
            type="password",
            help="Пустое поле использует ту же БД, что и метаданные.")

    try:
        store = common.get_store(db_url)
        with store.engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
    except Exception:
        st.session_state.pop("store", None)
        st.warning("База метаданных недоступна. Проверьте подключение.")
    else:
        st.session_state["store"] = store

    try:
        target = etl_reader.connection(target_url or db_url)
        etl_datasets = etl_reader.datasets(target)
    except Exception:
        target, etl_datasets = None, []
        st.warning("Приёмник ETL недоступен. Проверьте подключение.")
    st.button("Обновить данные", icon=":material/refresh:")


def home() -> None:
    if etl_datasets:
        etl.render(target, etl_datasets)
    elif "store" in st.session_state:
        overview.render()
    else:
        common.page_header("Мониторинг качества данных")
        st.info("Укажите подключение к хранилищу в боковой панели.")


def annotations():
    common.page_header("Экспертная разметка")
    expert.render(target)
    if "store" not in st.session_state:
        return
    with st.expander("Отдельная разметка вердиктов из базы метаданных"):
        st.caption("Исторические метки без версии профиля не изменяют пороги ETL.")
        feedback.render()


pages = [st.Page(home, title="Обзор", icon=":material/dashboard:", default=True)]
if "store" in st.session_state:
    if etl_datasets:
        pages.append(st.Page(overview.render, title="Сводка метаданных",
                             icon=":material/query_stats:", url_path="legacy-overview"))
    pages.extend([
        st.Page(metrics.render, title="Метрики качества",
                icon=":material/monitoring:", url_path="metrics"),
        st.Page(verdicts.render, title="Вердикты",
                icon=":material/rule:", url_path="verdicts"),
        st.Page(rules.render, title="Правила",
                icon=":material/edit_note:", url_path="rules"),
    ])
if target is not None or "store" in st.session_state:
    pages.append(st.Page(annotations, title="Разметка срабатываний",
                         icon=":material/fact_check:", url_path="feedback"))
st.navigation(pages).run()
