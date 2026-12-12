"""Страница «Вердикты»: журнал срабатываний с фильтрами по правилу,
типу нарушения и уровню серьёзности; выгрузка выборки в CSV."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common


def render() -> None:
    common.page_header("Журнал вердиктов",
                       "Последние срабатывания правил всех уровней "
                       "гибридного движка (до 500 записей).")
    dfv = common.verdicts_df(limit=500)
    if dfv.empty:
        st.info("Вердиктов пока нет.")
        return
    p = common.pal()

    c1, c2, c3 = st.columns(3)
    rule_f = c1.multiselect("Правило", sorted(dfv["rule_id"].unique()))
    type_f = c2.multiselect(
        "Тип нарушения", sorted(dfv["violation_type"].unique()),
        format_func=lambda v: common.VIOLATION_LABELS.get(v, v))
    sev_f = c3.multiselect(
        "Серьёзность", sorted(dfv["severity"].unique()),
        format_func=lambda s: common.SEVERITY_LABELS.get(s, str(s)))

    view = dfv
    if rule_f:
        view = view[view["rule_id"].isin(rule_f)]
    if type_f:
        view = view[view["violation_type"].isin(type_f)]
    if sev_f:
        view = view[view["severity"].isin(sev_f)]

    m1, m2, m3 = st.columns(3)
    with m1:
        common.stat_card("Показано вердиктов", str(len(view)))
    with m2:
        common.stat_card("Критичных (ERROR+)",
                         str(int((view["severity"] >= 3).sum())))
    with m3:
        common.stat_card("Правил сработало", str(view["rule_id"].nunique()))
    st.write("")

    table = view[["dataset", "record_id", "rule_id", "severity",
                  "violation_type", "column_name", "detail", "ts"]].copy()
    table["severity"] = table["severity"].map(common.SEVERITY_LABELS)
    table["violation_type"] = table["violation_type"].map(
        lambda v: common.VIOLATION_LABELS.get(v, v))
    table["ts"] = pd.to_datetime(table["ts"], unit="s").dt.strftime(
        "%d.%m.%Y %H:%M")
    table.columns = ["Набор данных", "Запись", "Правило", "Серьёзность",
                     "Тип нарушения", "Столбец", "Детали", "Время"]
    # «бейдж»: заливка уровня под активную тему, текст остаётся текстовым
    sev_bg = {v: common.severity_bg(k)
              for k, v in common.SEVERITY_LABELS.items()}
    styled = table.style.map(
        lambda v: f"background-color: {sev_bg[v]}; font-weight: 600;"
        if v in sev_bg else "", subset=["Серьёзность"])
    st.dataframe(styled, width="stretch", hide_index=True)
    st.download_button(
        "Выгрузить выборку в CSV",
        table.to_csv(index=False).encode("utf-8-sig"),
        file_name="verdicts.csv", mime="text/csv",
        icon=":material/download:")

    # топ правил по числу срабатываний (по отфильтрованной выборке)
    top = view["rule_id"].value_counts().head(10)
    if not top.empty:
        fig = go.Figure(go.Bar(
            x=top.values, y=top.index, orientation="h",
            marker=dict(color=p["blue"]), cliponaxis=False,
            text=top.values, textposition="outside",
            textfont=dict(color=p["ink2"]),
            hovertemplate="%{y}: %{x}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        common.style_fig(fig, title="Топ правил по числу срабатываний",
                         height=max(240, 60 + 30 * len(top)))
        common.show(fig)
