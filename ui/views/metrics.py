"""Страница «Метрики качества»: история валидности и доли аномалий,
полнота столбцов (метр с треком до 1.0) и дрейф признаков за последний
запуск."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import common


def render() -> None:
    common.page_header("Метрики качества",
                       "Динамика метрик по запускам и покомпонентные "
                       "разрезы последнего запуска.")
    dsets = common.datasets()
    if not dsets:
        st.info("Хранилище пусто — выполните валидацию (CLI gate или API).")
        return
    ds = common.dataset_picker(dsets)
    p = common.pal()

    c1, c2 = st.columns(2)
    hist_val = common.store().metric_history(ds, "validity")
    if hist_val:
        with c1:
            common.show(common.history_fig(
                hist_val, "Валидность по запускам", p["blue"],
                threshold=common.VALIDITY_THRESHOLD,
                threshold_label=f"порог ворот "
                                f"{common.VALIDITY_THRESHOLD}"))
    hist_anom = common.store().metric_history(ds, "anomaly_rate")
    if hist_anom:
        with c2:
            common.show(common.history_fig(
                hist_anom, "Доля аномалий по запускам", p["red"],
                fill_to_zero=True))

    # полнота столбцов за последний запуск: заполненная часть — синий,
    # непокрытый остаток до 1.0 — светлый трек того же тона
    comp = common.metric_by_column(ds, "completeness")
    if not comp.empty:
        gaps = comp[comp["value"] < 1.0].sort_values("value")
        if gaps.empty:
            st.caption("Полнота: все столбцы заполнены (completeness = 1.0).")
        else:
            fig = go.Figure()
            fig.add_bar(x=[1.0] * len(gaps), y=gaps["column_name"],
                        orientation="h", width=0.5,
                        marker=dict(color=p["track"]),
                        hoverinfo="skip")
            fig.add_bar(x=gaps["value"], y=gaps["column_name"],
                        orientation="h", width=0.5,
                        marker=dict(color=p["blue"]), cliponaxis=False,
                        text=[f"{v:.4f}" for v in gaps["value"]],
                        textposition="outside",
                        textfont=dict(color=p["ink2"]),
                        hovertemplate="%{y}: %{x:.4f}<extra></extra>")
            fig.update_layout(barmode="overlay")
            fig.update_xaxes(range=[0, 1.08])
            common.style_fig(
                fig, title="Полнота столбцов за последний запуск "
                "(показаны только неполные)",
                height=max(180, 80 + 40 * len(gaps)))
            common.show(fig)
            st.caption("Остальные столбцы полны.")

    # дрейф признаков за последний запуск
    drift = common.metric_by_column(ds, "drift_D")
    if not drift.empty:
        top = drift.sort_values("value", ascending=False).head(10)
        fig = go.Figure(go.Bar(
            x=top["value"], y=top["column_name"], orientation="h",
            marker=dict(color=p["blue"]), cliponaxis=False,
            text=[f"{v:.3f}" for v in top["value"]],
            textposition="outside",
            textfont=dict(color=p["ink2"]),
            hovertemplate="%{y}: D = %{x:.4f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        common.style_fig(
            fig, title="Дрейф признаков за последний запуск "
            "(KS-статистика D, топ-10)",
            height=max(260, 60 + 26 * len(top)))
        common.show(fig)
