"""Страница «Обзор»: сводка качества по набору данных — баннер
качественных ворот, карточки KPI со спарклайнами, история валидности
и разрезы вердиктов."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import common
from dq_controller.storage.models import VerdictRow


def render() -> None:
    common.page_header("Обзор качества данных",
                       "Состояние последнего запуска валидации и динамика "
                       "по истории запусков.")
    dsets = common.datasets()
    if not dsets:
        st.info("Хранилище пусто — выполните валидацию (CLI gate, API "
                "или `python ui/populate_demo.py`).")
        return
    ds = common.dataset_picker(dsets)
    p = common.pal()

    validity, d_val = common.latest_metric(ds, "validity")
    anomaly, d_anom = common.latest_metric(ds, "anomaly_rate")
    n_records, _ = common.latest_metric(ds, "n_records")
    by_sev = common.verdict_counts(ds, VerdictRow.severity)
    total_verdicts = sum(by_sev.values())

    hist_val = common.store().metric_history(ds, "validity")
    hist_anom = common.store().metric_history(ds, "anomaly_rate")
    hist_rec = common.store().metric_history(ds, "n_records")

    # статус качественных ворот
    if validity is not None:
        common.gate_banner(validity >= common.VALIDITY_THRESHOLD, validity)

    # карточки KPI последнего запуска со спарклайнами истории
    cols = st.columns(4)
    with cols[0]:
        common.stat_card("Валидность", f"{validity:.4f}" if validity is not None else "—", delta=d_val,
                         up_is_good=True,
                         trend=[v for _, v in hist_val],
                         trend_color=p["blue"])
    with cols[1]:
        common.stat_card("Доля аномалий", f"{anomaly:.4f}" if anomaly is not None else "—", delta=d_anom,
                         up_is_good=False,
                         trend=[v for _, v in hist_anom],
                         trend_color=p["red"])
    with cols[2]:
        common.stat_card("Записей в последнем запуске",
                         f"{int(n_records):,}".replace(",", " ") if n_records is not None else "—",
                         trend=[v for _, v in hist_rec],
                         trend_color=p["blue"])
    with cols[3]:
        common.stat_card("Вердиктов всего",
                         f"{total_verdicts:,}".replace(",", " "))

    # история валидности и вердикты по типам
    c1, c2 = st.columns(2)
    if hist_val:
        with c1:
            common.show(common.history_fig(
                hist_val, "История валидности по запускам", p["blue"],
                threshold=common.VALIDITY_THRESHOLD,
                threshold_label=f"порог ворот "
                                f"{common.VALIDITY_THRESHOLD}"))

    by_type = common.verdict_counts(ds, VerdictRow.violation_type)
    if by_type:
        # цвет закреплён за типом нарушения; метка типа — на оси
        keys = sorted(by_type, key=by_type.get, reverse=True)
        labels = [common.VIOLATION_LABELS.get(k, k) for k in keys]
        fig = go.Figure(go.Bar(
            x=[by_type[k] for k in keys], y=labels, orientation="h",
            marker=dict(color=[common.violation_color(k) for k in keys]),
            cliponaxis=False,
            text=[by_type[k] for k in keys], textposition="outside",
            textfont=dict(color=p["ink2"]),
            hovertemplate="%{y}: %{x}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        common.style_fig(fig, title="Вердикты по типам нарушений",
                         height=max(170, 90 + 42 * len(keys)))
        fig.update_layout(bargap=0.4)
        with c2:
            common.show(fig)

    # разрез по уровню серьёзности; цвет всегда продублирован текстовой меткой
    if by_sev:
        order = sorted(by_sev)
        labels = [f"{common.SEVERITY_LABELS.get(s, str(s))} — {common.SEVERITY_RU.get(s, '—')}"
                  for s in order]
        fig = go.Figure(go.Bar(
            x=[by_sev[s] for s in order], y=labels, orientation="h",
            marker=dict(color=[common.SEVERITY_COLORS.get(s, p["blue"]) for s in order]),
            cliponaxis=False,
            text=[by_sev[s] for s in order], textposition="outside",
            textfont=dict(color=p["ink2"]),
            hovertemplate="%{y}: %{x}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        common.style_fig(fig, title="Вердикты по уровню серьёзности",
                         height=max(160, 90 + 42 * len(order)))
        fig.update_layout(bargap=0.4)
        common.show(fig)
