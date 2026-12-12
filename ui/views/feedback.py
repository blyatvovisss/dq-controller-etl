"""Страница «Разметка срабатываний»: экспертная разметка аномалий
адаптивного уровня — вход контура перекалибровки порогов (F_a).

Карточка показывает контекст срабатывания (score, порог и наиболее
отклонившиеся от эталона признаки записи) — эксперту не нужно искать
запись по номеру в исходных данных."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st
from sqlalchemy import func
from sqlalchemy.orm import Session

import common
from dq_controller.storage.models import FeedbackRow, VerdictRow


def _context(row: pd.Series) -> dict:
    """Контекст вердикта: dict из JSON-колонки (или пусто у старых записей)."""
    ctx = row.get("context")
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx)
        except json.JSONDecodeError:
            ctx = None
    return ctx if isinstance(ctx, dict) else {}


def _fmt_value(v: float) -> str:
    s = f"{v:,.2f}".replace(",", " ")
    return s.removesuffix(".00")


def render() -> None:
    common.page_header("Разметка срабатываний",
                       "Журнал вердиктов. Метки этого раздела хранятся отдельно от порогов ETL.")

    store = common.store()
    with Session(store.engine) as s:
        unlabeled = s.query(VerdictRow).filter(
            VerdictRow.violation_type == "statistical_anomaly",
            ~s.query(FeedbackRow).filter(
                FeedbackRow.verdict_id == VerdictRow.verdict_id).exists(),
        )
        pending_count = unlabeled.count()
        pending = pd.read_sql(unlabeled.order_by(VerdictRow.ts.desc()).limit(10).statement,
                              store.engine)
        by_label = dict(s.query(FeedbackRow.is_true_positive, func.count())
                        .group_by(FeedbackRow.is_true_positive).all())

    n_true, n_false = by_label.get(True, 0), by_label.get(False, 0)
    m1, m2, m3 = st.columns(3)
    with m1:
        common.stat_card("Неразмеченных", str(pending_count))
    with m2:
        common.stat_card("Размечено истинных", str(n_true))
    with m3:
        common.stat_card("Размечено ложных", str(n_false))

    # прогресс разметки текущей выборки
    done = n_true + n_false
    total = done + pending_count
    if total:
        st.progress(done / total,
                    text=f"Размечено {done} из {total} срабатываний")

    if pending.empty:
        st.info("Неразмеченных срабатываний нет.")
        return

    st.write("")
    p = common.pal()
    for _, row in pending.head(10).iterrows():
        ctx = _context(row)
        feats = ctx.get("features") or []
        score = float(row["score"]) if pd.notna(row.get("score")) else None
        with st.container(border=True):
            c1, c2, c3 = st.columns([5, 2, 2])
            chips = [common.chip(
                common.SEVERITY_LABELS.get(int(row["severity"]), "?"),
                common.severity_bg(int(row["severity"])))]
            if score is not None:
                thr = ctx.get("threshold")
                chips.append(common.chip(
                    f"score {score:.3f}"
                    + (f" · порог {thr:.3f}" if thr else ""), p["panel"]))
            c1.text(f"{row['dataset']} · запись {row['record_id']}")
            c1.markdown(" ".join(chips), unsafe_allow_html=True)
            if feats:
                # топ-3 отклонения — достаточно для решения без поиска записи
                summary = " · ".join(
                    f"`{f['name']}` = {_fmt_value(f['value'])} "
                    f"({abs(f['z']):.1f}σ)" for f in feats[:3])
                c1.markdown(f"Наибольшие отклонения от эталона: {summary}")
                c1.caption("Isolation Forest · "
                           f"{pd.to_datetime(row['ts'], unit='s'):%d.%m.%Y %H:%M}")
            else:  # старые вердикты без контекста
                c1.caption(f"{row['detail']} · "
                           f"{pd.to_datetime(row['ts'], unit='s'):%d.%m.%Y %H:%M}")
            if c2.button("Истинное срабатывание", type="primary",
                         key=f"tp_{row['verdict_id']}",
                         icon=":material/check_circle:",
                         width="stretch"):
                store.add_feedback(row["verdict_id"], row["dataset"],
                                   score or 0.0, True)
                st.toast("Отмечено как истинное срабатывание.", icon="✅")
                st.rerun()
            if c3.button("Ложное срабатывание",
                         key=f"fp_{row['verdict_id']}",
                         icon=":material/cancel:",
                         width="stretch"):
                store.add_feedback(row["verdict_id"], row["dataset"],
                                   score or 0.0, False)
                st.toast("Отмечено как ложное срабатывание.", icon="🚫")
                st.rerun()
            if feats:
                with st.expander(f"Все признаки записи "
                                 f"(топ-{len(feats)} по отклонению)"):
                    st.dataframe(pd.DataFrame(
                        [{"Признак": f["name"],
                          "Значение": _fmt_value(f["value"]),
                          "Отклонение от эталона": f"{abs(f['z']):.1f}σ"}
                         for f in feats]),
                        hide_index=True, width="stretch")
