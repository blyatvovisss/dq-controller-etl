"""Operator queue for reviewing and releasing quarantined ETL rows."""
from __future__ import annotations

from collections import Counter
import json
import os
from secrets import compare_digest

import pandas as pd
import plotly.graph_objects as go
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError, SQLAlchemyError
import streamlit as st

import common
from dq_controller.security.pii import PIIMasker
from dq_controller.etl.delivery import delivery_counts
from dq_controller.etl.pipeline import QualityPipeline, QualityPolicy
from dq_controller.etl.review import QuarantineReview, ReviewFilter

PAGE_SIZE = 50
STATUSES = {"pending": "К разбору", "released": "Одобрено к доставке",
            "rejected": "Отклонено", "all": "Все"}
BATCH_ONLY = "<batch-only>"


def render(engine, dataset: str, batch_id: str, report: dict) -> None:
    if not report["quarantine"]:
        st.info("В этом запуске карантин пуст.")
        return

    queue = QuarantineReview(engine)
    dispositions = queue.counts(dataset, batch_id)
    released, rejected = (dispositions.get(status, 0) for status in ("released", "rejected"))
    stats = st.columns(3)
    for col, label, count in zip(
            stats, ("К разбору", "Одобрено к доставке", "Отклонено"),
            (report["quarantine"] - released - rejected, released, rejected)):
        with col:
            common.stat_card(label, f"{count:,}".replace(",", " "))
    if released:
        delivery = delivery_counts(engine, dataset, batch_id)
        unqueued = released - sum(delivery.values())
        status = f"В конечной таблице: {delivery.get('delivered', 0)}"
        status += f" · Ожидают доставки: {delivery.get('pending', 0)}"
        if delivery.get("retry"):
            status += f" · Будут повторены после ошибки: {delivery['retry']}"
        if unqueued:
            status += f" · Прежние решения без задания: {unqueued}"
        st.caption(status)
    scope = f"review:{dataset}:{batch_id}"
    cols = st.columns(2)
    status = cols[0].selectbox("Статус разбора", STATUSES,
                               format_func=STATUSES.get, key=f"{scope}:status")
    rule_counts = report.get("quarantine_by_rule")
    if rule_counts is None:
        rule_counts = queue.historical_rule_counts(dataset, batch_id)
    _reason_chart(rule_counts)
    options = [None, *sorted(rule_counts, key=rule_counts.get, reverse=True)]
    if not report["accepted"]:
        options.append(BATCH_ONLY)
    rule = cols[1].selectbox(
        "Причина карантина", options,
        key=f"{scope}:rule",
        format_func=lambda v: ("Все причины" if v is None else
                               "Только блокировка партии, без ошибок строки" if v == BATCH_ONLY else v),
    )
    exclusive = bool(rule and rule != BATCH_ONLY and st.checkbox(
        "Только эта причина", value=True, key=f"{scope}:exclusive",
        help="Записи с дополнительными нарушениями останутся вне выборки."))
    flags = ReviewFilter(rule=None if rule == BATCH_ONLY else rule,
                         status=status, batch_only=rule == BATCH_ONLY, exclusive=exclusive)
    scope += f":{status}:{rule}:{exclusive}"
    total, rows = queue.page(dataset, batch_id, flags, limit=PAGE_SIZE)
    st.caption(f"В выборке: {total:,} записей".replace(",", " "))
    if total:
        pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
        page_key = f"{scope}:page"
        if st.session_state.get(page_key, 1) > pages:
            st.session_state[page_key] = 1
        if pages > 1:
            page = st.number_input("Страница", min_value=1, max_value=pages,
                                   value=1, step=1, key=page_key)
            if page != 1:
                _, rows = queue.page(dataset, batch_id, flags, offset=(page - 1) * PAGE_SIZE,
                                     limit=PAGE_SIZE)
        selected = _preview(queue, dataset, batch_id, rows, scope)
        if status == "pending" and _authorized(engine):
            _bulk(queue, dataset, batch_id, flags, scope, total, selected)
            _corrections(queue, dataset, batch_id, flags, scope, rows, total)
    else:
        st.info("По этим фильтрам записей нет.")

    history = queue.history(dataset, batch_id)
    if history:
        with st.expander("Журнал решений"):
            st.dataframe(pd.DataFrame([
                {"Время": pd.to_datetime(row["created_at"], utc=True).strftime("%d.%m.%Y %H:%M UTC"),
                 "Решение": ("После перепроверки" if row["selection"].get("mode") == "corrected"
                             else STATUSES.get(row["decision"], row["decision"])),
                 "Строк": row["row_count"], "Оператор": row["reviewer"],
                 "Обоснование": row["justification"],
                 "Правило": row["selection"].get("rule") or "—"}
                for row in history
            ]), hide_index=True, width="stretch")


def _reason_chart(counts: dict[str, int]) -> None:
    top = Counter(counts).most_common(8)
    if top:
        fig = go.Figure(go.Bar(
            x=[count for _, count in top], y=[rule for rule, _ in top],
            orientation="h", marker_color=common.pal()["red"],
            hovertemplate="%{y}: %{x:,} записей<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed")
        common.show(common.style_fig(fig, title="Причины карантина по всей партии",
                                     height=125 + 33 * len(top)))


def _preview(queue: QuarantineReview, dataset: str, batch_id: str,
             rows: list[dict], scope: str) -> int | None:
    if not rows:
        return None
    st.dataframe(pd.DataFrame([
        {"Строка": row["row_number"], "Статус": STATUSES[row["status"]],
         "Правила": ", ".join(dict.fromkeys(r.get("rule", "—") for r in row["reasons"])),
         "Детали": " · ".join(r["detail"] for r in row["reasons"] if r.get("detail"))}
        for row in rows
    ]), hide_index=True, width="stretch")
    selection = None
    with st.expander("Данные записи"):
        by_position = {row["row_number"]: row for row in rows}
        selection = st.selectbox("Номер строки во входной партии", list(by_position),
                                 key="etl_row")
        chosen = by_position[selection]
        if chosen["event_key"]:
            st.code(chosen["event_key"], language=None)
        if chosen["status"] == "released":
            st.caption("Исходная запись")
        st.json(PIIMasker().mask_payload(chosen["payload"]), expanded=False)
        if chosen["status"] == "released":
            payload = queue.released_payload(dataset, batch_id, selection)
            if payload is not None and payload != chosen["payload"]:
                st.caption("Загруженные данные")
                st.json(PIIMasker().mask_payload(payload), expanded=False)
    st.download_button("Скачать текущую страницу", data=json.dumps(PIIMasker().mask_payload(rows), ensure_ascii=False),
                       file_name="quarantine.json", mime="application/json",
                       icon=":material/download:", key=f"{scope}:download")
    return selection


def _authorized(engine) -> bool:
    token = os.environ.get("DQ_QUARANTINE_REVIEW_TOKEN")
    target = os.environ.get("DQ_TARGET_URL") or os.environ.get("DQ_DB_URL")
    if not token or not target:
        return False
    try:
        if engine.url != make_url(target):
            return False
    except ArgumentError:
        return False
    with st.expander("Доступ к решениям"):
        entered = st.text_input("Токен оператора", type="password", key="quarantine_token")
        return compare_digest(entered.encode(), token.encode())


def _bulk(queue: QuarantineReview, dataset: str, batch_id: str, flags: ReviewFilter,
          scope: str, count: int, row_number: int | None) -> None:
    st.subheader("Решение по записям")
    only_row = st.checkbox("Применить только к выбранной строке", key=f"{scope}:single",
                           disabled=row_number is None)
    if only_row:
        flags = ReviewFilter(rule=flags.rule, batch_only=flags.batch_only,
                             exclusive=flags.exclusive, row_number=row_number)
        count = 1
    snapshot_key = f"{scope}:snapshot:{flags.row_number}"
    with st.form(f"{scope}:decision"):
        decision = st.radio("Действие", ["rejected", "released"], horizontal=True,
                            format_func=lambda v: "Загрузить как исключение" if v == "released"
                            else "Отклонить и оставить в карантине")
        reason = st.text_area("Обоснование", max_chars=2000)
        confirm = st.checkbox(f"Подтверждаю решение для {count:,} записей".replace(",", " "))
        submitted = st.form_submit_button("Применить решение", type="primary")
    if not submitted:
        st.session_state[snapshot_key] = count
        return
    if not confirm:
        st.warning("Подтвердите решение для указанного количества записей.")
        return
    try:
        queue.decide(dataset, batch_id, flags, decision,
                     expected=st.session_state.get(snapshot_key, 0),
                     reviewer=os.environ.get("DQ_QUARANTINE_REVIEWER", "operator"),
                     justification=reason)
    except ValueError as exc:
        st.error(str(exc))
    except SQLAlchemyError:
        st.error("Не удалось сохранить решение. Транзакция отменена.")
    else:
        st.toast("Записи поставлены в очередь доставки." if decision == "released"
                 else "Решение записано в журнал.", icon=":material/check:")
        st.rerun()


def _corrections(queue: QuarantineReview, dataset: str, batch_id: str,
                 flags: ReviewFilter, scope: str, rows: list[dict], total: int) -> None:
    rules = os.environ.get("DQ_REVIEW_RULES")
    with st.expander("Загрузить исправленный JSON"):
        if not rules:
            st.caption("Для перепроверки администратор указывает DQ_REVIEW_RULES и, при наличии, DQ_REVIEW_PROFILE.")
            return
        template = [{"row_number": r["row_number"], "payload": r["payload"]} for r in rows]
        st.download_button("Шаблон текущей страницы", json.dumps(template, ensure_ascii=False, indent=2),
                           file_name="corrections.json", mime="application/json", key=f"{scope}:template")
        template_key = f"{scope}:group-template"
        if st.button("Подготовить шаблон всей выборки", disabled=total > 5000,
                     key=f"{scope}:prepare-template"):
            try:
                group = queue.correction_template(dataset, batch_id, flags)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state[template_key] = json.dumps(group, ensure_ascii=False)
        if template_key in st.session_state:
            st.download_button("Скачать шаблон выборки", st.session_state[template_key],
                               file_name="corrections-group.json", mime="application/json")
        st.caption("Укажите номера строк исходной партии и исправленные значения. До 5 000 строк за загрузку.")
        with st.form(f"{scope}:corrections"):
            upload = st.file_uploader("JSON с исправлениями", type=["json"])
            reason = st.text_area("Обоснование исправлений", max_chars=2000)
            submitted = st.form_submit_button("Перепроверить и загрузить")
        if not submitted:
            return
        try:
            if upload is None or upload.size > 16 * 1024 * 1024:
                raise ValueError("выберите JSON размером до 16 МиБ")
            data = json.loads(upload.getvalue())
            if not isinstance(data, list) or not all(
                    isinstance(row, dict) and type(row.get("row_number")) is int
                    and isinstance(row.get("payload"), dict) for row in data):
                raise ValueError("ожидается массив объектов с полями row_number и payload")
            corrections = {row["row_number"]: row["payload"] for row in data}
            if len(corrections) != len(data):
                raise ValueError("номера строк в файле повторяются")
            json.dumps(corrections, allow_nan=False)
            try:
                pipeline = QualityPipeline.from_files(
                    rules, QualityPolicy("quarantine", 0.0), os.environ.get("DQ_REVIEW_PROFILE"))
            except OSError as exc:
                raise ValueError("настроенные файлы правил или профиля недоступны") from exc
            queue.correct(dataset, batch_id, corrections, pipeline,
                          reviewer=os.environ.get("DQ_QUARANTINE_REVIEWER", "operator"),
                          justification=reason)
        except (ValueError, UnicodeError) as exc:
            st.error(str(exc))
        except SQLAlchemyError:
            st.error("Не удалось загрузить исправления. Транзакция отменена.")
        else:
            st.session_state.pop(template_key, None)
            st.toast("Исправленные записи поставлены в очередь доставки.", icon=":material/check:")
            st.rerun()
