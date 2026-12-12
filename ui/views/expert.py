"""Expert feedback for the actual ETL sink."""
import os

from sqlalchemy import inspect, select
from sqlalchemy.exc import SQLAlchemyError
import streamlit as st

from dq_controller.etl import feedback as fb
from .quarantine_review import _authorized


def render(engine):
    st.subheader("Настройка порога по результатам ETL")
    if engine is None or not all(inspect(engine).has_table(t.name) for t in (fb.samples, fb.versions)):
        st.info("Для настройки порога нужна схема 0003 в приёмнике ETL.")
        return
    table = fb.samples
    with engine.connect() as conn:
        choices = conn.execute(select(table.c.dataset, table.c.profile_version,
                                      table.c.rules_version).distinct().order_by(
                                          table.c.dataset, table.c.profile_version,
                                          table.c.rules_version)).all()
    if not choices:
        st.info("Здесь появятся срабатывания после загрузки с адаптивным профилем.")
        return
    selected = st.selectbox("Набор, профиль и правила", choices,
                            format_func=lambda r: f"{r[0]} · {r[1][:10]} · {r[2][:10]}")
    scope = fb.Scope(*selected)
    operator = os.environ.get("DQ_QUARANTINE_REVIEWER", "operator")
    can_write = _authorized(engine)
    target = st.number_input("Целевая точность на разметке, %", 1, 100, 5) / 100
    with engine.connect() as conn:
        history = conn.execute(select(fb.versions).where(scope.where(fb.versions)).order_by(
            fb.versions.c.revision.desc())).mappings().all()
        rev = history[0]["revision"] if history else 0
        current = history[0]["threshold"] if history else conn.scalar(
            select(table.c.threshold).where(scope.where(table)).limit(1))
        key = f"feedback_cohort:{scope}:{rev}"
        if st.button("Обновить список партий") or key not in st.session_state:
            st.session_state[key] = list(conn.scalars(
                select(table.c.batch_id).where(scope.where(table), table.c.revision == rev)
                .distinct().order_by(table.c.batch_id).limit(8)))
        cohort = st.session_state[key]
        proposal = fb.propose(conn, scope, rev, target, batches=cohort)
        st.caption(f"Партий в расчёте: {len(cohort)}. Взяты первые восемь по коду или все доступные. "
                   "Список зафиксирован до обновления или смены версии.")
        pending = conn.execute(select(table).where(
            scope.where(table), table.c.revision == rev, table.c.batch_id.in_(cohort), table.c.label.is_(None)
        ).order_by(table.c.source, table.c.batch_id, table.c.row_number)).mappings().all()
        if len(pending) > 10:
            page = st.number_input("Страница разметки", 1, (len(pending) + 9) // 10, 1)
            pending = pending[(page - 1) * 10:page * 10]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Порог версии {rev}", f"{current:.5f}")
    c2.metric("Случайных меток", proposal["random"])
    c3.metric("Осталось случайных", proposal["remaining"])
    st.caption("Порог учитывает только случайные метки. Для расчёта завершите их разметку. "
               "Нужно хотя бы 20 примеров выше предлагаемого порога. Приоритетные примеры "
               "помогают разобрать самые необычные записи.")
    if not can_write:
        st.info("Для разметки и публикации введите токен оператора.")
    try:
        if can_write and pending:
            answers = {}
            with st.form("expert_labels"):
                for r in pending:
                    left, right = st.columns([3, 2])
                    source = "Случайный отбор" if r["source"] == "random" else "Приоритет"
                    left.text(f"{source} · {r['batch_id']} · строка {r['row_number']} · "
                              f"оценка {r['score']:.4f}")
                    left.caption("   ".join(f"{f['name']}: {f['z']:+.1f} σ" for f in r["features"]))
                    key = (scope, rev, r["batch_id"], r["row_number"])
                    answer = right.selectbox("Метка эксперта", ["Пропустить", "Аномалия", "Норма"],
                                             key=str(key), label_visibility="collapsed")
                    if answer != "Пропустить":
                        answers[(r["batch_id"], r["row_number"])] = answer == "Аномалия"
                if st.form_submit_button("Сохранить метки"):
                    fb.label(engine, scope, rev, answers, operator)
                    st.rerun()
        if proposal["threshold"] is not None:
            st.success(f"Предложенный порог {proposal['threshold']:.5f}. "
                       f"Выше порога останется {proposal['support']} случайных примеров.")
            if can_write and st.button("Опубликовать порог для следующих партий",
                                       key=f"publish:{scope}:{rev}:{proposal['threshold']}"):
                fb.publish(engine, scope, rev, operator, proposal=proposal)
                st.rerun()
        elif not proposal["remaining"]:
            st.info("Нет обоснованного повышения порога. Действует текущая версия.")
        if history:
            with st.expander("История и возврат к предыдущему порогу"):
                st.dataframe([{"Версия": r["revision"], "Порог": r["threshold"],
                               "Оператор": r["operator"], "Основание": str(r["evidence"])}
                              for r in history], hide_index=True)
                previous = st.selectbox("Версия для восстановления", list(range(rev)))
                if can_write and st.button("Восстановить как новую версию",
                                           key=f"restore:{scope}:{rev}:{previous}"):
                    fb.publish(engine, scope, rev, operator, restore=previous)
                    st.rerun()
    except ValueError as exc:
        st.error(str(exc))
    except SQLAlchemyError:
        st.error("Не удалось сохранить решение. Обновите страницу.")

