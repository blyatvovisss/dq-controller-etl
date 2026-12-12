"""Страница «Правила»: редактор YAML-документов правил с проверкой
синтаксиса, сводкой правил (чипы серьёзности и версий) и
версионированием в хранилище."""
from __future__ import annotations

import streamlit as st
import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

import common
from dq_controller.rules.dsl import validate_document
from dq_controller.storage.models import RuleVersionRow

_SEV_LEVEL = {"info": 1, "warning": 2, "error": 3, "critical": 4}


def _active_versions() -> dict[str, int]:
    """Актуальная (активная) версия каждого правила в хранилище."""
    with Session(common.store().engine) as s:
        q = select(RuleVersionRow.rule_id,
                   func.max(RuleVersionRow.version)).where(
            RuleVersionRow.active).group_by(RuleVersionRow.rule_id)
        return dict(s.execute(q).all())


def render() -> None:
    common.page_header("Правила контроля",
                       "Декларативные YAML-документы правил: проверка "
                       "синтаксиса и версионирование в хранилище.")
    files = sorted((common.ROOT / "rules" / "examples").glob("*.yaml"))
    if not files:
        st.info("Файлы правил не найдены (rules/examples/*.yaml).")
        return
    c, _ = st.columns([1, 2])
    fsel = c.selectbox("Файл правил", files, format_func=lambda p: p.name)
    p = common.pal()

    left, right = st.columns([3, 2])
    with left:
        tab_edit, tab_view = st.tabs(["Редактор", "Просмотр с подсветкой"])
        with tab_edit:
            text = st.text_area("YAML-документ",
                                fsel.read_text(encoding="utf-8"),
                                height=440, key=f"yaml_{fsel.name}",
                                label_visibility="collapsed")
            b1, b2 = st.columns(2)
            check = b1.button("Проверить синтаксис", width="stretch",
                              icon=":material/rule:")
            save = b2.button("Сохранить как новую версию", type="primary",
                             width="stretch", icon=":material/save:")
        with tab_view:
            st.code(text, language="yaml")

    # разбор редактируемого буфера для панели сводки и действий
    doc, parse_error = None, None
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as e:
        parse_error = f"ошибка YAML: {e}"
    errors = [parse_error] if parse_error else validate_document(doc)

    with right:
        st.markdown("**Сводка документа**")
        if errors:
            st.error("\n\n".join(errors))
        else:
            versions = _active_versions()
            for r in doc["rules"]:
                sev_name = str(r.get("severity", "error")).lower()
                level = _SEV_LEVEL.get(sev_name, 3)
                sev_chip = common.chip(sev_name.upper(),
                                       common.severity_bg(level))
                ver = versions.get(r["id"])
                ver_chip = common.chip(
                    f"версия {ver}" if ver else "не версионировано",
                    p["panel"])
                with st.container(border=True):
                    st.markdown(f"`{r['id']}` {sev_chip} {ver_chip}",
                                unsafe_allow_html=True)
                    st.caption(f"{r.get('predicate', '?')}: "
                               f"{r.get('description', 'без описания')}")

    if check:
        if errors:
            st.error("\n\n".join(errors))
        else:
            st.success(f"Синтаксис корректен. Правил: {len(doc['rules'])}")
    if save:
        if errors:
            st.error("Сохранение отклонено:\n\n" + "\n\n".join(errors))
        else:
            fsel.write_text(text, encoding="utf-8")
            for r in doc["rules"]:
                common.store().save_rule_version(r["id"], r)
            st.toast("Сохранено; версии зафиксированы в хранилище.",
                     icon="✅")
            st.rerun()
