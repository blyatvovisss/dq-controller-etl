"""Общие элементы веб-интерфейса: подключение к хранилищу, палитра
(светлая и тёмная), оформление графиков Plotly, карточки KPI, баннер
качественных ворот и типовые выборки из хранилища метаданных."""
from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
try:
    import dq_controller  # noqa: F401
except ImportError:  # запуск без установленного пакета
    sys.path.insert(0, str(ROOT))

from sqlalchemy import func  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from dq_controller.storage.models import MetricRow, VerdictRow  # noqa: E402
from dq_controller.storage.store import MetadataStore  # noqa: E402

DEFAULT_DB_URL = f"sqlite:///{ROOT / 'dq_metadata.db'}"
VALIDITY_THRESHOLD = 0.95  # порог валидности качественных ворот (cli gate)

# ── палитра ──────────────────────────────────────────────────────────
# Одни и те же роли в двух наборах: значения подобраны под свою
# поверхность и проверены валидатором (CVD-разнесение, контраст);
# тёмный набор — те же тона, пересчитанные под тёмную поверхность.
PALETTES = {
    "light": dict(
        surface="#fcfcfb", panel="#f0efec", card="#ffffff",
        ink="#0b0b0b", ink2="#52514e", muted="#898781",
        grid="#e1e0d9", axis="#c3c2b7", border="rgba(11,11,11,0.10)",
        blue="#2a78d6", red="#e34948", track="#dbe7f7",
        delta_good="#006300", delta_bad="#d03b3b",
        ok_bg="#e7f3e7", ok_ink="#0b5c0b",
        fail_bg="#fbe5e5", fail_ink="#8f1f1f",
    ),
    "dark": dict(
        surface="#1a1a19", panel="#262624", card="#222221",
        ink="#ffffff", ink2="#c3c2b7", muted="#898781",
        grid="#2c2c2a", axis="#383835", border="rgba(255,255,255,0.10)",
        blue="#3987e5", red="#e66767", track="#22344d",
        delta_good="#0ca30c", delta_bad="#e66767",
        ok_bg="#12351a", ok_ink="#7fd98a",
        fail_bg="#3a1717", fail_ink="#f19999",
    ),
}

# категориальные цвета типов нарушений: фиксированное соответствие
# «сущность → цвет» (не зависит от состава и порядка данных на графике)
VIOLATION_COLORS = {
    "light": {
        "schema_violation": "#2a78d6",
        "value_violation": "#1baf7a",
        "statistical_anomaly": "#4a3aa7",
        "distribution_drift": "#eb6834",
        "metric_threshold": "#e87ba4",
    },
    "dark": {
        "schema_violation": "#3987e5",
        "value_violation": "#199e70",
        "statistical_anomaly": "#9085e9",
        "distribution_drift": "#d95926",
        "metric_threshold": "#d55181",
    },
}

SEVERITY_LABELS = {1: "INFO", 2: "WARNING", 3: "ERROR", 4: "CRITICAL"}
SEVERITY_RU = {1: "информация", 2: "предупреждение", 3: "ошибка", 4: "критично"}
# статусные цвета фиксированы в обеих темах;
# применяются только вместе с текстовой меткой уровня
SEVERITY_COLORS = {1: "#2a78d6", 2: "#fab219", 3: "#ec835a", 4: "#d03b3b"}
# заливки «бейджей» уровня в таблицах и чипах (текст остаётся текстовым)
SEVERITY_BG = {
    "light": {1: "#e3edfa", 2: "#fdf1d6", 3: "#fce7de", 4: "#f8dede"},
    "dark": {1: "#1c3050", 2: "#43350d", 3: "#45231a", 4: "#471919"},
}

VIOLATION_LABELS = {
    "schema_violation": "нарушение схемы",
    "value_violation": "нарушение доменного правила",
    "statistical_anomaly": "статистическая аномалия",
    "distribution_drift": "дрейф распределения",
    "metric_threshold": "выход метрики за порог",
}


def theme_type() -> str:
    """Активная тема Streamlit ("light" | "dark")."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:  # вне рантайма (тесты, скрипты)
        return "light"


def pal() -> dict:
    return PALETTES[theme_type()]


def violation_color(vtype: str) -> str:
    return VIOLATION_COLORS[theme_type()].get(vtype, pal()["blue"])


def severity_bg(level: int) -> str:
    return SEVERITY_BG[theme_type()].get(level, pal()["panel"])


def _rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


# ── подключение к хранилищу ──────────────────────────────────────────

@st.cache_resource
def get_store(url: str) -> MetadataStore:
    """Хранилище метаданных, кэшируется на процесс по URL подключения."""
    return MetadataStore(url)


def store() -> MetadataStore:
    return st.session_state["store"]


# ── оформление графиков ──────────────────────────────────────────────

def style_fig(fig: go.Figure, *, title: str | None = None,
              x_title: str | None = None, y_title: str | None = None,
              unified_hover: bool = False, height: int = 320) -> go.Figure:
    """Единое оформление графиков: тонкие оси, приглушённая сетка,
    цвета берутся из активной темы."""
    p = pal()
    fig.update_layout(
        font=dict(family='system-ui, "Segoe UI", sans-serif',
                  color=p["ink2"], size=13),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=48, t=48 if title else 16, b=8),
        showlegend=False, height=height,
        hovermode="x unified" if unified_hover else "closest",
        hoverlabel=dict(bgcolor=p["card"], bordercolor=p["grid"],
                        font=dict(color=p["ink"], size=13)),
        barcornerradius=4, bargap=0.35,
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0, xanchor="left",
                                     font=dict(size=15, color=p["ink"])))
    common_axis = dict(gridcolor=p["grid"], linecolor=p["axis"],
                       zeroline=False,
                       tickfont=dict(color=p["muted"], size=12),
                       title_font=dict(color=p["muted"], size=12))
    fig.update_xaxes(title_text=x_title, **common_axis)
    fig.update_yaxes(title_text=y_title, **common_axis)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch",
                    config={"displayModeBar": False})


def history_fig(hist: list[tuple[float, float]], title: str, color: str,
                *, threshold: float | None = None,
                threshold_label: str | None = None,
                fill_to_zero: bool = False) -> go.Figure:
    """История метрики по запускам: ось X — номер запуска, время запуска
    в подсказке. `threshold` рисует контрольную линию с подписью;
    `fill_to_zero` добавляет заливку до нуля (для метрик с нулевой базой)."""
    p = pal()
    values = [v for _, v in hist]
    runs = list(range(1, len(hist) + 1))
    times = [pd.to_datetime(ts, unit="s").strftime("%d.%m.%Y %H:%M:%S")
             for ts, _ in hist]
    fig = go.Figure(go.Scatter(
        x=runs, y=values, mode="lines+markers",
        line=dict(color=color, width=2, shape="spline", smoothing=0.6),
        marker=dict(size=9, color=color,
                    line=dict(width=2, color=p["surface"])),
        fill="tozeroy" if fill_to_zero else None,
        fillcolor=_rgba(color, 0.10) if fill_to_zero else None,
        customdata=times,
        hovertemplate="запуск %{x} (%{customdata}): %{y:.4f}"
                      "<extra></extra>"))
    style_fig(fig, title=title, x_title="№ запуска", height=300)
    fig.update_xaxes(dtick=1)
    if threshold is not None:
        fig.add_hline(
            y=threshold, line=dict(color=SEVERITY_COLORS[4], width=1,
                                   dash="dash"),
            annotation_text=threshold_label or f"порог {threshold}",
            annotation_position="bottom right",
            annotation_font=dict(color=p["muted"], size=12))
        lo = min(values + [threshold])
        hi = max(values + [threshold])
        pad = max((hi - lo) * 0.25, 0.002)
        fig.update_yaxes(range=[lo - pad, hi + pad])
    return fig


# ── карточки KPI, баннер, чипы ───────────────────────────────────────

def inject_css() -> None:
    """Глобальные стили карточек, баннера и чипов под активную тему."""
    p = pal()
    st.markdown(f"""<style>
      .dq-card {{
        background: {p["card"]}; border: 1px solid {p["border"]};
        border-radius: 12px; padding: 14px 16px 12px 16px;
        display: flex; flex-direction: column; gap: 2px; height: 100%;
      }}
      .dq-card-label {{ font-size: 0.82rem; color: {p["ink2"]}; }}
      .dq-card-value {{ font-size: 1.9rem; font-weight: 600;
                        color: {p["ink"]}; line-height: 1.15; }}
      .dq-card-delta {{ font-size: 0.82rem; font-weight: 600; }}
      .dq-card-spark {{ margin-top: 6px; }}
      .dq-banner {{
        border-radius: 12px; padding: 14px 18px; margin: 2px 0 6px 0;
        display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap;
      }}
      .dq-banner-title {{ font-size: 1.12rem; font-weight: 700; }}
      .dq-banner-sub {{ font-size: 0.85rem; opacity: 0.85; }}
      .dq-chip {{
        display: inline-block; border-radius: 6px; padding: 1px 8px;
        font-size: 0.76rem; font-weight: 600; color: {p["ink"]};
        white-space: nowrap;
      }}
    </style>""", unsafe_allow_html=True)


def spark_svg(values: list[float], color: str,
              width: int = 150, height: int = 34) -> str:
    """Мини-спарклайн (SVG): линия истории, точка — текущий запуск."""
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    pad = 4
    xs = [pad + i * (width - 2 * pad) / (len(values) - 1)
          for i in range(len(values))]
    ys = [height - pad - (v - lo) / span * (height - 2 * pad)
          for v in values]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return (f'<svg class="dq-card-spark" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            f'<polyline points="{pts}" fill="none" stroke="{color}" '
            f'stroke-width="2" stroke-opacity="0.55" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
            f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3.5" '
            f'fill="{color}"/></svg>')


def stat_card(label: str, value: str, *, delta: float | None = None,
              delta_fmt: str = "{:+.4f}", up_is_good: bool = True,
              trend: list[float] | None = None,
              trend_color: str | None = None) -> None:
    """Карточка KPI: подпись, значение, дельта к предыдущему запуску
    и спарклайн истории."""
    p = pal()
    delta_html = ""
    if delta is not None:
        good = (delta >= 0) == up_is_good
        col = p["delta_good"] if good else p["delta_bad"]
        arrow = "▲" if delta >= 0 else "▼"
        delta_html = (f'<div class="dq-card-delta" style="color:{col}">'
                      f'{arrow} {delta_fmt.format(delta)}</div>')
    spark = spark_svg(trend, trend_color or p["blue"]) if trend else ""
    st.markdown(
        f'<div class="dq-card">'
        f'<div class="dq-card-label">{html.escape(label)}</div>'
        f'<div class="dq-card-value">{html.escape(value)}</div>'
        f'{delta_html}{spark}</div>', unsafe_allow_html=True)


def status_banner(title: str, subtitle: str, tone: str) -> None:
    p = pal()
    bg, ink = {
        "ok": (p["ok_bg"], p["ok_ink"]),
        "fail": (p["fail_bg"], p["fail_ink"]),
        "warn": (severity_bg(2), p["ink"]),
        "neutral": (p["panel"], p["ink"]),
    }[tone]
    st.markdown(
        f'<div class="dq-banner" style="background:{bg};color:{ink}">'
        f'<span class="dq-banner-title">{html.escape(title)}</span>'
        f'<span class="dq-banner-sub">{html.escape(subtitle)}</span></div>',
        unsafe_allow_html=True)


def gate_banner(ok: bool, validity: float) -> None:
    title = "Валидность выше порога" if ok else "Валидность ниже порога"
    summary = f"{validity:.4f} · Контрольный порог {VALIDITY_THRESHOLD}"
    status_banner(title, summary, "ok" if ok else "fail")


def chip(text: str, bg: str) -> str:
    """HTML-чип (используется в сводке правил и карточках разметки)."""
    return f'<span class="dq-chip" style="background:{bg}">{html.escape(text)}</span>'


def page_header(title: str, subtitle: str | None = None) -> None:
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def dataset_picker(dsets: list[str]) -> str:
    c, _ = st.columns([1, 2])
    return c.selectbox("Набор данных", dsets)


# ── выборки ──────────────────────────────────────────────────────────

def datasets() -> list[str]:
    with Session(store().engine) as s:
        return sorted(r[0] for r in s.query(MetricRow.dataset).distinct())


def latest_metric(ds: str, metric: str) -> tuple[float | None, float | None]:
    """Последнее значение метрики и приращение к предыдущему запуску."""
    hist = store().metric_history(ds, metric)
    if not hist:
        return None, None
    delta = hist[-1][1] - hist[-2][1] if len(hist) > 1 else None
    return hist[-1][1], delta


def metric_by_column(ds: str, metric: str) -> pd.DataFrame:
    """Значения метрики по столбцам за последний запуск."""
    with Session(store().engine) as s:
        latest = s.query(func.max(MetricRow.ts)).filter_by(
            dataset=ds, metric="n_records").scalar()
        query = s.query(MetricRow).filter_by(dataset=ds, metric=metric)
        if latest is not None:
            query = query.filter(MetricRow.ts == latest)
        df = pd.read_sql(query.statement, s.connection())
    if df.empty:
        return df
    return df[df["ts"] == df["ts"].max()]


def verdicts_df(limit: int = 500) -> pd.DataFrame:
    with Session(store().engine) as s:
        return pd.read_sql(s.query(VerdictRow).order_by(
            VerdictRow.ts.desc()).limit(limit).statement, store().engine)


def verdict_counts(ds: str, by) -> dict:
    """Число вердиктов набора данных, сгруппированное по столбцу `by`."""
    with Session(store().engine) as s:
        return dict(s.query(by, func.count()).filter(
            VerdictRow.dataset == ds).group_by(by).all())
