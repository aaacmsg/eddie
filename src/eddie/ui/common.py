"""Shared Streamlit helpers: session project, cached agent calls, charts, chat panel."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from eddie import tools
from eddie.agents import insights as insights_agent
from eddie.agents import outliers, quality, stats
from eddie.config import LLM_MODEL
from eddie.project import Project

SEVERITY_COLOR = {"crítico": "#c0392b", "alto": "#e67e22", "medio": "#d4ac0d", "bajo": "#7f8c8d"}
PLOT_TEMPLATE = "plotly_white"


# ------------------------------------------------------------------ project in session
def current_project() -> Project | None:
    pid = st.session_state.get("project_id")
    if not pid:
        return None
    try:
        return Project.load(pid)
    except FileNotFoundError:
        st.session_state.pop("project_id", None)
        return None


def open_project(pid: str) -> None:
    st.session_state["project_id"] = pid


def require_project(step: str) -> Project:
    p = current_project()
    if p is None:
        st.info("Primero carga un dataset o abre un proyecto en **1 · Ingesta**.")
        st.stop()
    p.set_step(step)
    return p


def require_target(p: Project) -> None:
    if not p.task:
        st.warning("Define la variable objetivo y el tipo de problema en **2 · Objetivo**.")
        st.stop()


def state_key(p: Project) -> str:
    """Changes whenever the modeling dataset changes (for caching)."""
    return json.dumps([p.id, p.raw_path.stat().st_mtime, p.feature_steps, p.target, p.task], default=str)


# ------------------------------------------------------------------ cached agent calls
@st.cache_data(show_spinner=False, max_entries=16)
def cached_quality(key: str, pid: str) -> dict:
    return quality.dataset_quality(Project.load(pid).data())


@st.cache_data(show_spinner=False, max_entries=16)
def cached_insights(key: str, pid: str) -> list[dict]:
    p = Project.load(pid)
    return insights_agent.generate(p.data(), p.target, p.task)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_describe(key: str, pid: str) -> dict:
    return stats.describe(Project.load(pid).data())


@st.cache_data(show_spinner=False, max_entries=16)
def cached_corr(key: str, pid: str, method: str) -> dict:
    return stats.correlations(Project.load(pid).data(), method=method)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_outliers(key: str, pid: str) -> tuple[list, dict]:
    p = Project.load(pid)
    df = p.data()
    return outliers.univariate(df), outliers.isolation_forest(df, exclude=[p.target] if p.target else None)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_assoc(key: str, pid: str) -> list[dict]:
    p = Project.load(pid)
    return stats.target_association(p.data(), p.target, p.task) if p.target else []


@st.cache_data(show_spinner=False, max_entries=8)
def cached_recommend(key: str, pid: str, time_column: str | None) -> dict:
    from eddie.agents import recommend

    p = Project.load(pid)
    return recommend.recommend(p.data(), p.target, p.task, time_column)


# ------------------------------------------------------------------ UI bits
def kpi_row(items: list[tuple[str, object, str | None]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, help_) in zip(cols, items):
        col.metric(label, value, help=help_)


def severity_badge(sev: str, score: float) -> str:
    color = SEVERITY_COLOR.get(sev, "#7f8c8d")
    return (f"<span style='background:{color};color:white;padding:2px 8px;border-radius:10px;"
            f"font-size:0.75rem;font-weight:600'>{sev.upper()} · {score:.0f}</span>")


def to_pandas_sample(df: pl.DataFrame, n: int = 20000) -> pd.DataFrame:
    if df.height > n:
        df = df.sample(n, seed=42)
    return df.to_pandas()


def render_chart(project: Project, spec: dict, key: str | None = None) -> None:
    """Render a chart spec produced by the make_chart tool."""
    df = project.data()
    kind, x, y, color = spec.get("kind"), spec.get("x"), spec.get("y"), spec.get("color")
    cols = [c for c in {x, y, color} if c]
    pdf = to_pandas_sample(df.select(cols)) if cols else None
    if color and pdf is not None:
        pdf[color] = pdf[color].astype(str)
    if kind == "histogram":
        fig = px.histogram(pdf, x=x, color=color, marginal="box", barmode="overlay", opacity=0.75)
    elif kind == "box":
        fig = px.box(pdf, x=color if (color and not y) else x if y else None, y=y or x, color=color)
    elif kind == "violin":
        fig = px.violin(pdf, x=color if not y else x, y=y or x, color=color, box=True)
    elif kind == "scatter":
        fig = px.scatter(pdf, x=x, y=y, color=color, opacity=0.6)
    elif kind == "line":
        fig = px.line(pdf.sort_values(x), x=x, y=y, color=color)
    elif kind == "bar":
        vc = pdf.groupby([c for c in [x, color] if c], dropna=False).size().reset_index(name="n")
        fig = px.bar(vc, x=x, y="n", color=color, barmode="group")
    elif kind == "heatmap":
        c = stats.correlations(df)
        fig = px.imshow(c["matrix"], x=c["columns"], y=c["columns"], color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, text_auto=".2f")
    else:
        st.caption(f"Tipo de gráfico no soportado: {kind}")
        return
    fig.update_layout(template=PLOT_TEMPLATE, height=380, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch", key=key)


def apply_action(p: Project, action: dict, rationale: str) -> None:
    """Apply an insight/diagnostic action (feature step or strategy change)."""
    if action["type"] == "feature_step":
        p.add_feature_step(action["step"], rationale, actor="user")
    elif action["type"] == "strategy":
        st_ = dict(p.strategy)
        st_.update(action["strategy"])
        p.set_strategy(st_, rationale, actor="user")


def llm_ready() -> tuple[bool, str]:
    from eddie.llm.orchestrator import available

    if "llm_status" not in st.session_state or st.session_state.get("llm_status_model") != llm_model():
        st.session_state["llm_status"] = available(llm_model())
        st.session_state["llm_status_model"] = llm_model()
    return st.session_state["llm_status"]


@st.cache_resource(show_spinner=False)
def warm_up(model: str) -> bool:
    """Load the model into Ollama's memory in the background, once per model per server process."""
    import threading

    from eddie.llm.orchestrator import warm_up as _warm

    threading.Thread(target=_warm, args=(model,), daemon=True).start()
    return True


def llm_model() -> str:
    return st.session_state.get("llm_model", LLM_MODEL)


def explain_button(p: Project, topic: str, payload, key: str, label: str = "✨ Explicar con IA") -> None:
    """Button that asks the local LLM to explain a deterministic result."""
    ok, msg = llm_ready()
    cache_key = f"explain::{p.id}::{key}"
    if st.button(label, key=f"btn_{key}", disabled=not ok, help=None if ok else msg):
        from eddie.llm.orchestrator import Orchestrator

        with st.container(border=True):
            st.markdown(f"**EDDIE ({llm_model()})**")
            live = st.empty()
            live.caption(f"{llm_model()} está analizando…")
            st.session_state[cache_key] = Orchestrator(p, model=llm_model()).explain(
                topic, payload, on_text=lambda t: live.markdown(t + " ▌"))
            live.markdown(st.session_state[cache_key])
        return
    if cache_key in st.session_state:
        with st.container(border=True):
            st.markdown(f"**EDDIE ({llm_model()})**")
            st.markdown(st.session_state[cache_key])


# ------------------------------------------------------------------ assistant chat
def chat_panel(p: Project) -> None:
    from eddie.llm.orchestrator import Orchestrator

    st.markdown("#### 💬 Asistente EDDIE")
    ok, msg = llm_ready()
    if not ok:
        st.warning(msg)
        st.caption("La app funciona sin LLM; el asistente necesita Ollama.")
        return
    hist_key = f"chat::{p.id}"
    if hist_key not in st.session_state:
        st.session_state[hist_key] = load_chat(p)
    history = st.session_state[hist_key]
    if history and st.button("🧹 Limpiar conversación", key=f"clear_chat_{p.id}"):
        history.clear()
        save_chat(p, history)
        st.rerun()
    box = st.container(height=520)
    with box:
        if not history:
            st.caption("Pregunta lo que quieras sobre tus datos o pídeme acciones: *“¿qué variables explican "
                       "el abandono?”*, *“grafica age por churned”*, *“elimina customer_id”*, *“entrena los modelos”*.")
        for i, m in enumerate(history):
            with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🤖"):
                if m.get("route"):
                    st.caption(route_label(m["route"]))
                for j, ev in enumerate(m.get("events", [])):
                    _render_event(p, ev, f"{i}_{j}")
                if m["content"]:
                    st.markdown(m["content"])
    prompt = st.chat_input("Escribe a EDDIE…", key=f"chat_input_{p.id}")
    if prompt:
        history.append({"role": "user", "content": prompt})
        with box:
            with st.chat_message("user", avatar="🧑"):
                st.markdown(prompt)
            with st.chat_message("assistant", avatar="🤖"):
                status = st.status("Pensando…", expanded=False)

                shown = st.container()
                live = st.empty()
                n_done = [0]

                def on_event(ev):
                    if ev["status"] == "running":
                        status.update(label=f"Ejecutando `{ev['tool']}`…")
                        status.write(f"🔧 `{ev['tool']}` {json.dumps(ev['args'], ensure_ascii=False)[:200]}")
                    elif ev["status"] == "done":  # show panels/charts now; the summary keeps streaming below
                        n_done[0] += 1
                        status.update(label="Redactando la respuesta…")
                        with shown:
                            _render_event(p, ev, f"live_{len(history)}_{n_done[0]}")

                orch = Orchestrator(p, model=llm_model(),
                                    decisions="auto" if st.session_state.get("jev_on", True) else "off")
                res = orch.chat([{"role": m["role"], "content": m["content"]} for m in history], on_event,
                                on_text=lambda t: live.markdown(t + " ▌"))
                status.update(label=f"Listo · {len(res.events)} herramientas", state="complete")
        reply = res.reply or (f"⚠️ Error del LLM: {res.error}" if res.error else "(sin respuesta)")
        history.append({"role": "assistant", "content": reply, "events": res.events, "route": res.route})
        save_chat(p, history)
        st.rerun()


def jev_on() -> bool:
    """Jev advice is shown when a key is configured and the sidebar toggle is on."""
    from eddie.llm.decide import jev_key

    return bool(st.session_state.get("jev_on", True)) and bool(jev_key())


def jev_advice(fn, *args):
    """Call an eddie.llm.advisor function; None (with a discreet note) if Jev is off or fails."""
    if not jev_on():
        return None
    try:
        with st.spinner("🧭 Consultando a Jev…"):
            return fn(*args)
    except Exception as exc:
        st.caption(f"🧭 Jev no disponible: {str(exc)[:120]}")
        return None


def route_label(r: dict) -> str:
    if r.get("error"):
        return f"🧭 Enrutador no disponible: {r['error'][:120]}"
    who = "Jev" if r.get("backend") == "jev" else r.get("model", "local")
    if r.get("tool") == "responder" and r.get("apply"):
        return f"🧭 {who} → respuesta directa, sin herramientas · confianza {r.get('confidence', 0):.2f} · {r.get('latency_ms', 0)} ms"
    used = "aplicada" if r.get("apply") else "solo sugerencia (confianza baja)"
    return (f"🧭 {who} → `{r.get('tool')}` · confianza {r.get('confidence', 0):.2f} · "
            f"{r.get('latency_ms', 0)} ms · {used}")


def load_chat(p: Project) -> list[dict]:
    f = p.dir / "chat.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
    except (OSError, ValueError):
        return []


def save_chat(p: Project, history: list[dict], keep: int = 100) -> None:
    """Persist the conversation (last `keep` messages) next to the project."""
    (p.dir / "chat.json").write_text(json.dumps(history[-keep:], ensure_ascii=False, default=str), encoding="utf-8")


def _render_event(p: Project, ev: dict, key: str) -> None:
    res = ev.get("result") or {}
    if isinstance(res, dict) and isinstance(res.get("analysis"), dict) and ev.get("tool") != "cleaning_plan":
        from eddie.ui import analysis_views as V

        a = res["analysis"]
        try:
            V.render_view(Project.load(p.id), a["kind"], a.get("params") or {}, f"chat_{key}")
        except Exception as exc:
            st.caption(f"(no se pudo dibujar el análisis: {exc})")
    elif isinstance(res, dict) and res.get("pinned"):
        st.caption(f"📌 Fijado en el tablero: **{res['pinned']}**")
    if isinstance(res, dict) and "chart" in res:
        render_chart(Project.load(p.id), res["chart"], key=f"chat_chart_{key}")
    elif isinstance(res, dict) and "data" in res and isinstance(res["data"], list):
        st.dataframe(pd.DataFrame(res["data"]), width="stretch", height=min(300, 40 + 35 * len(res["data"])))
    with st.expander(f"🔧 {ev['tool']}", expanded=False):
        st.json({"args": ev.get("args"), "result": res}, expanded=False)


def _step_board() -> None:
    """Panels pinned to this step (EDA shows its board in its own tab)."""
    p = current_project()
    if p is None or p.current_step == "eda" or not any(m["step"] == p.current_step for m in p.analyses):
        return
    from eddie.ui import analysis_views as V

    st.divider()
    st.subheader("📌 Análisis fijados en este paso")
    V.render_board(p, p.current_step, empty_hint=False)


def with_assistant(page_fn):
    """Lay out a page with the assistant panel on the right when enabled."""
    def runner():
        p = current_project()
        if st.session_state.get("assistant_on", True) and p is not None:
            main, side = st.columns([0.64, 0.36], gap="medium")
            with main:
                page_fn()
                _step_board()
            with side:
                chat_panel(current_project() or p)
        else:
            page_fn()
            _step_board()
    runner.__name__ = page_fn.__name__
    return runner


def tool_result(name: str, p: Project, **kwargs) -> dict:
    return tools.call(name, p, kwargs, actor="user")


def figure_bar_h(df: pd.DataFrame, x: str, y: str, title: str = "", color: str | None = None) -> go.Figure:
    fig = px.bar(df, x=x, y=y, orientation="h", title=title, color=color)
    fig.update_layout(template=PLOT_TEMPLATE, height=max(260, 26 * len(df) + 80), yaxis=dict(autorange="reversed"),
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig
