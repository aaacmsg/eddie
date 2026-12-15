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

SEVERITY_COLOR = {"crítico": "#ff6b55", "alto": "#ff9c42", "medio": "#e8c547", "bajo": "#a8998a"}

# ---- look & feel: dark walnut + bold green (palette validated for color-vision deficiency) ----
CATEGORICAL = ["#3fa63a", "#4d8fe0", "#d48a1c", "#26a69a", "#e0604a", "#9a78e0", "#9c9a1c", "#d0609e"]
SEQ = [[0, "#3a2e22"], [0.25, "#2f6128"], [0.5, "#408f33"], [0.75, "#62bb4a"], [1, "#c8ecb3"]]
DIV = [[0, "#d9603a"], [0.25, "#c99a7f"], [0.5, "#6e5d4e"], [0.75, "#4aa596"], [1, "#4fd8c3"]]
PLOT_TEMPLATE = "eddie_dark"


def _register_template() -> None:
    import plotly.graph_objects as go
    import plotly.io as pio

    axis = dict(gridcolor="rgba(246,241,234,0.08)", zerolinecolor="rgba(246,241,234,0.18)",
                linecolor="rgba(246,241,234,0.18)", tickcolor="rgba(246,241,234,0.25)")
    pio.templates[PLOT_TEMPLATE] = go.layout.Template(layout=dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=CATEGORICAL,
        font=dict(color="#efe6da", family="Segoe UI, Inter, system-ui, sans-serif"),
        title=dict(font=dict(size=15, color="#f6f1ea")), xaxis=axis, yaxis=axis,
        colorscale=dict(sequential=SEQ, diverging=DIV, sequentialminus=SEQ),
        hoverlabel=dict(bgcolor="#1d140d", bordercolor="#4cbb3f", font=dict(color="#f6f1ea")),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        transition=dict(duration=350, easing="cubic-in-out")))
    pio.templates.default = PLOT_TEMPLATE


_register_template()

APP_CSS = """<style>
:root {--eddie-green:#4cbb3f; --eddie-green-2:#7ed36a; --eddie-wood:#3a2a1e; --eddie-wood-2:#4d3a2a;}
.block-container {padding-top: 3.2rem; padding-bottom: 2rem;}
@keyframes eddieIn {from {opacity:0; transform: translateY(10px);} to {opacity:1; transform:none;}}
@keyframes eddiePulse {0%,100% {box-shadow:0 0 0 0 rgba(76,187,63,.0);} 50% {box-shadow:0 0 0 6px rgba(76,187,63,.18);}}
@keyframes eddieShimmer {from {background-position: -400px 0;} to {background-position: 400px 0;}}
/* content glides in on every render */
.main .block-container > div [data-testid="stVerticalBlock"] > div {animation: eddieIn .38s ease-out both;}
h1 {font-weight: 700 !important; letter-spacing: -.5px;}
h1::after {content: ""; display: block; width: 64px; height: 4px; margin-top: .35rem; border-radius: 4px;
  background: linear-gradient(90deg, #4cbb3f, #7ed36a); animation: eddieGrow .6s ease-out both;}
@keyframes eddieGrow {from {width: 0;} to {width: 64px;}}
h2, h3 {letter-spacing: -.2px;}
/* metric tiles */
[data-testid="stMetric"] {background: linear-gradient(160deg, #3a2a1e 0%, #2f2218 100%);
  border: 1px solid #4d3a2a; border-left: 4px solid var(--eddie-green); border-radius: .8rem;
  padding: .55rem .65rem; transition: transform .18s ease, box-shadow .18s ease, border-color .18s;}
[data-testid="stMetric"]:hover {transform: translateY(-3px); border-color: var(--eddie-green);
  box-shadow: 0 8px 22px rgba(0,0,0,.35), 0 0 0 1px rgba(76,187,63,.25);}
[data-testid="stMetricValue"] {font-size: 1.12rem; color: #ffffff;}
[data-testid="stMetricValue"] > div {overflow: visible !important; text-overflow: clip !important;}
[data-testid="stMetricLabel"] p {font-size: .8rem; opacity: .85;}
/* cards / bordered containers */
div[data-testid="stVerticalBlockBorderWrapper"] {transition: transform .2s ease, box-shadow .2s ease, border-color .2s;}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {box-shadow: 0 10px 26px rgba(0,0,0,.35); border-color: #5f4a36;}
/* buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  font-weight: 600; transition: transform .12s ease, box-shadow .2s ease, background .2s ease, border-color .2s;}
.stButton > button:hover, .stDownloadButton > button:hover {transform: translateY(-1px);
  border-color: var(--eddie-green); box-shadow: 0 4px 14px rgba(76,187,63,.25);}
.stButton > button:active {transform: translateY(1px) scale(.98);}
.stButton > button[kind="primary"] {background: linear-gradient(135deg, #4cbb3f, #2f8f2a); border: none; color: #fff;
  box-shadow: 0 4px 14px rgba(76,187,63,.30);}
.stButton > button[kind="primary"]:hover {background: linear-gradient(135deg, #5fd051, #359c2f);
  box-shadow: 0 6px 20px rgba(76,187,63,.45);}
/* section switcher (segmented control) and tabs */
[data-testid="stButtonGroup"] button {transition: all .18s ease;}
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[kind*="Active"] {
  background: var(--eddie-green) !important; color: #fff !important; border-color: var(--eddie-green) !important;
  box-shadow: 0 3px 12px rgba(76,187,63,.35);}
[data-testid="stButtonGroup"] button:hover {border-color: var(--eddie-green-2);}
.stTabs [data-baseweb="tab-highlight"] {background: var(--eddie-green); height: 3px; transition: all .3s ease;}
.stTabs [data-baseweb="tab"] {transition: color .15s ease;}
.stTabs [data-baseweb="tab"]:hover {color: var(--eddie-green-2);}
/* sidebar navigation */
section[data-testid="stSidebar"] {border-right: 1px solid #3a2a1e;}
[data-testid="stSidebarNavLink"], section[data-testid="stSidebar"] a[data-testid] {transition: background .15s ease, padding-left .18s ease;}
section[data-testid="stSidebar"] a:hover {padding-left: 1.0rem; background: rgba(76,187,63,.10);}
section[data-testid="stSidebar"] a[aria-current="page"] {background: rgba(76,187,63,.18) !important;
  box-shadow: inset 3px 0 0 var(--eddie-green);}
/* chat */
div[data-testid="stChatMessage"] {background: #33251a; border: 1px solid #4d3a2a; border-radius: .9rem;
  animation: eddieIn .3s ease-out both;}
[data-testid="stChatInput"] textarea:focus {box-shadow: none;}
[data-testid="stChatInput"]:focus-within {animation: eddiePulse 1.6s ease-in-out infinite; border-radius: .9rem;}
/* loading: shimmer on spinners and skeletons */
[data-testid="stSpinner"] > div {color: var(--eddie-green-2);}
[data-testid="stSkeleton"] {background: linear-gradient(90deg, #33251a 0%, #47362a 50%, #33251a 100%) !important;
  background-size: 800px 100% !important; animation: eddieShimmer 1.2s linear infinite;}
/* toasts, expanders, dataframes */
[data-testid="stToast"] {border-left: 4px solid var(--eddie-green); animation: eddieIn .25s ease-out both;}
[data-testid="stExpander"] details {transition: border-color .2s ease;}
[data-testid="stExpander"] details:hover {border-color: #5f4a36;}
[data-testid="stExpander"] summary:hover {color: var(--eddie-green-2);}
.stPlotlyChart {animation: eddieIn .45s ease-out both;}
::-webkit-scrollbar {width: 10px; height: 10px;}
::-webkit-scrollbar-thumb {background: #4d3a2a; border-radius: 8px;}
::-webkit-scrollbar-thumb:hover {background: #2f8f2a;}
@media (prefers-reduced-motion: reduce) {* {animation: none !important; transition: none !important;}}
</style>"""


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
    color = SEVERITY_COLOR.get(sev, "#a8998a")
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
        fig = px.imshow(c["matrix"], x=c["columns"], y=c["columns"], color_continuous_scale=DIV,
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


@st.cache_data(ttl=60, show_spinner=False)
def cached_models() -> list[str]:
    from eddie.llm.orchestrator import list_models

    return list_models()


@st.cache_data(show_spinner=False, max_entries=16)
def cached_feature_suggestions(key: str, pid: str) -> list[dict]:
    from eddie.agents import features

    p = Project.load(pid)
    return features.suggest(p.data(), p.target, p.task, p.feature_steps, time_column=p.time_column)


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
@st.fragment
def chat_panel(p: Project) -> None:
    """A fragment: chatting reruns only this panel; the page reruns only if the assistant changed the project."""
    from eddie.llm.orchestrator import Orchestrator

    p = Project.load(p.id)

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
        st.rerun(scope="fragment")
    box = st.container(height=520)
    with box:
        if not history:
            st.caption("Pregunta lo que quieras sobre tus datos o pídeme acciones: *“¿qué variables explican "
                       "el abandono?”*, *“grafica age por churned”*, *“elimina customer_id”*, *“entrena los modelos”*.")
        for i, m in enumerate(history):
            with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🤖"):
                if m.get("agents"):
                    st.caption(agents_label(m["agents"], m.get("review")))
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
                    if ev["status"] == "agent":  # supervisor hands the message to a specialist
                        step = f" ({ev['index'] + 1}/{ev['total']})" if ev["total"] > 1 else ""
                        status.update(label=f"{ev['icon']} Agente {ev['title']} trabajando{step}…")
                        status.write(f"🤝 Supervisor → {ev['icon']} **{ev['title']}**")
                    elif ev["status"] == "running":
                        status.update(label=f"Ejecutando `{ev['tool']}`…")
                        status.write(f"🔧 `{ev['tool']}` {json.dumps(ev['args'], ensure_ascii=False)[:200]}")
                    elif ev["status"] == "done":  # show panels/charts now; the summary keeps streaming below
                        n_done[0] += 1
                        status.update(label="Redactando la respuesta…")
                        with shown:
                            _render_event(p, ev, f"live_{len(history)}_{n_done[0]}")

                decisions = "auto" if st.session_state.get("jev_on", True) else "off"
                if multiagent_on():
                    from eddie.llm.supervisor import Supervisor

                    orch = Supervisor(p, model=llm_model(), decisions=decisions)
                else:
                    orch = Orchestrator(p, model=llm_model(), decisions=decisions)
                res = orch.chat([{"role": m["role"], "content": m["content"]} for m in history], on_event,
                                on_text=lambda t: live.markdown(t + " ▌"))
                status.update(label=f"Listo · {len(res.events)} herramientas", state="complete")
        reply = res.reply or (f"⚠️ Error del LLM: {res.error}" if res.error else "(sin respuesta)")
        history.append({"role": "assistant", "content": reply, "events": res.events, "route": res.route,
                        "agents": res.agents, "review": res.review})
        save_chat(p, history)
        changed = any(tools.REGISTRY[e["tool"]].mutates for e in res.events if e["tool"] in tools.REGISTRY)
        st.rerun(scope="app" if changed else "fragment")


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


def multiagent_on() -> bool:
    from eddie.config import MULTIAGENT

    return bool(st.session_state.get("multiagent", MULTIAGENT))


_VIA = {"regla": "regla", "jev": "Jev", "paso": "paso actual"}


def agents_label(agents: list[dict], review: dict | None = None) -> str:
    """'🤝 📊 Datos → 🤖 Modelado · regla · ✔ revisado (3 cifras)'."""
    chain = " → ".join(f"{a['icon']} {a['title']}" for a in agents)
    via = _VIA.get(agents[0].get("via"), agents[0].get("via") or "") if agents else ""
    out = f"🤝 {chain}" + (f" · {via}" if via else "")
    if review:
        if review.get("corrected"):
            out += f" · ✏️ revisor corrigió {', '.join(review.get('original_unsupported', []))}"
        elif review.get("unsupported"):
            out += " · ⚠️ cifras sin verificar"
        elif review.get("checked"):
            out += f" · ✔ revisado ({review['checked']} cifras)"
    return out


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
