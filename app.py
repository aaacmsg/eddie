"""EDDIE · Streamlit entry point.

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))  # allow running without `pip install -e .`

import streamlit as st  # noqa: E402

from eddie import tracking  # noqa: E402
from eddie.config import LLM_MODEL  # noqa: E402
from eddie.llm.orchestrator import list_models  # noqa: E402
from eddie.ui import common as C  # noqa: E402
from eddie.ui import pages_data as D  # noqa: E402
from eddie.ui import pages_model as M  # noqa: E402

st.set_page_config(page_title="EDDIE", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")
GRASS = "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='60' height='16' viewBox='0 0 60 16'><path d='M0 16 L4 3 L6 16 Z' fill='%234e8a33'/><path d='M5 16 L11 0 L12 16 Z' fill='%233a7228'/><path d='M11 16 L14 6 L17 16 Z' fill='%2368a143'/><path d='M17 16 L22 2 L23 16 Z' fill='%23295a1f'/><path d='M22 16 L27 7 L29 16 Z' fill='%234e8a33'/><path d='M28 16 L33 1 L34 16 Z' fill='%233a7228'/><path d='M34 16 L37 5 L40 16 Z' fill='%2386b75c'/><path d='M39 16 L45 0 L46 16 Z' fill='%23295a1f'/><path d='M45 16 L49 6 L52 16 Z' fill='%2368a143'/><path d='M51 16 L56 2 L57 16 Z' fill='%233a7228'/><path d='M56 16 L59 8 L60 16 Z' fill='%234e8a33'/></svg>"
# Woody / grassy look: colors and chart palette live in .streamlit/config.toml; this adds textures.
st.markdown("""<style>
.block-container {padding-top: 3.2rem; padding-bottom: 2rem;}
[data-testid="stMetricValue"] {font-size: 1.4rem; color: #2f5a26;}
h1, h2, h3 {color: #2f4a22 !important; letter-spacing: .2px;}
/* oak sidebar: soft wood grain over a warm gradient */
section[data-testid="stSidebar"] {
  background-image:
    repeating-linear-gradient(94deg, rgba(110,70,35,.07) 0 2px, transparent 2px 9px,
                              rgba(90,55,25,.05) 9px 11px, transparent 11px 24px),
    linear-gradient(180deg, #dcc6a1 0%, #d2b68a 100%) !important;
  box-shadow: inset -6px 0 10px -6px rgba(70,45,20,.35);
}
/* grass strip under the top bar */
header[data-testid="stHeader"] {background: #f8f3e6;}
header[data-testid="stHeader"]::after {
  content: ""; position: absolute; left: 0; right: 0; bottom: -14px; height: 16px; pointer-events: none;
  background: url("GRASS") repeat-x; background-size: 60px 16px; opacity: .9;
}
/* cards: parchment with a soft wooden edge */
div[data-testid="stVerticalBlockBorderWrapper"] {background: #fffaf0; box-shadow: 0 1px 3px rgba(90,60,30,.10);}
div[data-testid="stChatMessage"] {background: #fbf6ea; border-radius: .6rem;}
.stButton > button[kind="secondary"] {background: #fbf6ea; border-color: #c9b08a;}
</style>""".replace("GRASS", GRASS), unsafe_allow_html=True)

STEPS = [
    ("ingesta", "1 · Ingesta", "📥", D.page_ingesta),
    ("objetivo", "2 · Objetivo", "🎯", D.page_objetivo),
    ("eda", "3 · EDA", "🔎", D.page_eda),
    ("insights", "4 · Insights", "💡", D.page_insights),
    ("features", "5 · Features", "🛠️", D.page_features),
    ("estrategia", "6 · Estrategia", "🧭", M.page_estrategia),
    ("entrenamiento", "7 · Entrenamiento", "🏋️", M.page_entrenamiento),
    ("explicabilidad", "8 · Explicabilidad", "🔬", M.page_explicabilidad),
    ("exportar", "9 · Exportar", "📦", M.page_exportar),
]

pages = {}
for key, title, icon, fn in STEPS:
    pages[key] = st.Page(C.with_assistant(fn), title=title, icon=icon, url_path=key, default=(key == "ingesta"))
pages["bitacora"] = st.Page(C.with_assistant(M.page_bitacora), title="Bitácora de decisiones", icon="📜",
                            url_path="bitacora")
st.session_state["pages"] = pages

with st.sidebar:
    st.markdown("## 🌿 EDDIE")
    st.caption("Exploratory Data Analysis & Intelligence Engine")
    p = C.current_project()
    if p:
        st.markdown(f"**Proyecto:** {p.name}  \n**Objetivo:** {p.target or '—'} · {p.task or '—'}")
        if p.best_run_id:
            r = tracking.get_run(p.best_run_id)
            if r:
                st.markdown(f"**Mejor modelo:** {r['model_name']}  \n{r['primary_metric']} = {r['holdout_score']}")

nav = st.navigation({"Flujo": [pages[k] for k, *_ in STEPS], "Trazabilidad": [pages["bitacora"]]})

with st.sidebar:
    st.divider()
    st.toggle("💬 Asistente IA", value=True, key="assistant_on")
    models = list_models() or [LLM_MODEL]
    if LLM_MODEL not in models:
        models = [LLM_MODEL] + models
    st.selectbox("Modelo local (Ollama)", models, index=models.index(st.session_state.get("llm_model", LLM_MODEL))
                 if st.session_state.get("llm_model", LLM_MODEL) in models else 0, key="llm_model")
    ok, msg = C.llm_ready()
    st.caption(("🟢 " if ok else "🔴 ") + msg)
    if ok and st.session_state.get("assistant_on", True):
        C.warm_up(C.llm_model())
    from eddie.llm.decide import jev_key

    has_jev = bool(jev_key())
    st.toggle("🧭 Enrutar con Jev (TypeSafe)", value=has_jev, key="jev_on", disabled=not has_jev,
              help="Jev decide qué herramienta usa el asistente (~1 s). Envía a TypeSafe solo tu mensaje, "
                   "el paso y los nombres de columnas; nunca filas de datos. Requiere TYPESAFE_API_KEY.")
    if not has_jev:
        st.caption("⚪ Jev sin clave (define TYPESAFE_API_KEY)")
    if has_jev and st.session_state.get("jev_on"):
        st.caption("Datos y modelos en local; el enrutado del chat consulta a Jev.")
    else:
        st.caption("Todo corre en local: los datos no salen de tu equipo.")

page_fns = {key: C.with_assistant(fn) for key, _t, _i, fn in STEPS}
page_fns["bitacora"] = C.with_assistant(M.page_bitacora)
forced = st.session_state.get("_eddie_page")  # test hook (streamlit AppTest cannot switch function pages)
if forced in page_fns:
    page_fns[forced]()
else:
    nav.run()
