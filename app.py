"""EDDIE · Streamlit entry point.

    streamlit run app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))  # allow running without `pip install -e .`

import streamlit as st  # noqa: E402

from eddie import tracking  # noqa: E402
from eddie.config import LLM_MODEL  # noqa: E402
from eddie.ui import common as C  # noqa: E402
from eddie.ui import pages_data as D  # noqa: E402
from eddie.ui import pages_model as M  # noqa: E402

st.set_page_config(page_title="EDDIE", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")
st.markdown(C.APP_CSS, unsafe_allow_html=True)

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
    st.link_button("📚 Guía y documentación", os.environ.get("EDDIE_SITE_URL", "https://aaacmsg.github.io/eddie/"),
                   width="stretch")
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
    from eddie.config import MULTIAGENT

    st.toggle("🤝 Modo multiagente", value=MULTIAGENT, key="multiagent",
              help="Un supervisor reparte cada mensaje entre agentes especialistas (Datos, Features, Modelado, "
                   "Explicador) y un revisor comprueba que las cifras salen de los resultados.")
    models = C.cached_models() or [LLM_MODEL]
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
