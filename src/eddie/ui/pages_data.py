"""Steps 1-5: ingestion, objective, EDA, insights, feature engineering."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import polars as pl
import streamlit as st

from eddie import ingest
from eddie.agents import features as feat_agent
from eddie.agents import stats, target
from eddie.agents.quality import column_kind
from eddie.project import Project
from eddie.runtime.features import (DATETIME_PARTS, OPS, ROLLING_NAMES, ROLLING_STATS, TIME_OPS, apply_steps,
                                    describe_step)
from eddie.ui import common as C

EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "data"


# =================================================================== 1. Ingesta
def page_ingesta():
    st.header("1 · Ingesta de datos")
    st.caption("Carga un archivo o conecta una base de datos. Los datos se quedan en tu equipo.")
    t_file, t_db, t_demo, t_proj = st.tabs(["📄 Archivo", "🗄️ Base de datos", "🧪 Ejemplos", "📁 Proyectos"])

    with t_file:
        up = st.file_uploader("CSV, TSV, Parquet, Excel o JSON",
                              type=["csv", "tsv", "txt", "parquet", "pq", "xlsx", "xls", "json", "ndjson"])
        if up is not None:
            try:
                df = _cached_file(up.getvalue(), up.name)
            except Exception as exc:
                st.error(f"No se pudo leer el archivo: {exc}")
                df = None
            if df is not None:
                st.success(f"{df.height:,} filas × {df.width} columnas")
                st.dataframe(df.head(50).to_pandas(), width="stretch", height=240)
                name = st.text_input("Nombre del proyecto", value=Path(up.name).stem, key="name_file")
                if st.button("Crear proyecto", type="primary", key="create_file"):
                    p = Project.create(name, df, {"type": "file", "name": up.name})
                    C.open_project(p.id)
                    st.rerun()

    with t_db:
        st.markdown("URL de SQLAlchemy, por ejemplo `sqlite:///ruta/base.db`, "
                    "`postgresql+psycopg://usuario:clave@host/db`, `mysql+pymysql://...`, `mssql+pyodbc://...`")
        url = st.text_input("URL de conexión", type="password", key="db_url")
        if st.button("Conectar", key="db_connect") and url:
            try:
                st.session_state["db_tables"] = ingest.list_tables(url)
            except Exception as exc:
                st.error(f"Error de conexión: {exc}")
        tables = st.session_state.get("db_tables")
        if tables is not None and url:
            mode = st.radio("Origen", ["Tabla", "Consulta SQL"], horizontal=True)
            table = query = None
            if mode == "Tabla":
                table = st.selectbox("Tabla", tables)
            else:
                query = st.text_area("Consulta (solo SELECT)", "SELECT * FROM ...")
            limit = st.number_input("Límite de filas (0 = todas)", min_value=0, value=0, step=10000)
            if st.button("Cargar", type="primary", key="db_load"):
                try:
                    df = ingest.load_sql(url, table, query, limit or None)
                    st.session_state["db_df"] = df
                    st.session_state["db_src"] = {"type": "sql", "url": ingest.redact_url(url), "table": table,
                                                  "query": query}
                except Exception as exc:
                    st.error(f"Error: {exc}")
            if "db_df" in st.session_state:
                df = st.session_state["db_df"]
                st.success(f"{df.height:,} filas × {df.width} columnas")
                st.dataframe(df.head(50).to_pandas(), width="stretch", height=240)
                name = st.text_input("Nombre del proyecto", value=(table or "consulta").replace(" (view)", ""))
                if st.button("Crear proyecto", type="primary", key="create_db"):
                    p = Project.create(name, df, st.session_state["db_src"])
                    st.session_state.pop("db_df")
                    C.open_project(p.id)
                    st.rerun()

    with t_demo:
        c1, c2, c3 = st.columns(3)
        with c1, st.container(border=True):
            st.markdown("**Abandono de clientes** (clasificación)\n\n3 000 clientes con nulos, fechas, IDs, texto, "
                        "outliers y una columna con *fuga de datos* escondida.")
            if st.button("Usar este ejemplo", key="demo_churn"):
                _create_demo("customer_churn.csv", "Abandono de clientes")
        with c2, st.container(border=True):
            st.markdown("**Precio de viviendas** (regresión)\n\n1 500 viviendas con área, habitaciones, barrio y "
                        "precio.")
            if st.button("Usar este ejemplo", key="demo_houses"):
                _create_demo("house_prices.csv", "Precio de viviendas")
        with c3, st.container(border=True):
            st.markdown("**Ventas de tiendas** (series de tiempo)\n\n4 tiendas × 2 años de ventas diarias con "
                        "estacionalidad, promociones y feriados.")
            if st.button("Usar este ejemplo", key="demo_sales"):
                _create_demo("store_sales.csv", "Ventas de tiendas")

    with t_proj:
        projects = Project.list_all()
        if not projects:
            st.caption("Aún no hay proyectos.")
        for pr in projects:
            c1, c2 = st.columns([0.8, 0.2])
            c1.markdown(f"**{pr['name']}** · `{pr['id']}` · objetivo: {pr['target'] or '—'} · "
                        f"{pr['task'] or '—'} · paso: {pr['current_step']}")
            if c2.button("Abrir", key=f"open_{pr['id']}"):
                C.open_project(pr["id"])
                st.rerun()

    p = C.current_project()
    if p is not None:
        p.set_step("ingesta")
        st.divider()
        st.subheader(f"Proyecto activo: {p.name}")
        q = C.cached_quality(C.state_key(p), p.id)
        C.kpi_row([("Filas", f"{q['rows']:,}", None), ("Columnas", q["columns"], None),
                   ("Calidad", f"{q['quality_score']}/100", "Heurística: penaliza nulos, constantes y duplicados"),
                   ("Nulos", f"{q['missing_pct']}%", None), ("Duplicados", q["duplicate_rows"], None)])
        prof = pd.DataFrame(q["column_profile"]).drop(columns=["top_values"])
        st.dataframe(prof, width="stretch", hide_index=True)
        st.page_link(st.session_state["pages"]["objetivo"], label="Siguiente: definir el objetivo →", icon="🎯")


@st.cache_data(show_spinner="Leyendo archivo…", max_entries=4)
def _cached_file(data: bytes, name: str) -> pl.DataFrame:
    return ingest.load_file(data, name)


DEMO_GOALS = {
    "customer_churn.csv": "Anticipar qué clientes van a cancelar el servicio para ofrecerles una campaña de retención",
    "house_prices.csv": "Estimar el precio de venta de una vivienda a partir de sus características",
    "store_sales.csv": "Pronosticar las ventas diarias de cada tienda para planificar inventario y personal",
}
DEMO_TIME = {"store_sales.csv": "date"}


def _create_demo(fname: str, name: str):
    df = ingest.load_file(EXAMPLES / fname)
    p = Project.create(name, df, {"type": "example", "name": fname})
    if fname in DEMO_GOALS:
        p.set_goal(DEMO_GOALS[fname], actor="eddie")
    if fname in DEMO_TIME:
        p.time_column = DEMO_TIME[fname]
        p.save()
    C.open_project(p.id)
    st.rerun()


# =================================================================== 2. Objetivo
def page_objetivo():
    p = C.require_project("objetivo")
    st.header("2 · Objetivo del proyecto")
    raw = p.raw()
    goal = st.text_area("¿Qué quieres lograr? (lenguaje natural)", value=p.goal,
                        placeholder="Ej.: anticipar qué clientes van a cancelar el servicio para ofrecerles retención")
    if goal != p.goal and st.button("Guardar objetivo"):
        p.set_goal(goal)
        st.rerun()

    st.subheader("Candidatas a variable objetivo")
    cands = target.suggest_targets(raw, goal or p.goal)
    cols = st.columns(min(3, max(1, len(cands))))
    for i, c in enumerate(cands[:3]):
        with cols[i], st.container(border=True):
            st.markdown(f"**{c['column']}** · {('clasificación' if c['task'] == 'classification' else 'regresión')}")
            st.progress(min(1.0, max(0.0, c["score"] / 120)), text=f"puntaje {c['score']}")
            for r in c["reasons"]:
                st.caption(f"• {r}")
    from eddie.llm import advisor

    pick = C.jev_advice(advisor.target_pick, p, goal or p.goal, cands)
    if pick:
        others = ", ".join(f"{k} {v:.0%}" for k, v in sorted(pick["probabilities"].items(), key=lambda kv: -kv[1])[1:3])
        st.info(f"🧭 **Jev** elige **{pick['column']}** como variable objetivo para tu objetivo de negocio "
                f"(probabilidad {pick['confidence']:.0%}" + (f"; siguientes: {others}" if others else "") + ").")
    elif not (goal or p.goal):
        st.caption("Escribe tu objetivo de negocio para que EDDIE (y Jev, si está activo) afine la sugerencia.")
    C.explain_button(p, "candidatas a variable objetivo", {"goal": goal, "candidates": cands}, "targets")

    st.subheader("Definir")
    options = ["(ninguna · clustering / segmentación)"] + raw.columns
    jev_default = pick["column"] if pick and pick["confidence"] >= 0.6 and pick["column"] in options else None
    default = options.index(p.target) if p.target in options else (
        options.index(jev_default) if jev_default else options.index(cands[0]["column"]) if cands else 0)
    tgt = st.selectbox("Variable objetivo", options, index=default)
    is_clu = tgt.startswith("(ninguna")
    tasks = ["classification", "regression", "clustering"]
    labels = {"classification": "Clasificación", "regression": "Regresión", "clustering": "Clustering"}
    inferred = "clustering" if is_clu else target.infer_task(raw[tgt])
    task = st.radio("Tipo de problema", tasks, index=tasks.index(p.task if (p.task and p.target == tgt) else inferred),
                    format_func=labels.get, horizontal=True, disabled=is_clu)
    if is_clu:
        task = "clustering"
    positive = None
    if task == "classification" and not is_clu:
        classes = sorted(raw[tgt].drop_nulls().cast(pl.String).unique().to_list())
        if len(classes) == 2:
            positive = st.selectbox("Clase positiva (la que interesa detectar)", classes,
                                    index=classes.index(str(p.positive_class)) if str(p.positive_class) in classes
                                    else len(classes) - 1)
        st.caption(f"Clases: {', '.join(classes[:20])}")
    dt_cols = [c for c in raw.columns if raw.schema[c].is_temporal()]
    tcol = st.selectbox("Columna temporal (si los datos tienen orden en el tiempo)", ["(ninguna)"] + dt_cols,
                        index=(["(ninguna)"] + dt_cols).index(p.time_column) if p.time_column in dt_cols else 0,
                        help="Si se define, la validación usará TimeSeriesSplit (entrenar con pasado, validar con futuro).")
    if st.button("Confirmar objetivo", type="primary"):
        p.time_column = None if tcol == "(ninguna)" else tcol
        why = f"Elegido por el usuario (sugerencia #1: {cands[0]['column'] if cands else '-'}"
        why += f"; Jev: {pick['column']} {pick['confidence']:.0%})" if pick else ")"
        p.set_target(None if is_clu else tgt, task, why,
                     positive_class=positive)
        st.success("Objetivo guardado.")
        st.rerun()

    if p.task and p.target:
        st.subheader(f"Distribución de '{p.target}'")
        ts = stats.target_summary(p.data(), p.target, p.task)
        if p.task == "classification":
            fig = px.bar(pd.DataFrame(ts["classes"]), x="class", y="count", text="pct")
            st.plotly_chart(fig.update_layout(template=C.PLOT_TEMPLATE, height=300), width="stretch")
            if ts["minority_pct"] < 20:
                st.warning(f"Clase minoritaria: {ts['minority_pct']}%. EDDIE ajustará métrica y validación.")
        else:
            C.render_chart(p, {"kind": "histogram", "x": p.target})
    if p.task:
        st.page_link(st.session_state["pages"]["eda"], label="Siguiente: análisis exploratorio →", icon="🔎")


# =================================================================== 3. EDA
def page_eda():
    p = C.require_project("eda")
    st.header("3 · Análisis exploratorio")
    key = C.state_key(p)
    df = p.data()
    q = C.cached_quality(key, p.id)
    C.kpi_row([("Filas", f"{q['rows']:,}", None), ("Columnas", q["columns"], None),
               ("Calidad", f"{q['quality_score']}/100", None), ("Nulos", f"{q['missing_pct']}%", None),
               ("Duplicados", f"{q['duplicate_pct']}%", None)])
    tabs = st.tabs(["Calidad", "Numéricas", "Categóricas", "Correlaciones", "Outliers", "Objetivo"])
    prof = pd.DataFrame(q["column_profile"])

    with tabs[0]:
        miss = prof[prof["null_pct"] > 0].sort_values("null_pct", ascending=False)
        if len(miss):
            st.plotly_chart(C.figure_bar_h(miss, "null_pct", "column", "% de nulos por columna"),
                            width="stretch")
        else:
            st.success("Sin valores nulos.")
        kinds = prof["kind"].value_counts().reset_index()
        st.plotly_chart(px.pie(kinds, names="kind", values="count", title="Tipos semánticos", hole=0.5)
                        .update_layout(height=300), width="stretch")
        st.dataframe(prof.drop(columns=["top_values"]), width="stretch", hide_index=True)

    desc = C.cached_describe(key, p.id)
    with tabs[1]:
        num = pd.DataFrame(desc["numeric"])
        if num.empty:
            st.caption("No hay columnas numéricas.")
        else:
            show = [c for c in ["column", "count", "mean", "std", "min", "p1", "p5", "p25", "p50", "p75", "p95", "p99",
                                "max", "skew", "kurtosis", "suggested_transform"] if c in num]
            st.dataframe(num[show], width="stretch", hide_index=True)
            col = st.selectbox("Columna", num["column"].tolist(), key="eda_num_col")
            color = p.target if p.task == "classification" else None
            c1, c2 = st.columns(2)
            with c1:
                C.render_chart(p, {"kind": "histogram", "x": col, "color": color}, key="eda_hist")
            with c2:
                if p.task == "regression" and p.target and col != p.target:
                    C.render_chart(p, {"kind": "scatter", "x": col, "y": p.target}, key="eda_scatter")
                else:
                    C.render_chart(p, {"kind": "box", "x": col, "y": None, "color": color}, key="eda_box")
            row = num[num["column"] == col].iloc[0].to_dict()
            nt = row.get("normality") or {}
            st.caption(f"Normalidad ({nt.get('test')}): p = {nt.get('p_value')} → "
                       f"{'compatible con normal' if nt.get('normal') else 'no normal'} · "
                       f"transformación sugerida: {row.get('suggested_transform') or 'ninguna'}")

    with tabs[2]:
        cats = desc["categorical"]
        if not cats:
            st.caption("No hay columnas categóricas.")
        else:
            names = [c["column"] for c in cats]
            col = st.selectbox("Columna", names, key="eda_cat_col")
            info = next(c for c in cats if c["column"] == col)
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(C.figure_bar_h(pd.DataFrame(info["top"]), "count", "value", f"Top valores de {col}"),
                                width="stretch")
            with c2:
                if p.task == "classification" and p.target and col != p.target:
                    rate = _target_rate(df, col, p.target)
                    st.plotly_chart(px.bar(rate, x=col, y="tasa", text="n",
                                           title=f"Proporción de '{rate.attrs['pos']}' por {col}")
                                    .update_layout(template=C.PLOT_TEMPLATE, height=360), width="stretch")
                elif p.task == "regression" and p.target:
                    C.render_chart(p, {"kind": "box", "x": col, "y": p.target}, key="eda_cat_box")
            st.caption(f"{info['unique']} categorías · entropía normalizada {info['normalized_entropy']} · "
                       f"{info['rare_categories']} categorías raras (<1%)")

    with tabs[3]:
        method = st.radio("Método", ["pearson", "spearman"], horizontal=True)
        corr = C.cached_corr(key, p.id, method)
        if len(corr["columns"]) >= 2:
            fig = px.imshow(corr["matrix"], x=corr["columns"], y=corr["columns"], color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, text_auto=".2f" if len(corr["columns"]) <= 15 else False)
            st.plotly_chart(fig.update_layout(height=520), width="stretch")
            st.dataframe(pd.DataFrame(corr["top_pairs"][:10]), width="stretch", hide_index=True)
        else:
            st.caption("Se necesitan al menos 2 columnas numéricas.")

    with tabs[4]:
        uni, iso = C.cached_outliers(key, p.id)
        st.dataframe(pd.DataFrame(uni), width="stretch", hide_index=True)
        st.markdown(f"**Isolation Forest** (multivariado): {iso.get('n_anomalies', 0)} anomalías "
                    f"({iso.get('pct', 0)}%) sobre {iso.get('n_scored', 0)} filas.")
        if iso.get("row_index") and len(iso["columns"]) >= 2:
            c1, c2 = st.columns(2)
            a = c1.selectbox("Eje X", iso["columns"], index=0, key="iso_x")
            b = c2.selectbox("Eje Y", iso["columns"], index=1, key="iso_y")
            pdf = df.select([a, b]).with_row_index("row").to_pandas()
            pdf["anomalía"] = pdf["row"].isin(set(iso["row_index"])).map({True: "sí", False: "no"})
            pdf = pdf.sample(min(len(pdf), 5000), random_state=0)
            st.plotly_chart(px.scatter(pdf, x=a, y=b, color="anomalía", opacity=0.6,
                                       color_discrete_map={"sí": "#c0392b", "no": "#95a5a6"})
                            .update_layout(template=C.PLOT_TEMPLATE, height=420), width="stretch")

    with tabs[5]:
        if not p.target:
            st.caption("Define una variable objetivo para ver su relación con las demás.")
        else:
            assoc = pd.DataFrame(C.cached_assoc(key, p.id))
            if not assoc.empty:
                st.plotly_chart(C.figure_bar_h(assoc.head(20), "mutual_info", "feature",
                                               f"Asociación con '{p.target}' (información mutua)"),
                                width="stretch")
                st.dataframe(assoc, width="stretch", hide_index=True)
                C.explain_button(p, "asociación de variables con el objetivo", assoc.head(12).to_dict("records"),
                                 "assoc")
    st.page_link(st.session_state["pages"]["insights"], label="Siguiente: insights priorizados →", icon="💡")


def _target_rate(df: pl.DataFrame, col: str, tgt: str) -> pd.DataFrame:
    classes = sorted(df[tgt].drop_nulls().cast(pl.String).unique().to_list())
    pos = classes[-1]
    out = (df.select([pl.col(col).cast(pl.String), (pl.col(tgt).cast(pl.String) == pos).cast(pl.Float64).alias("y")])
           .group_by(col).agg(pl.col("y").mean().alias("tasa"), pl.len().alias("n")).sort("tasa", descending=True)
           .head(25).to_pandas())
    out.attrs["pos"] = pos
    return out


# =================================================================== 4. Insights
def page_insights():
    p = C.require_project("insights")
    st.header("4 · Insights priorizados")
    st.caption("Hallazgos ordenados por importancia: lo que puede invalidar el modelo primero.")
    ins = C.cached_insights(C.state_key(p), p.id)
    if not ins:
        st.success("No se detectaron problemas relevantes.")
    sev = st.multiselect("Severidad", ["crítico", "alto", "medio", "bajo"], default=["crítico", "alto", "medio", "bajo"])
    C.explain_button(p, "insights del EDA ordenados por importancia",
                     [{k: i[k] for k in ("title", "detail", "score")} for i in ins[:10]], "insights",
                     label="✨ Resumen ejecutivo con IA")
    from eddie.llm import advisor

    leak_cols = [i["columns"][0] for i in ins if i["category"] == "leakage" and i["columns"]]
    leak_p = C.jev_advice(advisor.leakage_check, p, leak_cols) if leak_cols else None
    for i in ins:
        if i["severity"] not in sev:
            continue
        with st.container(border=True):
            c1, c2 = st.columns([0.78, 0.22])
            c1.markdown(f"{C.severity_badge(i['severity'], i['score'])} &nbsp; **{i['title']}**",
                        unsafe_allow_html=True)
            c1.caption(i["detail"])
            if leak_p and i["category"] == "leakage" and i["columns"] and i["columns"][0] in leak_p:
                pr = leak_p[i["columns"][0]]
                verdict = ("fuga muy probable: elimínala" if pr >= 0.7 else "dudoso: verifica cuándo se registra"
                           if pr >= 0.35 else "probablemente legítima: revisa antes de eliminar")
                c1.markdown(f"🧭 **Jev:** {verdict} · probabilidad de fuga {pr:.0%}")
            if i["action"]:
                if c2.button(i["action"]["label"], key=f"act_{i['id']}", width="stretch"):
                    try:
                        C.apply_action(p, i["action"], f"Insight: {i['title']}")
                        st.toast(f"Aplicado: {i['action']['label']}", icon="✅")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))
    st.page_link(st.session_state["pages"]["features"], label="Siguiente: feature engineering →", icon="🛠️")


# =================================================================== 5. Features
def page_features():
    p = C.require_project("features")
    st.header("5 · Feature engineering")
    raw = p.raw()
    df = p.data()
    c1, c2, c3 = st.columns(3)
    c1.metric("Columnas originales", raw.width)
    c2.metric("Columnas actuales", df.width, delta=df.width - raw.width)
    c3.metric("Pasos aplicados", len(p.feature_steps))

    t_sug, t_build, t_sql, t_steps = st.tabs(["✨ Sugeridas", "🧱 Constructor", "🧮 Expresión SQL", "📜 Pasos aplicados"])
    with t_sug:
        sug = feat_agent.suggest(df, p.target, p.task, p.feature_steps, time_column=p.time_column)
        if not sug:
            st.success("No hay más sugerencias por ahora.")
        from eddie.llm import advisor

        rel = (C.jev_advice(advisor.feature_relevance, p, sug) if sug and p.target else None) or [None] * len(sug)
        if any(r is not None for r in rel):
            st.caption("🧭 Jev preseleccionó las transformaciones que recomienda para tu objetivo.")
        chosen = []
        for i, (s, r) in enumerate(zip(sug, rel)):
            c1, c2 = st.columns([0.06, 0.94])
            pre = s["priority"] >= 80 if r is None else (r >= 1.4 or s["priority"] >= 90)
            if c1.checkbox("", key=f"sug_{i}_{describe_step(s['step'])}", value=pre,
                           label_visibility="collapsed"):
                chosen.append(s)
            badge = "" if r is None else (" · 🧭 recomendada" if r >= 1.4 else " · 🧭 opcional" if r >= 0.8
                                          else " · 🧭 no conviene")
            c2.markdown(f"**{s['description']}** · prioridad {s['priority']}{badge}  \n<small>{s['reason']}</small>",
                        unsafe_allow_html=True)
        if sug and st.button(f"Aplicar {len(chosen)} seleccionadas", type="primary", disabled=not chosen):
            errors = []
            for s in chosen:
                try:
                    p.add_feature_step(s["step"], s["reason"], actor="user")
                except Exception as exc:
                    errors.append(f"{s['description']}: {exc}")
            for e in errors:
                st.error(e)
            if not errors:
                st.rerun()

    with t_build:
        ops = [o for o in OPS if o not in ("sql_expr",)]
        op = st.selectbox("Operación", ops, format_func=lambda o: f"{o} · {OPS[o][1]}")
        # past values of the target are legitimate inputs for lag/rolling (they only look backwards)
        cols = [c for c in df.columns if c != p.target or op in ("lag", "rolling")]
        step: dict = {"op": op}
        req = OPS[op][0]
        if "columns" in req:
            step["columns"] = st.multiselect("Columnas", cols)
        if "column" in req:
            step["column"] = st.selectbox("Columna", cols)
        if "a" in req:
            step["a"] = st.selectbox("A", cols, key="fa")
            step["b"] = st.selectbox("B", cols, key="fb")
        if op == "datetime_parts":
            step["parts"] = st.multiselect("Partes", list(DATETIME_PARTS), default=["year", "month", "dayofweek"])
        if op == "clip":
            c1, c2 = st.columns(2)
            step["lower"] = c1.number_input("Mínimo", value=0.0)
            step["upper"] = c2.number_input("Máximo", value=1.0)
        if op == "fill_null":
            step["value"] = st.text_input("Valor")
        if op == "bin":
            step["edges"] = [float(x) for x in st.text_input("Cortes (separados por coma)", "0,10,100").split(",") if x.strip()]
        if op == "filter_rows":
            step["condition"] = st.text_input("Condición SQL", "age >= 18")
        if op in TIME_OPS:
            dts = [c for c in df.columns if df.schema[c].is_temporal() or c == p.time_column]
            order_opts = dts or list(df.columns)
            c1, c2, c3 = st.columns(3)
            step["order_by"] = c1.selectbox("Ordenar por", order_opts,
                                            index=order_opts.index(p.time_column) if p.time_column in order_opts else 0)
            ent = feat_agent.entity_column(df, step["order_by"])
            grp_opts = ["(ninguno)"] + [c for c in df.columns if c != step["order_by"]]
            g = c2.selectbox("Por grupo (serie)", grp_opts, index=grp_opts.index(ent) if ent in grp_opts else 0,
                             help="Si hay varias series (tiendas, sensores, clientes), calcula dentro de cada una.")
            if g != "(ninguno)":
                step["group_by"] = g
            if op == "rolling":
                step["window"] = int(c3.number_input("Ventana (filas previas)", 2, 365, 7))
                step["stat"] = st.selectbox("Estadístico", list(ROLLING_STATS),
                                            format_func=lambda s: ROLLING_NAMES[s])
            else:
                step["periods"] = int(c3.number_input("Períodos atrás", 1, 365, 1))
            st.caption("Usa solo filas anteriores. En inferencia, el lote debe incluir el historial reciente de "
                       "cada serie.")
        if op not in ("drop", "filter_rows", "fill_null", "cast_categorical", "cast_numeric", "parse_datetime",
                      "datetime_parts", "clip", *TIME_OPS):
            step["name"] = st.text_input("Nombre de la nueva columna (opcional)") or None
            if not step["name"]:
                step.pop("name")
        _preview_and_add(p, step)

    with t_sql:
        st.caption("Crea una columna con una expresión SQL (Polars SQL). Ej.: `total_charges / NULLIF(tenure_months, 0)`, "
                   "`CASE WHEN age < 30 THEN 'joven' ELSE 'adulto' END`")
        name = st.text_input("Nombre", "nueva_feature")
        expr = st.text_input("Expresión", "")
        if expr:
            _preview_and_add(p, {"op": "sql_expr", "expression": expr, "name": name})

    with t_steps:
        if not p.feature_steps:
            st.caption("Aún no hay pasos. Los pasos son declarativos: se re-aplican sobre los datos originales y se "
                       "exportan tal cual al proyecto de producción.")
        for i, s in enumerate(p.feature_steps):
            c1, c2 = st.columns([0.85, 0.15])
            c1.markdown(f"`{i + 1}.` {describe_step(s)}")
            if c2.button("Quitar", key=f"rm_{i}"):
                try:
                    p.remove_feature_step(i)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        with st.expander("Ver pasos como JSON"):
            st.json(p.feature_steps)

    st.subheader("Vista previa del dataset de modelado")
    added = [c for c in df.columns if c not in raw.columns]
    removed = [c for c in raw.columns if c not in df.columns]
    if added:
        st.caption("➕ " + ", ".join(added))
    if removed:
        st.caption("➖ " + ", ".join(removed))
    st.dataframe(df.head(100).to_pandas(), width="stretch", height=260)
    st.page_link(st.session_state["pages"]["estrategia"], label="Siguiente: estrategia de modelado →", icon="🧭")


def _preview_and_add(p: Project, step: dict):
    try:
        out = apply_steps(p.data(), [step])
        new = [c for c in out.columns if c not in p.data().columns]
        if new:
            st.dataframe(out.select(new).head(8).to_pandas(), width="stretch")
        st.caption(f"Resultado: {out.height:,} filas × {out.width} columnas")
        if st.button("Agregar paso", type="primary", key=f"add_{step['op']}"):
            p.add_feature_step(step, actor="user")
            st.rerun()
    except Exception as exc:
        st.warning(f"Paso inválido: {exc}")
