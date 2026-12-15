"""Analysis views shared by the EDA tabs, the pinned board of each step and the assistant chat."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from eddie.agents import analysis, quality
from eddie.project import Project
from eddie.ui import common as C

KIND_LABELS = {"column": "🔬 Columna", "grouped": "🧮 Por grupos", "outliers": "📍 Outliers", "segments": "🧩 Segmentos",
               "cleaning": "🧹 Limpieza", "chart": "📈 Gráfico", "query": "🧾 Consulta SQL", "dataset": "📋 Dataset",
               "correlations": "🔗 Correlaciones"}


# ------------------------------------------------------------------ cached computations
@st.cache_data(show_spinner=False, max_entries=64)
def _column(key: str, pid: str, column: str) -> dict:
    p = Project.load(pid)
    return analysis.column_report(p.data(), column, p.target, p.task)


@st.cache_data(show_spinner=False, max_entries=64)
def _grouped(key: str, pid: str, by: str, columns: tuple) -> dict:
    p = Project.load(pid)
    return analysis.grouped(p.data(), by, p.target, p.task, list(columns) or None)


@st.cache_data(show_spinner=False, max_entries=16)
def _outliers(key: str, pid: str) -> dict:
    p = Project.load(pid)
    return analysis.outlier_relations(p.data(), p.target, p.task)


@st.cache_data(show_spinner="Buscando segmentos…", max_entries=16)
def _segments(key: str, pid: str, k: int | None) -> dict:
    p = Project.load(pid)
    return analysis.segments(p.data(), p.target, p.task, k)


@st.cache_data(show_spinner=False, max_entries=16)
def _cleaning(key: str, pid: str) -> list[dict]:
    p = Project.load(pid)
    return analysis.cleaning_plan(p.data(), p.target, p.task)


@st.cache_data(show_spinner=False, max_entries=16)
def _dataset(key: str, pid: str) -> dict:
    p = Project.load(pid)
    return analysis.dataset_summary(p.data(), p.target)


def _fig(fig, height=360):
    return fig.update_layout(template=C.PLOT_TEMPLATE, height=height, margin=dict(l=10, r=10, t=40, b=10))


def pin_button(p: Project, kind: str, params: dict, title: str, key: str) -> None:
    if st.button("📌 Fijar en el tablero", key=f"pin_{key}", help="Mantener este análisis visible en el tablero"):
        p.add_analysis({"kind": kind, "params": params, "title": title, "step": "eda"})
        st.toast(f"Fijado: {title}", icon="📌")
        st.rerun(scope="fragment")  # refresh the board counter without redrawing the whole page


# ------------------------------------------------------------------ views
def view_dataset(p: Project, key: str) -> None:
    k = C.state_key(p)
    d = _dataset(k, p.id)
    C.kpi_row([("Filas", f"{d['rows']:,}", None), ("Columnas", d["columns"], None),
               ("Celdas nulas", f"{d['cells_missing_pct']}%", None),
               ("Filas con algún nulo", f"{d['rows_with_missing_pct']}%", None),
               ("Duplicados", d["duplicate_rows"], None)])
    q = C.cached_quality(k, p.id)
    prof = pd.DataFrame(q["column_profile"])
    c1, c2 = st.columns([0.4, 0.6])
    kinds = pd.DataFrame([{"tipo": t, "n": n} for t, n in d["kinds"].items()])
    c1.plotly_chart(_fig(px.pie(kinds, names="tipo", values="n", hole=0.55, title="Tipos de columna"), 300),
                    width="stretch", key=f"pie_{key}")
    miss = prof[prof["null_pct"] > 0].sort_values("null_pct", ascending=False)
    if len(miss):
        c2.plotly_chart(C.figure_bar_h(miss, "null_pct", "column", "% de nulos por columna"), width="stretch",
                        key=f"miss_{key}")
    else:
        c2.success("Sin valores nulos.")
    desc = C.cached_describe(k, p.id)
    num = pd.DataFrame(desc["numeric"])
    if not num.empty:
        st.markdown("**Numéricas**")
        show = [c for c in ["column", "count", "mean", "std", "min", "p5", "p25", "p50", "p75", "p95", "max",
                            "skew", "suggested_transform"] if c in num]
        st.dataframe(num[show], width="stretch", hide_index=True)
    if desc["categorical"]:
        st.markdown("**Categóricas**")
        st.dataframe(pd.DataFrame([{"column": c["column"], "categorías": c["unique"],
                                    "más frecuente": (c["top"] or [{}])[0].get("value"),
                                    "entropía norm.": c["normalized_entropy"], "raras (<1%)": c["rare_categories"]}
                                   for c in desc["categorical"]]), width="stretch", hide_index=True)
    with st.expander("Perfil completo de columnas"):
        st.dataframe(prof.drop(columns=["top_values"], errors="ignore"), width="stretch", hide_index=True)


def view_column(p: Project, column: str, key: str) -> None:
    r = _column(C.state_key(p), p.id, column)
    o = r.get("outliers") or {}
    C.kpi_row([("Tipo", r["kind"], None), ("Nulos", f"{r['null_pct']}%", None), ("Únicos", f"{r['unique']:,}", None),
               ("Outliers (IQR)", f"{o.get('pct', 0)}%" if r["kind"] == "numeric" else "—", None)])
    color = p.target if p.task == "classification" and column != p.target else None
    c1, c2 = st.columns(2)
    with c1:
        if r["kind"] == "numeric":
            C.render_chart(p, {"kind": "histogram", "x": column, "color": color}, key=f"colh_{key}")
        else:
            top = pd.DataFrame(r["summary"].get("top") or [])
            if not top.empty:
                st.plotly_chart(C.figure_bar_h(top.head(15), "count", "value", f"Valores más frecuentes"),
                                width="stretch", key=f"colt_{key}")
    with c2:
        rel = r.get("target_relation") or {}
        rows = pd.DataFrame(rel.get("by_group") or [])
        if not rows.empty:
            ycol = "target_rate" if "target_rate" in rows else "target_mean"
            ttl = (f"Tasa de '{rel.get('positive_class')}' por {'tramo' if r['kind'] == 'numeric' else 'categoría'}"
                   if ycol == "target_rate" else f"Media de {p.target} por grupo")
            st.plotly_chart(_fig(px.bar(rows, x="group", y=ycol, text="n", title=ttl)), width="stretch",
                            key=f"colr_{key}")
        elif r["kind"] == "numeric":
            C.render_chart(p, {"kind": "box", "x": column, "color": color}, key=f"colb_{key}")
    s = r["summary"]
    if r["kind"] == "numeric":
        st.caption(f"media {s.get('mean')} · mediana {s.get('p50')} · desv. {s.get('std')} · asimetría {s.get('skew')} · "
                   f"p1–p99 [{s.get('p1')}, {s.get('p99')}] · límites IQR [{o.get('lower')}, {o.get('upper')}]"
                   + (f" · Spearman con objetivo {rel.get('spearman')}" if rel.get("spearman") is not None else ""))
    nv = r.get("null_vs_target")
    if nv:
        a = nv.get("rate_when_null", nv.get("mean_when_null"))
        b = nv.get("rate_when_present", nv.get("mean_when_present"))
        st.caption(f"Objetivo cuando falta el dato: {a} · cuando está: {b} → "
                   + ("**que falte es informativo**" if nv.get("informative") else "no parece informativo"))
    pending = [x for x in r["recommendations"] if x["id"] not in p.cleaning]
    if pending:
        st.markdown("**Recomendaciones para esta columna**")
        for rec in pending:
            cleaning_card(p, rec, f"{key}_{rec['id']}")


def view_grouped(p: Project, by: str, columns: list[str], key: str) -> None:
    r = _grouped(C.state_key(p), p.id, by, tuple(columns or []))
    st.caption(f"{r['n_groups']} grupos" + (" (se muestran los 30 más grandes)" if r["n_groups"] > 30 else ""))
    t = pd.DataFrame(r["table"])
    tgt_col = next((c for c in t.columns if c.startswith(("tasa_", "media_"))), None)
    c1, c2 = st.columns(2)
    if tgt_col:
        c1.plotly_chart(_fig(px.bar(t.head(20), x=by if isinstance(by, str) else by[0], y=tgt_col, text="n",
                                    title=f"{tgt_col} por {by}")), width="stretch", key=f"gt_{key}")
    diffs = pd.DataFrame(r["differences"])
    if not diffs.empty:
        diffs["¿difiere?"] = diffs["differs"].map({True: "sí (p<0.01)", False: "no"})
        c2.plotly_chart(_fig(px.bar(diffs.head(12), x="effect_eta2", y="column", orientation="h", color="¿difiere?",
                                    title="Variables que más cambian entre grupos (η²)")
                             .update_layout(yaxis=dict(autorange="reversed"))), width="stretch", key=f"gd_{key}")
    st.dataframe(t, width="stretch", hide_index=True)


def view_outliers(p: Project, key: str) -> None:
    r = _outliers(C.state_key(p), p.id)
    cols = pd.DataFrame(r["columns"])
    if cols.empty:
        st.success("No hay columnas numéricas con outliers detectables.")
        return
    C.kpi_row([("Columnas con outliers", int((cols["n"] > 0).sum()), None),
               ("Filas con ≥1 outlier", f"{r['rows_with_any_pct']}%", None),
               ("Filas con ≥2 outliers", f"{r['rows_with_2plus_pct']}%", None)])
    if "informative" in cols:
        cols["relación con objetivo"] = cols["informative"].map({True: "sí", False: "no"}).fillna("—")
    c1, c2 = st.columns(2)
    c1.plotly_chart(_fig(px.bar(cols, x="pct", y="column", orientation="h", title="% de outliers por columna (IQR)",
                                color="relación con objetivo" if "relación con objetivo" in cols else None,
                                color_discrete_map={"sí": "#e0604a", "no": "#3fa63a", "—": "#8a7a6a"})
                         .update_layout(yaxis=dict(autorange="reversed"))), width="stretch", key=f"op_{key}")
    co = r["co_occurrence"]
    if len(co["columns"]) >= 2:
        c2.plotly_chart(_fig(px.imshow(co["jaccard"], x=co["columns"], y=co["columns"], zmin=0, zmax=1,
                                       color_continuous_scale=C.SEQ, text_auto=".2f",
                                       title="¿Ocurren en las mismas filas? (Jaccard)")), width="stretch",
                        key=f"oc_{key}")
    if r["related_pairs"]:
        st.markdown("**Outliers relacionados entre columnas** (aparecen juntos más de lo esperado por azar)")
        st.dataframe(pd.DataFrame(r["related_pairs"]), width="stretch", hide_index=True)
    st.dataframe(cols.drop(columns=["informative"], errors="ignore"), width="stretch", hide_index=True)


def view_segments(p: Project, k: int | None, key: str) -> None:
    r = _segments(C.state_key(p), p.id, k)
    if "error" in r:
        st.info(r["error"])
        return
    C.kpi_row([("Segmentos", r["k"], None), ("Silueta", r["silhouette"], None),
               ("Variables", len(r["columns"]), None)])
    (st.success if r["silhouette"] >= 0.25 else st.info)("🧩 " + r["verdict"])
    pts = pd.DataFrame(r["points"])
    pts["segmento"] = pts["segment"].astype(str)
    c1, c2 = st.columns(2)
    ev = r["explained_variance"]
    c1.plotly_chart(_fig(px.scatter(pts, x="x", y="y", color="segmento", opacity=0.6,
                                    title=f"Segmentos en 2D (PCA, {100 * sum(ev):.0f}% de la varianza)")),
                    width="stretch", key=f"sp_{key}")
    z = pd.DataFrame([pr["z"] for pr in r["profiles"]], index=[f"seg {pr['segment']}" for pr in r["profiles"]])
    c2.plotly_chart(_fig(px.imshow(z, color_continuous_scale=C.DIV, zmin=-1.5, zmax=1.5, text_auto=".1f",
                                   title="Perfil: desviación vs promedio (z)")), width="stretch", key=f"sz_{key}")
    rows = [{"segmento": pr["segment"], "filas": pr["n"], "%": pr["pct"], "rasgos": ", ".join(pr["traits"]),
             **({f"objetivo ({'tasa' if r['target_kind'] == 'classification' else 'media'})": pr["target"]}
                if "target" in pr else {})} for pr in r["profiles"]]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Silueta por k: " + ", ".join(f"k={s['k']}: {s['silhouette']}" for s in r["scan"]))
    if p.task in ("classification", "regression"):
        cur = int((p.strategy or {}).get("cluster_features") or 0)
        if cur == r["k"]:
            st.caption(f"✅ El modelo ya usa {cur} clusters como features.")
        elif st.button(f"Usar {r['k']} segmentos como features del modelo", key=f"segfeat_{key}"):
            _set_cluster_features(p, r["k"])
            st.toast("Estrategia actualizada: clusters como features", icon="🧩")


def _set_cluster_features(p: Project, k: int) -> None:
    from eddie.agents import recommend

    st_ = dict(p.strategy) or recommend.default_strategy(
        recommend.recommend(p.data(), p.target, p.task, p.time_column))
    st_["cluster_features"] = k
    p.set_strategy(st_, f"EDA: {k} segmentos naturales detectados; se usan como features (KMeans en el pipeline)")


def cleaning_card(p: Project, rec: dict, key: str) -> None:
    with st.container(border=True):
        st.markdown(f"{C.severity_badge(rec['severity'], {'alto': 70, 'medio': 50, 'bajo': 20}[rec['severity']])}"
                    f" &nbsp; **{rec['title']}**", unsafe_allow_html=True)
        st.caption(rec["reason"])
        opts = [f"✔ Recomendado: {rec['action_label']}"] + [a["label"] for a in rec["alternatives"]]
        choice = st.radio("Acción", list(range(len(opts))), format_func=lambda i: opts[i], key=f"opt_{key}",
                          horizontal=len(opts) <= 3, label_visibility="collapsed")
        why = st.text_input("Motivo (opcional, queda en la bitácora)", key=f"why_{key}",
                            placeholder="p. ej. el negocio confirma que es un error de captura")
        c1, c2, _ = st.columns([0.25, 0.2, 0.55])
        if c1.button("✅ Sí, aplicar", key=f"yes_{key}", type="primary"):
            try:
                p.decide_cleaning(rec, True, why, choice)
                st.toast(f"Aplicado: {opts[choice]}", icon="✅")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        if c2.button("❌ No", key=f"no_{key}"):
            p.decide_cleaning(rec, False, why, choice)
            st.toast("Registrado: no aplicar", icon="📝")
            st.rerun()


def view_cleaning(p: Project, key: str) -> None:
    recs = _cleaning(C.state_key(p), p.id)
    pending = [r for r in recs if r["id"] not in p.cleaning]
    st.caption("Cada recomendación explica el porqué y ofrece alternativas. Tu **sí / no** (y el motivo) queda en la "
               "bitácora; si dices sí, se agrega como paso de features reproducible.")
    if not pending:
        st.success("No hay recomendaciones de limpieza pendientes.")
    for r in pending:
        cleaning_card(p, r, f"{key}_{r['id']}")
    if p.cleaning:
        with st.expander(f"Decisiones tomadas ({len(p.cleaning)})"):
            for rid, d in list(p.cleaning.items()):
                c1, c2 = st.columns([0.82, 0.18])
                c1.markdown(f"{'✅' if d['accepted'] else '❌'} **{d['title']}** → {d['label']}"
                            + (f"  \n<small>Motivo: {d['reason']}</small>" if d.get("reason") else ""),
                            unsafe_allow_html=True)
                if c2.button("↩️ Reabrir", key=f"reopen_{key}_{rid}",
                             help="Vuelve a pendiente (los pasos aplicados se quitan en 5 · Features)"):
                    p.reopen_cleaning(rid)
                    st.rerun()


def view_correlations(p: Project, method: str, key: str) -> None:
    corr = C.cached_corr(C.state_key(p), p.id, method)
    if len(corr["columns"]) < 2:
        st.caption("Se necesitan al menos 2 columnas numéricas.")
        return
    fig = px.imshow(corr["matrix"], x=corr["columns"], y=corr["columns"], color_continuous_scale=C.DIV,
                    zmin=-1, zmax=1, text_auto=".2f" if len(corr["columns"]) <= 15 else False)
    st.plotly_chart(_fig(fig, 520), width="stretch", key=f"corr_{key}")
    st.dataframe(pd.DataFrame(corr["top_pairs"][:10]), width="stretch", hide_index=True)


def view_query(p: Project, sql: str, key: str) -> None:
    from eddie import tools

    res = tools.REGISTRY["query_data"].fn(p, sql)  # read-only (SELECT/WITH), nothing to log
    st.code(sql, language="sql")
    if "error" in res:
        st.error(res["error"])
    else:
        st.dataframe(pd.DataFrame(res.get("data") or []), width="stretch", hide_index=True)


def render_view(p: Project, kind: str, params: dict, key: str) -> None:
    if kind == "dataset":
        view_dataset(p, key)
    elif kind == "column":
        view_column(p, params["column"], key)
    elif kind == "grouped":
        view_grouped(p, params["by"], params.get("columns") or [], key)
    elif kind == "outliers":
        view_outliers(p, key)
    elif kind == "segments":
        view_segments(p, params.get("k"), key)
    elif kind == "cleaning":
        view_cleaning(p, key)
    elif kind == "correlations":
        view_correlations(p, params.get("method", "spearman"), key)
    elif kind == "chart":
        C.render_chart(p, params["chart"], key=f"chart_{key}")
    elif kind == "query":
        view_query(p, params["sql"], key)
    else:
        st.caption(f"Tipo de análisis desconocido: {kind}")


# ------------------------------------------------------------------ board
def render_board(p: Project, step: str, empty_hint: bool = True) -> None:
    mods = [m for m in p.analyses if m["step"] == step]
    if not mods and empty_hint:
        st.info("Tu tablero está vacío. Fija análisis con **📌** desde las otras pestañas, usa **➕ Añadir panel**, "
                "o pídeselo al asistente: *“agrega un análisis de abandono por región”*, *“fija los outliers”*.")
    for m in mods:
        with st.container(border=True):
            c1, c2 = st.columns([0.9, 0.1])
            by = m.get("created_by") or ""
            who = {"llm": "🤖 asistente", "user": "🧑 tú", "mcp": "🔌 MCP"}.get(by) or (
                f"🤖 agente {by.split(':', 1)[1]}" if by.startswith("llm:") else by)
            c1.markdown(f"**{KIND_LABELS.get(m['kind'], m['kind'])} · {m['title']}**  \n"
                        f"<small>{who}{' · ' + m['note'] if m.get('note') else ''}</small>", unsafe_allow_html=True)
            if c2.button("🗑", key=f"rm_{m['id']}", help="Quitar del tablero"):
                p.remove_analysis(m["id"])
                st.rerun()
            try:
                render_view(p, m["kind"], m["params"], f"board_{m['id']}")
            except Exception as exc:  # a pinned column may have been dropped later
                st.warning(f"No se pudo mostrar: {exc}")
    _add_panel_form(p, step)


def _add_panel_form(p: Project, step: str) -> None:
    with st.popover("➕ Añadir panel"):
        df = p.data()
        kind = st.selectbox("Tipo", ["column", "grouped", "outliers", "segments", "cleaning", "correlations",
                                     "dataset", "query"], format_func=KIND_LABELS.get, key=f"add_kind_{step}")
        params: dict = {}
        title = KIND_LABELS[kind].split(" ", 1)[1]
        if kind == "column":
            params["column"] = st.selectbox("Columna", df.columns, key=f"add_col_{step}")
            title = f"Columna: {params['column']}"
        elif kind == "grouped":
            params["by"] = st.selectbox("Agrupar por", group_columns(df), key=f"add_by_{step}")
            title = f"Por grupos: {params['by']}"
        elif kind == "query":
            params["sql"] = st.text_area("SQL sobre la tabla `data`", "SELECT * FROM data LIMIT 20",
                                         key=f"add_sql_{step}")
            title = "Consulta"
        title = st.text_input("Título", title, key=f"add_title_{step}")
        note = st.text_input("Nota (por qué lo quieres ver)", key=f"add_note_{step}")
        if st.button("Añadir", type="primary", key=f"add_btn_{step}"):
            p.add_analysis({"kind": kind, "params": params, "title": title, "note": note, "step": step})
            st.rerun()


def group_columns(df) -> list[str]:
    kinds = quality.kinds_map(df)
    cats = [c for c, k in kinds.items() if k in ("categorical", "boolean")]
    low_num = [c for c, k in kinds.items() if k == "numeric" and df[c].n_unique() <= 12]
    return cats + low_num or list(df.columns)
