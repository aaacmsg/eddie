"""Steps 6-9: strategy, training, explainability, export, plus the decision log."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from eddie import tracking
from eddie.agents import explain, recommend, training
from eddie.project import Project
from eddie.runtime.modeling import LOWER_IS_BETTER, MODELS, available_models
from eddie.ui import common as C

METRIC_LABELS = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "f1": "F1", "accuracy": "Exactitud",
                 "balanced_accuracy": "Exactitud balanceada", "precision": "Precisión", "recall": "Recall",
                 "rmse": "RMSE", "mae": "MAE", "r2": "R²", "mape": "MAPE", "silhouette": "Silhouette"}
CV_LABELS = {"stratified": "K-fold estratificado", "kfold": "K-fold", "repeated": "K-fold repetido",
             "timeseries": "Serie temporal (TimeSeriesSplit)"}


# =================================================================== 6. Estrategia
def page_estrategia():
    p = C.require_project("estrategia")
    C.require_target(p)
    st.header("6 · Estrategia de modelado")
    with st.spinner("Analizando datos para recomendar…"):
        rec = C.cached_recommend(C.state_key(p), p.id, p.time_column)
    current = p.strategy or recommend.default_strategy(rec)
    if not p.strategy:
        st.info("Esta es la estrategia recomendada por EDDIE. Ajusta lo que quieras y guárdala.")

    st.subheader("Algoritmos")
    models_df = pd.DataFrame([{"usar": m["key"] in current.get("models", []), "modelo": m["name"],
                               "familia": m["family"], "recomendado": "✅" if m["recommended"] else "",
                               "por qué": m["reason"], "key": m["key"]} for m in rec["models"]])
    edited = st.data_editor(models_df, hide_index=True, width="stretch",
                            column_config={"key": None, "usar": st.column_config.CheckboxColumn(width="small"),
                                           "familia": st.column_config.TextColumn(width="small"),
                                           "recomendado": st.column_config.TextColumn(width="small"),
                                           "por qué": st.column_config.TextColumn(width="large")},
                            disabled=["modelo", "familia", "recomendado", "por qué"])
    models = edited.loc[edited["usar"], "key"].tolist()

    new = dict(current)
    new["models"] = models
    if p.task == "clustering":
        c1, c2 = st.columns(2)
        new["k_range"] = list(c1.slider("Rango de k", 2, 12, tuple(current.get("k_range", [2, 8]))))
        scan = rec.get("segment_scan")
        c2.info(f"Escaneo rápido: k={scan['k']} (silhouette {scan['silhouette']})" if scan else "Sin escaneo previo")
        new["metric"] = "silhouette"
    else:
        st.subheader("Validación")
        c1, c2, c3 = st.columns(3)
        schemes = ["stratified", "kfold", "repeated", "timeseries"] if p.task == "classification" else \
            ["kfold", "repeated", "timeseries"]
        cur_scheme = current.get("cv_scheme") if current.get("cv_scheme") in schemes else schemes[0]
        new["cv_scheme"] = c1.selectbox("Esquema", schemes, index=schemes.index(cur_scheme), format_func=CV_LABELS.get)
        new["folds"] = c2.slider("Folds", 3, 10, int(current.get("folds", 5)))
        new["holdout"] = c3.slider("Holdout final", 0.1, 0.4, float(current.get("holdout", 0.2)), 0.05)
        st.caption("💡 " + rec["validation"]["reason"])

        st.subheader("Métrica principal")
        metrics = [rec["metric"]["primary"]] + rec["metric"]["others"]
        new["metric"] = st.selectbox("Optimizar", metrics, index=metrics.index(current.get("metric", metrics[0]))
                                     if current.get("metric") in metrics else 0, format_func=lambda m: METRIC_LABELS.get(m, m))
        st.caption("💡 " + rec["metric"]["reason"])

        st.subheader("Preprocesamiento y combinación de algoritmos")
        prep = rec["preprocessing"]
        c1, c2 = st.columns(2)
        if p.task == "classification":
            new["fix_imbalance"] = c1.toggle("Manejo de desbalance (pesos de clase)", value=bool(current.get("fix_imbalance")))
            c1.caption(prep["imbalance_reason"])
            cal_opts = ["none", "sigmoid", "isotonic"]
            new["calibration"] = c1.selectbox(
                "Calibración de probabilidades", cal_opts,
                index=cal_opts.index(current.get("calibration") or "none"),
                format_func={"none": "Sin calibrar", "sigmoid": "Sigmoide (Platt)",
                             "isotonic": "Isotónica (requiere más datos)"}.get,
                help="Hace que un 0.8 signifique ~80% de casos positivos. Útil si usarás la probabilidad "
                     "(umbral, costos, priorización). Se aplica al modelo final.")
            if new["calibration"] == "none":
                new["calibration"] = None
        new["cluster_features"] = c2.number_input("Clusters como features (0 = no)", 0, 12,
                                                  int(current.get("cluster_features", 0)))
        c2.caption(prep["cluster_reason"])
        st.caption("⚙️ " + prep["scale_reason"])
        st.info("🧩 " + rec["ensemble"]["advice"])
        new["tune_iter"] = st.slider("Iteraciones de búsqueda de hiperparámetros", 5, 60, int(current.get("tune_iter", 20)))

    eng = rec["engine"]
    new["engine"] = st.radio("Motor de entrenamiento", ["native", "pycaret"],
                             index=0 if current.get("engine", eng["default"]) == "native" or "pycaret" not in eng["available"] else 1,
                             format_func={"native": "Nativo (scikit-learn / LightGBM / XGBoost)", "pycaret": "PyCaret"}.get,
                             horizontal=True, disabled=len(eng["available"]) == 1)
    st.caption(eng["reason"])
    new["ignore_features"] = st.multiselect("Ignorar variables", [c for c in p.data().columns if c != p.target],
                                            default=[c for c in current.get("ignore_features", []) if c in p.data().columns])

    c1, c2 = st.columns([0.3, 0.7])
    if c1.button("Guardar estrategia", type="primary", disabled=not models):
        p.set_strategy(new, "Estrategia confirmada por el usuario")
        st.toast("Estrategia guardada", icon="✅")
        st.rerun()
    with c2:
        C.explain_button(p, "estrategia de modelado recomendada",
                         {"models": [(m["name"], m["reason"]) for m in rec["models"] if m["recommended"]],
                          "validation": rec.get("validation"), "metric": rec.get("metric"),
                          "preprocessing": {k: v for k, v in rec.get("preprocessing", {}).items() if "reason" in k}},
                         "strategy")
    if p.strategy:
        st.page_link(st.session_state["pages"]["entrenamiento"], label="Siguiente: entrenar →", icon="🏋️")


# =================================================================== 7. Entrenamiento
def page_entrenamiento():
    p = C.require_project("entrenamiento")
    C.require_target(p)
    st.header("7 · Entrenamiento y comparación")
    if not p.strategy:
        st.warning("Guarda una estrategia en **6 · Estrategia** primero.")
        st.stop()
    st_ = p.strategy
    metric = st_["metric"]
    st.caption(f"Motor: **{st_.get('engine')}** · métrica: **{METRIC_LABELS.get(metric, metric)}** · "
               + (f"validación: {CV_LABELS.get(st_.get('cv_scheme'), st_.get('cv_scheme'))} × {st_.get('folds')} · "
                  f"holdout {int(100 * st_.get('holdout', 0.2))}%" if p.task != "clustering" else f"k ∈ {st_.get('k_range')}"))

    if st.button("▶️ Comparar modelos", type="primary"):
        bar = st.progress(0.0, text="Preparando…")

        def prog(i, n, name):
            bar.progress(min(1.0, i / max(n, 1)), text=f"Entrenando {name} ({i}/{n})")

        try:
            training.compare(p, prog)
            bar.progress(1.0, text="Listo")
        except Exception as exc:
            st.error(f"Error al entrenar: {exc}")
    board = training.last_leaderboard(p)
    if not board:
        st.info("Aún no hay comparación. Pulsa **Comparar modelos**.")
        return
    lb = pd.DataFrame(board)
    st.subheader("Leaderboard (validación cruzada)")
    show = lb[[c for c in ["model_name", "cv_score", "cv_std", "train_score", "fit_seconds", "error"] if c in lb]]
    st.dataframe(show.rename(columns={"model_name": "modelo", "cv_score": f"{metric} (CV)", "cv_std": "desv.",
                                      "train_score": f"{metric} (train)", "fit_seconds": "segundos"}),
                 width="stretch", hide_index=True)
    ok = lb.dropna(subset=["cv_score"])
    if not ok.empty:
        fig = px.bar(ok, x="cv_score", y="model_name", orientation="h", error_x="cv_std" if "cv_std" in ok else None,
                     color="family", title=f"{METRIC_LABELS.get(metric, metric)} por modelo")
        fig.update_layout(template=C.PLOT_TEMPLATE, height=60 + 32 * len(ok),
                          yaxis=dict(autorange="reversed" if metric not in LOWER_IS_BETTER else True))
        st.plotly_chart(fig, width="stretch")
        if p.task != "clustering" and "train_score" in ok and ok["train_score"].notna().any():
            gap = ok.assign(brecha=(ok["train_score"] - ok["cv_score"]).abs())
            worst = gap.sort_values("brecha", ascending=False).iloc[0]
            if worst["brecha"] > 0.1 * abs(worst["cv_score"] or 1):
                st.caption(f"⚠️ {worst['model_name']} muestra brecha train/CV de {worst['brecha']:.3f}: posible sobreajuste.")

    st.subheader("Modelo final")
    if p.task == "clustering":
        opts = [f"{r['model_key']}|{r['k']}" for r in board]
        choice = st.selectbox("Configuración", opts, format_func=lambda s: next(r["model_name"] for r in board
                                                                              if f"{r['model_key']}|{r['k']}" == s))
        if st.button("Entrenar segmentación final", type="primary"):
            key, k = choice.split("|")
            with st.spinner("Entrenando…"):
                run = training.finalize(p, key, k=int(k))
            st.success(f"Run {run['run_id']} · silhouette {run['holdout_score']}")
    else:
        adv = recommend.compare_advice(board, metric)
        (st.success if adv["ensemble"] else st.info)("🧩 " + adv["reason"])
        keys = [r["model_key"] for r in board if r.get("cv_score") is not None]
        mode = st.radio("Tipo", ["Un modelo", "Ensamble"], horizontal=True,
                        index=1 if adv["ensemble"] else 0)
        if mode == "Un modelo":
            key = st.selectbox("Modelo", keys, format_func=lambda k: MODELS[k]["name"])
            tune = st.checkbox("Ajustar hiperparámetros (búsqueda aleatoria)", value=True,
                               disabled=not MODELS[key]["space"])
            members = None
        else:
            members = st.multiselect("Modelos a combinar", [k for k in keys if k != "dummy"],
                                     default=adv["members"] if adv["ensemble"] else [k for k in keys if k != "dummy"][:2],
                                     format_func=lambda k: MODELS[k]["name"])
            new_type = st.radio("Método", ["voting", "stacking"], horizontal=True,
                                index=0 if p.strategy.get("ensemble_type", "voting") == "voting" else 1)
            if new_type != p.strategy.get("ensemble_type", "voting"):
                p.set_strategy({**p.strategy, "ensemble_type": new_type}, f"Ensamble: {new_type}")
            key, tune = "ensemble", False
        if st.button("🏁 Entrenar y evaluar en holdout", type="primary", disabled=(mode == "Ensamble" and len(members or []) < 2)):
            bar = st.progress(0.0)
            try:
                run = training.finalize(p, key, tune=tune, members=members,
                                        progress=lambda i, n, s: bar.progress(i / n, text=s))
                bar.progress(1.0, text="Listo")
                st.success(f"✅ {run['model_name']} · {metric} CV={run['cv_score']} · holdout={run['holdout_score']}")
                st.page_link(st.session_state["pages"]["explicabilidad"], label="Ver explicación del modelo →", icon="🔬")
            except Exception as exc:
                st.error(f"Error: {exc}")

    runs = explain.compare_runs(p.id)
    if not runs.empty:
        st.subheader("Historial de corridas")
        st.dataframe(runs, width="stretch", hide_index=True)
        if len(runs) > 1:
            fig = px.scatter(runs.iloc[::-1].reset_index(drop=True).reset_index(), x="index", y="holdout",
                             color="modelo", symbol="motor", hover_data=["run_id"], title="Holdout por corrida")
            st.plotly_chart(fig.update_layout(template=C.PLOT_TEMPLATE, height=320, xaxis_title="corrida #"),
                            width="stretch")


# =================================================================== 8. Explicabilidad
def page_explicabilidad():
    p = C.require_project("explicabilidad")
    C.require_target(p)
    st.header("8 · Explicabilidad y diagnóstico")
    runs = tracking.list_runs(p.id)
    if not runs:
        st.info("Entrena un modelo en **7 · Entrenamiento**.")
        st.stop()
    ids = [r["run_id"] for r in runs]
    default = ids.index(p.best_run_id) if p.best_run_id in ids else 0
    rid = st.selectbox("Corrida", ids, index=default,
                       format_func=lambda i: next(f"{r['model_name']} · {r['primary_metric']}={r['holdout_score']} · {r['ts']}"
                                                  + (" ⭐" if i == p.best_run_id else "") for r in runs if r["run_id"] == i))
    run = tracking.get_run(rid)
    hold = run["metrics"].get("holdout", {})
    cols = st.columns(min(6, max(1, len(hold))))
    for c, (k, v) in zip(cols, list(hold.items())[:6]):
        c.metric(METRIC_LABELS.get(k, k), f"{v:.4g}")

    if run["task"] == "clustering":
        prof = run["metrics"].get("cluster_profile", {})
        st.subheader("Perfil de segmentos")
        st.bar_chart(pd.Series(prof.get("sizes", {}), name="tamaño"))
        if prof.get("numeric_means"):
            means = pd.DataFrame(prof["numeric_means"]).T
            z = (means - means.mean()) / means.std(ddof=0).replace(0, 1)
            st.plotly_chart(px.imshow(z, text_auto=".2f", color_continuous_scale="RdBu_r",
                                      title="Media por segmento (z-score)").update_layout(height=420),
                            width="stretch")
            st.dataframe(means, width="stretch")
        C.explain_button(p, "perfil de segmentos de clustering", prof, f"clu_{rid}")
        return

    c1, c2 = st.columns(2)
    m = run["metrics"]
    with c1:
        if "confusion_matrix" in m:
            spec = run["spec"]
            bundle_classes = None
            try:
                bundle_classes = training.load_bundle(run).get("classes")
            except Exception:
                pass
            labels = [f"«{c}»" for c in (bundle_classes or [str(i) for i in range(len(m["confusion_matrix"]))])]
            fig = px.imshow(m["confusion_matrix"], x=labels, y=labels, text_auto=True,
                            labels=dict(x="Predicho", y="Real"), color_continuous_scale="Blues",
                            title="Matriz de confusión (holdout)")
            fig.update_xaxes(type="category").update_yaxes(type="category")
            st.plotly_chart(fig.update_layout(height=380), width="stretch")
        if "residuals" in m:
            r = pd.DataFrame(m["residuals"])
            fig = px.scatter(r, x="y_true", y="y_pred", opacity=0.6, title="Real vs predicho (holdout)")
            lo, hi = r.min().min(), r.max().max()
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="ideal", line=dict(dash="dash")))
            st.plotly_chart(fig.update_layout(template=C.PLOT_TEMPLATE, height=380), width="stretch")
    with c2:
        if "roc_curve" in m:
            rc = m["roc_curve"]
            fig = px.area(x=rc["fpr"], y=rc["tpr"], labels=dict(x="FPR", y="TPR"),
                          title=f"Curva ROC (AUC={hold.get('roc_auc', 0):.3f})")
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash"))
            st.plotly_chart(fig.update_layout(template=C.PLOT_TEMPLATE, height=380), width="stretch")
        if "residuals" in m:
            r = pd.DataFrame(m["residuals"])
            r["residuo"] = r["y_true"] - r["y_pred"]
            st.plotly_chart(px.histogram(r, x="residuo", title="Distribución de residuos")
                            .update_layout(template=C.PLOT_TEMPLATE, height=380), width="stretch")

    if m.get("threshold_curve"):
        _threshold_section(p, run)
    if m.get("calibration"):
        _calibration_section(run, m["calibration"])

    st.subheader("SHAP: ¿qué variables mueven las predicciones?")
    sh = _cached_shap(rid)
    if "error" in sh:
        st.warning(f"No se pudo calcular SHAP: {sh['error']}")
        sh = None
    else:
        c1, c2 = st.columns(2)
        with c1:
            bc = pd.DataFrame(sh["by_column"]).head(20)
            st.plotly_chart(C.figure_bar_h(bc, "importance", "column", "Importancia por variable original (|SHAP| medio)"),
                            width="stretch")
        with c2:
            bw = sh["beeswarm"]
            rows = []
            vals = np.array(bw["values"], dtype=float)
            shp = np.array(bw["shap"], dtype=float)
            for j, f in enumerate(bw["features"][:12]):
                v = vals[:, j]
                rng = (np.nanmax(v) - np.nanmin(v)) or 1
                for i in range(len(v)):
                    rows.append({"feature": f.split("__", 1)[-1], "shap": shp[i, j], "valor (normalizado)": (v[i] - np.nanmin(v)) / rng})
            fig = px.strip(pd.DataFrame(rows), x="shap", y="feature", color="valor (normalizado)",
                           title="Impacto por observación (beeswarm)")
            fig.update_traces(marker=dict(size=4, opacity=0.6))
            fig.update_yaxes(autorange="reversed")  # most important feature on top
            st.plotly_chart(fig.update_layout(template=C.PLOT_TEMPLATE, height=460, showlegend=False),
                            width="stretch")
        st.caption(f"Método SHAP: {sh['method']} · {sh['n_rows']} filas del holdout"
                   + (f" · clase explicada: {sh['explained_class']}" if sh.get("explained_class") else ""))

    st.subheader("Diagnóstico y próximos pasos")
    diags = explain.diagnostics(rid, sh)
    for i, d in enumerate(diags):
        with st.container(border=True):
            c1, c2 = st.columns([0.75, 0.25])
            c1.markdown(f"{C.severity_badge(d['severity'], {'crítico': 90, 'alto': 70, 'medio': 50, 'bajo': 20}[d['severity']])}"
                        f" &nbsp; **{d['title']}**", unsafe_allow_html=True)
            c1.caption(d["detail"])
            act = d.get("action")
            if act and c2.button(act["label"], key=f"diag_{rid}_{i}", width="stretch"):
                with st.spinner("Aplicando y re-entrenando…"):
                    try:
                        if act["type"] in ("feature_step", "strategy"):
                            C.apply_action(p, act, f"Diagnóstico: {d['title']}")
                        members = run["spec"].get("members")
                        new = training.finalize(p, run["model_key"], tune=act.get("tune", False), members=members)
                        st.success(f"Nueva corrida: {new['primary_metric']} holdout {run['holdout_score']} → {new['holdout_score']}")
                    except Exception as exc:
                        st.error(str(exc))
    C.explain_button(p, "explicación del modelo (SHAP + diagnóstico)",
                     {"model": run["model_name"], "holdout": hold,
                      "top_variables": (sh or {}).get("by_column", [])[:10],
                      "diagnostics": [{k: d[k] for k in ("title", "detail")} for d in diags]}, f"shap_{rid}")
    st.page_link(st.session_state["pages"]["exportar"], label="Siguiente: exportar a producción →", icon="📦")


def _calibration_section(run: dict, cal: dict) -> None:
    st.subheader("Calibración de probabilidades")
    method = (run["spec"].get("model") or {}).get("calibration")
    st.caption("Si el modelo dice 0.7, ¿ocurre ~70% de las veces? Puntos sobre la diagonal = probabilidades "
               "confiables. " + (f"Modelo calibrado con **{method}**." if method else "Modelo sin calibrar."))
    c1, c2 = st.columns([0.6, 0.4])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"),
                             name="perfecta"))
    fig.add_trace(go.Scatter(x=cal["prob_pred"], y=cal["prob_true"], mode="lines+markers", name="modelo",
                             text=[f"n={n}" for n in cal["counts"]]))
    fig.update_layout(template=C.PLOT_TEMPLATE, height=320, xaxis_title="probabilidad predicha",
                      yaxis_title="frecuencia observada", margin=dict(l=10, r=10, t=10, b=10))
    c1.plotly_chart(fig, width="stretch")
    c2.metric("Brier (menor es mejor)", f"{cal['brier']:.4f}")
    c2.metric("ECE: error de calibración", f"{cal['ece']:.3f}")
    c2.caption("ECE < 0.05 suele ser suficiente. Si es mayor, el diagnóstico propone calibrar y re-entrenar.")


def _threshold_section(p: Project, run: dict) -> None:
    m = run["metrics"]
    curve = pd.DataFrame(m["threshold_curve"])
    current = run["spec"]["model"].get("threshold")
    st.subheader("Umbral de decisión")
    st.caption("Por defecto se predice la clase positiva cuando su probabilidad ≥ 0.5. Mover el umbral cambia el "
               "equilibrio entre precisión (menos falsas alarmas) y recall (detectar más positivos).")
    c1, c2 = st.columns([0.6, 0.4])
    with c1:
        long = curve.melt(id_vars="threshold", value_vars=["precision", "recall", "f1", "positive_rate"],
                          var_name="métrica", value_name="valor")
        fig = px.line(long, x="threshold", y="valor", color="métrica", markers=True)
        thr = c2.slider("Umbral", 0.05, 0.95, float(current or m.get("best_f1_threshold", 0.5)), 0.05,
                        key=f"thr_{run['run_id']}")
        fig.add_vline(x=thr, line_dash="dash")
        st.plotly_chart(fig.update_layout(template=C.PLOT_TEMPLATE, height=320), width="stretch")
    row = curve.iloc[(curve["threshold"] - thr).abs().argmin()]
    c2.metric("Precisión", f"{row['precision']:.3f}")
    c2.metric("Recall", f"{row['recall']:.3f}")
    c2.metric("% predicho positivo", f"{100 * row['positive_rate']:.1f}%")
    c2.caption(f"Mejor F1 en umbral {m.get('best_f1_threshold')} · umbral guardado: {current if current is not None else '0.5 (por defecto)'}")
    if c2.button("Guardar umbral en el modelo", key=f"save_thr_{run['run_id']}"):
        res = training.set_threshold(p, run["run_id"], thr)
        st.toast(f"Umbral {res['threshold']} guardado (se usa en predicción y en la exportación)", icon="✅")
        st.rerun()


@st.cache_data(show_spinner="Calculando SHAP…", max_entries=16)
def _cached_shap(rid: str) -> dict:
    try:
        return explain.shap_values(rid)
    except Exception as exc:
        return {"error": str(exc)}


# =================================================================== 9. Exportar
def page_exportar():
    p = C.require_project("exportar")
    st.header("9 · Exportar a producción")
    runs = tracking.list_runs(p.id)
    if not runs:
        st.info("Entrena un modelo primero.")
        st.stop()
    ids = [r["run_id"] for r in runs]
    rid = st.selectbox("Corrida a exportar", ids, index=ids.index(p.best_run_id) if p.best_run_id in ids else 0,
                       format_func=lambda i: next(f"{r['model_name']} · {r['primary_metric']}={r['holdout_score']}"
                                                  + (" ⭐" if i == p.best_run_id else "") for r in runs if r["run_id"] == i))
    run = tracking.get_run(rid)
    from eddie.agents import explain as ex
    from eddie.llm import advisor

    if C.jev_on():
        try:
            findings = ex.diagnostics(rid)
        except Exception:
            findings = []
        rd = C.jev_advice(advisor.export_readiness, p, run, findings)
        if rd:
            msg = (f"🧭 **Jev:** {rd['label']} (puntaje {rd['score']:.1f}/2, confianza {rd['confidence']:.0%})."
                   + ("" if rd["level"] >= 2 else " Revisa el diagnóstico del paso 8 antes de desplegar."))
            (st.success if rd["level"] >= 2 else st.warning if rd["level"] == 1 else st.error)(msg)
    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.markdown("**Proyecto Kedro**\n\nPipelines de procesamiento, entrenamiento e inferencia, listos para "
                    "`kedro run`.")
        if st.button("Generar proyecto Kedro", type="primary"):
            try:
                from eddie import exporter

                st.session_state[f"kedro_{rid}"] = str(exporter.export_kedro(p, rid))
            except Exception as exc:
                st.error(f"Error: {exc}")
        z = st.session_state.get(f"kedro_{rid}")
        if z:
            with open(z, "rb") as fh:
                st.download_button("⬇️ Descargar .zip", fh.read(), file_name=z.replace("\\", "/").rsplit("/", 1)[-1])
    with c2, st.container(border=True):
        st.markdown("**Modelo entrenado**\n\nBundle joblib: pipeline + spec + clases + pasos de features.")
        with open(run["artifact"], "rb") as fh:
            st.download_button("⬇️ Descargar .joblib", fh.read(), file_name=f"{rid}.joblib")
    with c3, st.container(border=True):
        st.markdown("**Reporte**\n\nInsights, decisiones, métricas y SHAP en Markdown.")
        try:
            from eddie import report

            md = report.build_markdown(p, rid)
            st.download_button("⬇️ Descargar reporte .md", md.encode("utf-8"), file_name=f"{p.id}-reporte.md")
        except Exception as exc:
            st.caption(f"Reporte no disponible: {exc}")
    st.subheader("Cómo usar el modelo en producción")
    st.code(f"""# 1) proyecto Kedro exportado
unzip {p.id}-kedro.zip && cd {p.id.replace('-', '_')}_pipeline
pip install -r requirements.txt
kedro run                              # re-entrena con los mismos pasos y modelo
kedro run --pipeline inference         # puntúa data/05_model_input/new_data.parquet

# 2) o directamente con el bundle
import joblib, polars as pl
from features import apply_steps        # runtime copiado en el proyecto
from modeling import predict
b = joblib.load("{rid}.joblib")
df = apply_steps(pl.read_csv("nuevos.csv"), b["feature_steps"], mode="inference").to_pandas()
print(predict(b, df).head())""", language="bash")


# =================================================================== Bitácora
def page_bitacora():
    p = C.current_project()
    if p is None:
        st.info("Abre un proyecto primero.")
        st.stop()
    st.header("📜 Bitácora de decisiones")
    st.caption("Cada cambio queda registrado: quién (usuario, EDDIE o el LLM), qué y por qué.")
    decs = tracking.list_decisions(p.id)
    df = pd.DataFrame([{k: d[k] for k in ("ts", "step", "actor", "action", "rationale")} for d in decs])
    if df.empty:
        st.caption("Sin decisiones aún.")
        return
    actors = st.multiselect("Actor", sorted(df["actor"].unique()), default=sorted(df["actor"].unique()))
    st.dataframe(df[df["actor"].isin(actors)], width="stretch", hide_index=True, height=480)
    st.download_button("⬇️ Exportar JSON", json.dumps(decs, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
                       file_name=f"{p.id}-decisiones.json")
