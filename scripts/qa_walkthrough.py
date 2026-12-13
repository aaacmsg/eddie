"""Visual QA: walk the EDDIE flow in headless Chromium and screenshot each step.

Run the app on the host (streamlit run app.py --server.address 0.0.0.0), then:

    docker run --rm --add-host=host.docker.internal:host-gateway -v "$PWD/scripts:/qa" \
        mcr.microsoft.com/playwright/python:v1.49.1-noble \
        sh -c "pip install -q playwright==1.49.1 && mkdir -p /qa/shots && python /qa/qa_walkthrough.py"

Screenshots land in scripts/shots/ (git-ignored).
"""
import sys
import time

from playwright.sync_api import sync_playwright

BASE = "http://host.docker.internal:8501"
OUT = "/qa/shots"
only = sys.argv[1:]  # optional list of step names


def settle(pg, timeout=240):
    time.sleep(1.5)
    t0 = time.time()
    while time.time() - t0 < timeout:
        running = pg.locator('[data-testid="stStatusWidget"]').count()
        if not running:
            break
        time.sleep(1)
    time.sleep(1.5)


def shot(pg, name):
    pg.screenshot(path=f"{OUT}/{name}.png", full_page=True)
    print("shot", name, flush=True)


def nav(pg, label):
    pg.locator('[data-testid="stSidebarNav"]').get_by_text(label, exact=True).click()
    settle(pg)


def section(pg, label):
    """EDA sections are a segmented control (only the chosen one is computed)."""
    pg.locator('[data-testid="stButtonGroup"] button', has_text=label.split(" ", 1)[-1]).first.click()


def click_button(pg, name, timeout=600):
    pg.get_by_role("button", name=name).first.click()
    settle(pg, timeout)


with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1600, "height": 1000})
    pg.goto(BASE)
    settle(pg)
    shot(pg, "00_home")
    pg.get_by_role("tab", name="🧪 Ejemplos").click()
    settle(pg)
    click_button(pg, "Usar este ejemplo")
    shot(pg, "01_ingesta")

    nav(pg, "2 · Objetivo")
    shot(pg, "02_objetivo_sugerencia")
    click_button(pg, "Confirmar objetivo")
    shot(pg, "02_objetivo")

    nav(pg, "3 · EDA")
    shot(pg, "03_eda_tablero")
    for tab, name in [("📋 Dataset", "dataset"), ("🔬 Columna", "columna"), ("🧮 Grupos", "grupos"),
                      ("📍 Outliers", "outliers"), ("🧩 Segmentos", "segmentos"), ("🧹 Limpieza", "limpieza"),
                      ("🎯 Objetivo", "objetivo")]:
        section(pg, tab)
        settle(pg, 300)
        shot(pg, f"03_eda_{name}")
    # pin two analyses and answer one cleaning recommendation, then look at the board
    section(pg, "📍 Outliers")
    settle(pg)
    click_button(pg, "📌 Fijar en el tablero")
    section(pg, "🧹 Limpieza")
    settle(pg)
    click_button(pg, "✅ Sí, aplicar")
    section(pg, "📌 Tablero")
    settle(pg, 300)
    shot(pg, "03_eda_tablero_lleno")

    nav(pg, "4 · Insights")
    shot(pg, "04_insights")
    for _ in range(3):  # apply leakage / id / constant drops
        btn = pg.get_by_role("button", name="Eliminar columna")
        if btn.count():
            btn.first.click()
            settle(pg)
    shot(pg, "04_insights_after")

    nav(pg, "5 · Features")
    shot(pg, "05_features")
    b_apply = pg.get_by_role("button", name="Aplicar", exact=False)
    if b_apply.count():
        b_apply.first.click()
        settle(pg)
    shot(pg, "05_features_after")

    nav(pg, "6 · Estrategia")
    shot(pg, "06_estrategia")
    click_button(pg, "Guardar estrategia")

    nav(pg, "7 · Entrenamiento")
    click_button(pg, "▶️ Comparar modelos", 900)
    shot(pg, "07_leaderboard")
    click_button(pg, "🏁 Entrenar y evaluar en holdout", 900)
    shot(pg, "07_final")

    nav(pg, "8 · Explicabilidad")
    settle(pg, 300)
    shot(pg, "08_explicabilidad")
    for i, anchor in enumerate(["Umbral de decisión", "SHAP: ¿qué variables", "Diagnóstico y próximos pasos",
                                "Calibración de probabilidades"]):
        loc = pg.get_by_text(anchor).first
        if loc.count():
            loc.scroll_into_view_if_needed()
            time.sleep(1)
            shot(pg, f"08_{chr(98 + i)}")

    nav(pg, "9 · Exportar")
    click_button(pg, "Generar proyecto Kedro", 300)
    shot(pg, "09_exportar")

    nav(pg, "Bitácora de decisiones")
    shot(pg, "10_bitacora")

    # assistant chat
    nav(pg, "3 · EDA")
    box = pg.get_by_placeholder("Escribe a EDDIE…")
    box.fill("¿Cuál es la tasa de abandono por tipo de contrato?")
    box.press("Enter")
    t0 = time.time()
    while time.time() - t0 < 900:  # wait for the finished reply (2 messages, nothing running)
        done = pg.locator('[data-testid="stChatMessage"]').count() >= 2 and \
            pg.get_by_text("Pensando…").count() == 0 and pg.get_by_text("Ejecutando").count() == 0
        if done:
            break
        time.sleep(3)
    settle(pg, 300)
    shot(pg, "11_chat")
    b.close()
