"""
dashboard.py
============
EP3 · IE2, IE4, IE5 - Dashboard de observabilidad del agente FutPlayers.cl.

Ejecución: streamlit run dashboard.py

Lee logs/interacciones.jsonl (generado por src/9_observabilidad.py vía
scripts/generar_trafico_prueba.py) y logs/resumen_metricas.json
(generado por src/10_analisis_logs.py) para mostrar métricas de
latencia, errores, precisión y trazabilidad de las interacciones.
"""

import sys
import json
import importlib.util
from pathlib import Path

import streamlit as st
import pandas as pd

BASE_DIR = Path(__file__).parent
SRC_DIR = BASE_DIR / "src"
LOGS_DIR = BASE_DIR / "logs"


def _importar_modulo(nombre_archivo: str, alias: str):
    ruta = SRC_DIR / nombre_archivo
    spec = importlib.util.spec_from_file_location(alias, ruta)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


_m10 = _importar_modulo("10_analisis_logs.py", "src_10_analisis_logs")
cargar_interacciones = _m10.cargar_interacciones
analizar = _m10.analizar

st.set_page_config(page_title="FutPlayers.cl — Observabilidad", page_icon="📊", layout="wide")

st.markdown("""
<style>
    .titulo-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        color: white; padding: 20px 24px; border-radius: 12px; margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="titulo-header">
    <h2>📊 FutPlayers.cl — Panel de Observabilidad</h2>
    <p style="margin:0; opacity:0.85;">Métricas de ejecución, trazabilidad y errores del agente conversacional</p>
</div>
""", unsafe_allow_html=True)

if st.button("🔄 Refrescar datos"):
    st.rerun()

registros = cargar_interacciones()

if not registros:
    st.warning(
        "No hay interacciones registradas todavía.\n\n"
        "Corre primero:\n\n"
        "```bash\npython scripts/generar_trafico_prueba.py\n```"
    )
    st.stop()

resumen = analizar(registros)
df = pd.DataFrame(registros)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp")

# ── Tarjetas resumen ─────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Interacciones totales", resumen["n_interacciones"])
col2.metric("Latencia promedio", f"{resumen['latencia_promedio_ms']:.0f} ms")
col3.metric("Tasa de error", f"{resumen['tasa_error_pct']:.1f}%")
precision_txt = (
    f"{resumen['context_precision_promedio']:.0%}"
    if resumen.get("context_precision_promedio") is not None else "N/D"
)
col4.metric("Precisión promedio (context precision)", precision_txt)

st.divider()

# ── Latencia en el tiempo ────────────────────────────────────
st.markdown("### ⏱️ Latencia en el tiempo")
st.line_chart(df.set_index("timestamp")["latencia_total_ms"])

col_a, col_b = st.columns(2)

with col_a:
    st.markdown("### 📈 Distribución de latencias")
    st.bar_chart(df["latencia_total_ms"].round(-2).value_counts().sort_index())

with col_b:
    st.markdown("### 🔀 Prompt normal vs. Chain-of-Thought")
    conteo_cot = df["uso_cot"].map({True: "Chain-of-Thought", False: "Normal"}).value_counts()
    st.bar_chart(conteo_cot)
    st.caption(
        f"Latencia promedio con CoT: {resumen['latencia_promedio_con_cot_ms']} ms · "
        f"sin CoT: {resumen['latencia_promedio_sin_cot_ms']} ms"
    )

st.divider()

# ── Cuellos de botella / trazabilidad ────────────────────────
st.markdown("### 🔍 Trazabilidad y posibles cuellos de botella")
c1, c2 = st.columns(2)
c1.metric(
    "Interacciones sin documentos recuperados",
    resumen["n_sin_documentos_recuperados"],
    help="Preguntas donde el retriever no encontró contexto relevante en el catálogo/políticas.",
)
c2.metric("p95 de latencia", f"{resumen['latencia_p95_ms']:.0f} ms")

if resumen["top_5_mas_lentas"]:
    st.markdown("**Top 5 preguntas más lentas:**")
    st.table(pd.DataFrame(resumen["top_5_mas_lentas"]))

st.divider()

# ── Tabla filtrable de interacciones ─────────────────────────
st.markdown("### 📋 Últimas interacciones")
solo_errores = st.checkbox("Mostrar solo interacciones con error")
df_tabla = df[df["error"] == True] if solo_errores else df  # noqa: E712
df_tabla_vista = df_tabla[
    ["timestamp", "pregunta", "uso_cot", "latencia_total_ms",
     "n_docs_recuperados", "error", "error_mensaje"]
].sort_values("timestamp", ascending=False)
st.dataframe(df_tabla_vista, use_container_width=True, hide_index=True)

st.caption(
    "Datos leídos desde logs/interacciones.jsonl · "
    "Resumen recalculado desde src/10_analisis_logs.py"
)
