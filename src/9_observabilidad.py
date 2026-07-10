"""
src/9_observabilidad.py
========================
EP3 · IE1, IE2 - Instrumentación de observabilidad sobre el agente ya existente.

Este módulo NO modifica FutPlayersAgent (src/4_agente.py). Envuelve una
instancia ya creada y mide, por cada interacción:
  - latencia del retriever, latencia del LLM y latencia total (ms)
  - número de documentos recuperados
  - si la pregunta activó el prompt Chain-of-Thought (CoT)
  - si la interacción terminó en error (y el mensaje de error)
  - precisión (context precision) contra un set de palabras clave, cuando
    la pregunta coincide con el dataset de evaluación de src/5_evaluacion.py

Cada interacción se registra como una línea JSON en logs/interacciones.jsonl
(formato JSONL: un objeto JSON por línea, fácil de leer incrementalmente).
"""

import os
import sys
import json
import time
import difflib
import importlib.util
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).parent.parent
LOGS_DIR = BASE_DIR / "logs"
LOG_INTERACCIONES = LOGS_DIR / "interacciones.jsonl"


def _importar_modulo(nombre_archivo: str, alias: str):
    ruta = Path(__file__).parent / nombre_archivo
    spec = importlib.util.spec_from_file_location(alias, ruta)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


_m4 = _importar_modulo("4_agente.py", "src_4_agente")
_m5 = _importar_modulo("5_evaluacion.py", "src_5_evaluacion")

requiere_cot = _m4.requiere_cot
DATASET_EVALUACION = _m5.DATASET_EVALUACION
calcular_context_precision = _m5.calcular_context_precision
calcular_context_recall = _m5.calcular_context_recall


def _asegurar_logs_dir():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def registrar_interaccion(registro: dict) -> None:
    """Agrega una línea JSON al log de interacciones (append-only)."""
    _asegurar_logs_dir()
    with open(LOG_INTERACCIONES, "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")


def _buscar_palabras_clave(pregunta: str) -> list | None:
    """Si la pregunta coincide (aprox.) con el dataset de evaluación,
    devuelve sus palabras clave para poder calcular precisión/recall."""
    for caso in DATASET_EVALUACION:
        if caso["pregunta"].strip().lower() == pregunta.strip().lower():
            return caso["palabras_clave"]
    return None


class AgenteInstrumentado:
    """
    Envuelve un FutPlayersAgent ya inicializado para medir latencias,
    errores y precisión sin tocar su código interno.

    Uso:
        agente = FutPlayersAgent()
        agente_obs = AgenteInstrumentado(agente)
        respuesta = agente_obs.responder("¿Tienen polera del Real Madrid?")
    """

    def __init__(self, agente):
        self.agente = agente
        self._latencia_retriever_ms = 0.0
        self._n_docs_recuperados = 0

        # Envolvemos retriever.invoke para medir su latencia y nº de docs,
        # sin modificar src/3_rag_pipeline.py ni src/4_agente.py.
        self._retriever_invoke_original = agente.retriever.invoke

        def _retriever_invoke_medido(*args, **kwargs):
            t0 = time.perf_counter()
            docs = self._retriever_invoke_original(*args, **kwargs)
            self._latencia_retriever_ms = (time.perf_counter() - t0) * 1000
            self._n_docs_recuperados = len(docs) if docs else 0
            return docs

        agente.retriever.invoke = _retriever_invoke_medido

    def responder(self, pregunta: str) -> str:
        uso_cot = requiere_cot(pregunta)
        error = False
        error_mensaje = None
        respuesta = ""

        self._latencia_retriever_ms = 0.0
        self._n_docs_recuperados = 0

        t0 = time.perf_counter()
        try:
            respuesta = self.agente.responder(pregunta)
        except Exception as e:
            error = True
            error_mensaje = f"{type(e).__name__}: {e}"
        latencia_total_ms = (time.perf_counter() - t0) * 1000
        latencia_llm_ms = max(latencia_total_ms - self._latencia_retriever_ms, 0.0)

        precision = None
        recall = None
        palabras_clave = _buscar_palabras_clave(pregunta)
        if palabras_clave is not None and not error:
            # Recalculamos con el retriever ya envuelto (no cuesta latencia
            # adicional relevante, son operaciones locales sobre el mismo
            # índice vectorial).
            try:
                docs = self.agente.retriever.invoke(pregunta)
                precision = calcular_context_precision(docs, palabras_clave)
                recall = calcular_context_recall(docs, palabras_clave)
            except Exception:
                pass

        registro = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pregunta": pregunta,
            "respuesta_preview": (respuesta or "")[:200],
            "uso_cot": uso_cot,
            "latencia_retriever_ms": round(self._latencia_retriever_ms, 2),
            "latencia_llm_ms": round(latencia_llm_ms, 2),
            "latencia_total_ms": round(latencia_total_ms, 2),
            "n_docs_recuperados": self._n_docs_recuperados,
            "context_precision": precision,
            "context_recall": recall,
            "error": error,
            "error_mensaje": error_mensaje,
            "tokens_input": None,   # LangChain ChatOpenAI no expone usage_metadata
            "tokens_output": None,  # de forma directa en .content; se deja en null.
        }
        registrar_interaccion(registro)

        if error:
            raise RuntimeError(error_mensaje)
        return respuesta


def medir_consistencia(agente_instrumentado: "AgenteInstrumentado", pregunta: str, n_repeticiones: int = 3) -> dict:
    """
    IE1 - Métrica de consistencia.
    Ejecuta la misma pregunta N veces y mide qué tan similares son las
    respuestas entre sí (proxy de consistencia del agente ante la misma
    entrada). Se usa similitud de secuencias de texto (difflib) como
    aproximación simple y sin dependencias extra; 1.0 = respuestas
    idénticas, 0.0 = completamente distintas.
    """
    respuestas = []
    for _ in range(n_repeticiones):
        try:
            respuestas.append(agente_instrumentado.responder(pregunta))
        except RuntimeError as e:
            respuestas.append(f"[ERROR] {e}")

    similitudes = []
    for i in range(len(respuestas)):
        for j in range(i + 1, len(respuestas)):
            ratio = difflib.SequenceMatcher(None, respuestas[i], respuestas[j]).ratio()
            similitudes.append(ratio)

    consistencia = round(sum(similitudes) / len(similitudes), 3) if similitudes else 0.0

    registro = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tipo": "medicion_consistencia",
        "pregunta": pregunta,
        "n_repeticiones": n_repeticiones,
        "consistencia_promedio": consistencia,
        "respuestas": respuestas,
    }
    _asegurar_logs_dir()
    with open(LOGS_DIR / "consistencia.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")

    return registro


if __name__ == "__main__":
    print("Este módulo se usa importado. Ejemplo rápido:\n")
    print("  from src.9_observabilidad import AgenteInstrumentado  (via importlib, ver scripts/generar_trafico_prueba.py)")
