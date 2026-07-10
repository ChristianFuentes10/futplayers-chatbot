"""
src/10_analisis_logs.py
=========================
EP3 · IE3, IE4 - Análisis de registros y trazabilidad.

Lee logs/interacciones.jsonl (generado por src/9_observabilidad.py),
calcula estadísticos agregados y detecta posibles cuellos de botella o
puntos de falla. Guarda el resumen en logs/resumen_metricas.json para
que dashboard.py no tenga que recalcular todo en cada refresco.
"""

import json
import statistics
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).parent.parent
LOGS_DIR = BASE_DIR / "logs"
LOG_INTERACCIONES = LOGS_DIR / "interacciones.jsonl"
RESUMEN_PATH = LOGS_DIR / "resumen_metricas.json"


def cargar_interacciones() -> list[dict]:
    if not LOG_INTERACCIONES.exists():
        return []
    registros = []
    with open(LOG_INTERACCIONES, "r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if linea:
                registros.append(json.loads(linea))
    return registros


def _percentil(valores: list[float], p: float) -> float:
    if not valores:
        return 0.0
    valores_ordenados = sorted(valores)
    k = (len(valores_ordenados) - 1) * (p / 100)
    f, c = int(k), min(int(k) + 1, len(valores_ordenados) - 1)
    if f == c:
        return valores_ordenados[f]
    return valores_ordenados[f] + (valores_ordenados[c] - valores_ordenados[f]) * (k - f)


def analizar(registros: list[dict]) -> dict:
    if not registros:
        return {
            "n_interacciones": 0,
            "mensaje": "No hay interacciones registradas todavía. "
                       "Corre scripts/generar_trafico_prueba.py primero.",
        }

    n = len(registros)
    latencias = [r["latencia_total_ms"] for r in registros if r.get("latencia_total_ms") is not None]
    errores = [r for r in registros if r.get("error")]
    sin_docs = [r for r in registros if r.get("n_docs_recuperados", 0) == 0]
    con_cot = [r for r in registros if r.get("uso_cot")]
    sin_cot = [r for r in registros if not r.get("uso_cot")]
    precisiones = [r["context_precision"] for r in registros if r.get("context_precision") is not None]

    def stats_latencia(lista):
        vals = [r["latencia_total_ms"] for r in lista if r.get("latencia_total_ms") is not None]
        if not vals:
            return None
        return round(statistics.mean(vals), 2)

    resumen = {
        "n_interacciones": n,
        "latencia_promedio_ms": round(statistics.mean(latencias), 2) if latencias else None,
        "latencia_p50_ms": round(_percentil(latencias, 50), 2) if latencias else None,
        "latencia_p95_ms": round(_percentil(latencias, 95), 2) if latencias else None,
        "latencia_p99_ms": round(_percentil(latencias, 99), 2) if latencias else None,
        "tasa_error_pct": round(100 * len(errores) / n, 2),
        "n_errores": len(errores),
        "n_sin_documentos_recuperados": len(sin_docs),
        "pct_sin_documentos_recuperados": round(100 * len(sin_docs) / n, 2),
        "latencia_promedio_con_cot_ms": stats_latencia(con_cot),
        "latencia_promedio_sin_cot_ms": stats_latencia(sin_cot),
        "n_con_cot": len(con_cot),
        "n_sin_cot": len(sin_cot),
        "context_precision_promedio": round(statistics.mean(precisiones), 2) if precisiones else None,
        "top_5_mas_lentas": sorted(
            [
                {"pregunta": r["pregunta"], "latencia_total_ms": r["latencia_total_ms"]}
                for r in registros if r.get("latencia_total_ms") is not None
            ],
            key=lambda x: x["latencia_total_ms"],
            reverse=True,
        )[:5],
        "errores_detalle": [
            {"pregunta": r["pregunta"], "error_mensaje": r.get("error_mensaje")}
            for r in errores
        ][:10],
    }
    return resumen


def imprimir_hallazgos(resumen: dict) -> None:
    if resumen.get("n_interacciones", 0) == 0:
        print("⚠️  " + resumen["mensaje"])
        return

    print("=" * 60)
    print("📊 RESUMEN DE OBSERVABILIDAD")
    print("=" * 60)
    print(f"Interacciones analizadas: {resumen['n_interacciones']}")
    print(f"Latencia promedio: {resumen['latencia_promedio_ms']} ms "
          f"(p50={resumen['latencia_p50_ms']} · p95={resumen['latencia_p95_ms']} · p99={resumen['latencia_p99_ms']})")
    print(f"Tasa de error: {resumen['tasa_error_pct']}% ({resumen['n_errores']} interacciones)")
    print(f"Interacciones sin documentos recuperados: {resumen['n_sin_documentos_recuperados']} "
          f"({resumen['pct_sin_documentos_recuperados']}%) — posible cuello de botella del RAG")
    print(f"Latencia promedio CoT: {resumen['latencia_promedio_con_cot_ms']} ms "
          f"vs. sin CoT: {resumen['latencia_promedio_sin_cot_ms']} ms")
    if resumen.get("context_precision_promedio") is not None:
        print(f"Context precision promedio (sobre preguntas del dataset de evaluación): "
              f"{resumen['context_precision_promedio']}")

    print("\nTop 5 preguntas más lentas:")
    for item in resumen["top_5_mas_lentas"]:
        print(f"  - {item['latencia_total_ms']:.0f} ms — {item['pregunta']}")

    if resumen["errores_detalle"]:
        print("\nErrores registrados:")
        for e in resumen["errores_detalle"]:
            print(f"  - {e['pregunta']!r}: {e['error_mensaje']}")

    print("=" * 60)


def guardar_resumen(resumen: dict) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESUMEN_PATH, "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Resumen guardado en {RESUMEN_PATH}")


if __name__ == "__main__":
    registros = cargar_interacciones()
    resumen = analizar(registros)
    imprimir_hallazgos(resumen)
    guardar_resumen(resumen)
