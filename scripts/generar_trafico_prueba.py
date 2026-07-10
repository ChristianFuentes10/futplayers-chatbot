"""
scripts/generar_trafico_prueba.py
===================================
EP3 - Genera tráfico de prueba contra el agente instrumentado para poblar
logs/interacciones.jsonl con datos reales y poder demostrar el dashboard.

Ejecutar desde la raíz del repo:
    python scripts/generar_trafico_prueba.py
"""

import sys
import importlib.util
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
SRC_DIR = BASE_DIR / "src"


def _importar_modulo(nombre_archivo: str, alias: str):
    ruta = SRC_DIR / nombre_archivo
    spec = importlib.util.spec_from_file_location(alias, ruta)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


_m4 = _importar_modulo("4_agente.py", "src_4_agente")
_m9 = _importar_modulo("9_observabilidad.py", "src_9_observabilidad")

FutPlayersAgent = _m4.FutPlayersAgent
AgenteInstrumentado = _m9.AgenteInstrumentado
medir_consistencia = _m9.medir_consistencia


# Preguntas variadas: consultas simples, consultas con CoT (precio/descuento),
# preguntas fuera de catálogo (para forzar "sin documentos recuperados") y
# repeticiones intencionales para medir consistencia.
PREGUNTAS = [
    "¿Qué equipos tienen disponibles?",
    "¿Tienen polera del Real Madrid talla L?",
    "¿Cuánto cuesta el envío a Concepción?",
    "¿Hay descuento por comprar 2 poleras del mismo equipo?",
    "¿Puedo pagar con transferencia?",
    "¿Puedo cambiar la talla si no me queda?",
    "¿Tienen polera del Liverpool en talla M?",
    "Si compro 3 poleras del Barcelona, ¿cuánto pagaría en total?",
    "¿Cuál es la política de devolución?",
    "¿Tienen poleras de la selección chilena?",
    "¿Hacen envíos a Puerto Montt y cuánto demora?",
    "¿Aceptan Webpay o solo transferencia?",
    "¿Tienen descuento si compro 5 poleras distintas?",
    "¿Cuánto cuesta una polera del PSG?",
    "¿Tienen accesorios además de poleras?",          # fuera de catálogo (prueba de robustez)
    "¿Puedo retirar en tienda en vez de recibir envío?",  # posible fuera de catálogo
]

# Preguntas que se repiten varias veces para medir consistencia.
PREGUNTAS_CONSISTENCIA = [
    "¿Tienen polera del Real Madrid talla L?",
    "¿Cuánto cuesta el envío a Concepción?",
]


def main():
    print("🤖 Inicializando agente para generar tráfico de prueba...\n")
    agente = FutPlayersAgent()
    agente_obs = AgenteInstrumentado(agente)

    print(f"▶ Ejecutando {len(PREGUNTAS)} preguntas variadas...\n")
    for i, pregunta in enumerate(PREGUNTAS, 1):
        print(f"[{i}/{len(PREGUNTAS)}] {pregunta}")
        try:
            respuesta = agente_obs.responder(pregunta)
            print(f"    → {respuesta[:80]}...")
        except RuntimeError as e:
            print(f"    ❌ Error registrado: {e}")

    print(f"\n▶ Midiendo consistencia sobre {len(PREGUNTAS_CONSISTENCIA)} preguntas repetidas...\n")
    for pregunta in PREGUNTAS_CONSISTENCIA:
        resultado = medir_consistencia(agente_obs, pregunta, n_repeticiones=3)
        print(f"  Consistencia para {pregunta!r}: {resultado['consistencia_promedio']}")

    print("\n✅ Tráfico de prueba generado. Revisa logs/interacciones.jsonl")
    print("   Siguiente paso: python src/10_analisis_logs.py")


if __name__ == "__main__":
    main()
