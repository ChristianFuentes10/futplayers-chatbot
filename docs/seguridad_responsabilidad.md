# Seguridad y Uso Responsable — Observabilidad de FutPlayers.cl

**EP3 · IE6** — Protocolos de seguridad, ética y privacidad aplicados a la capa de observabilidad del agente.

## 1. Datos registrados en los logs

`src/9_observabilidad.py` registra, por cada interacción, únicamente datos operacionales del sistema:

- Timestamp, pregunta del usuario, primeros 200 caracteres de la respuesta.
- Latencias (retriever, LLM, total) y número de documentos recuperados.
- Si se usó el prompt Chain-of-Thought.
- Si hubo error y su mensaje técnico.
- Métricas de precisión/recall cuando la pregunta coincide con el dataset de evaluación.

**No se registran datos personales identificables** (nombre, RUT, dirección, medios de pago) porque el chatbot actual no los solicita ni los procesa. Si en una futura iteración el agente llegara a manejar datos de clientes (por ejemplo, para confirmar un pedido), se debe:

- Excluir explícitamente esos campos del log (no loguear el contenido completo de la pregunta/respuesta si pudiera contener datos personales; loguear solo un hash o una versión anonimizada).
- Nunca loguear `GITHUB_TOKEN`, `OPENAI_BASE_URL` ni ninguna credencial — no se registran en ningún punto del pipeline de observabilidad.

## 2. Manejo de errores y alucinaciones del LLM

- Todo error de ejecución (timeout, falla de conexión con la API, excepción del parser) queda capturado por el `try/except` de `AgenteInstrumentado.responder()` y registrado con `error: true`, en vez de dejar caer la aplicación silenciosamente. Esto permite auditar fallas post-hoc.
- Las alucinaciones (el LLM inventando precios o stock que no existen en el catálogo) no se detectan automáticamente por el logger de latencia/errores, pero sí quedan cubiertas por las métricas de **faithfulness** ya implementadas en `src/5_evaluacion.py`, que se recomienda ejecutar periódicamente (no solo en el dashboard de latencia) como control de calidad complementario.
- El dashboard resalta las interacciones "sin documentos recuperados" (`n_docs_recuperados == 0`) porque son las de mayor riesgo de alucinación: el LLM responde sin contexto real del catálogo.

## 3. Retención y purga de logs

- Los logs (`logs/interacciones.jsonl`, `logs/consistencia.jsonl`, `logs/resumen_metricas.json`) se generan y almacenan **localmente**, no se suben al repositorio (ver `.gitignore`).
- Se recomienda purgar o rotar `logs/interacciones.jsonl` periódicamente (por ejemplo, cada 30 días o al superar cierto tamaño) para evitar acumulación indefinida de datos operacionales.
- Al no contener datos personales, el riesgo de retención prolongada es bajo, pero se mantiene como buena práctica de higiene de datos.

## 4. Consideraciones éticas y normativas

- **Transparencia**: el chatbot se presenta como "Futbot", un asistente virtual — el usuario sabe que interactúa con un sistema automatizado, no con una persona.
- **No discriminación**: los prompts (`src/2_prompts.py`) no incluyen instrucciones que generen trato diferenciado por características personales del usuario.
- **Marco legal chileno**: en caso de tratar datos personales en el futuro, el sistema debería alinearse con la Ley N.° 19.628 sobre Protección de la Vida Privada (y su actualización mediante la Ley N.° 21.719, que crea la Agencia de Protección de Datos Personales), en particular respecto de consentimiento informado, finalidad del tratamiento y derecho a solicitar la eliminación de los datos.
- **Uso responsable de la IA generativa**: dado que el LLM puede alucinar información comercial (precios, stock, plazos), el sistema no debe usarse como única fuente de verdad para transacciones reales sin una capa de verificación humana o de negocio adicional.

## 5. Resumen de riesgos y mitigaciones

| Riesgo | Mitigación implementada |
|---|---|
| Exposición de credenciales en logs | Nunca se loguean variables de entorno ni tokens |
| Alucinación de precios/stock | Métrica de faithfulness (EP1/EP2) + alerta de "sin documentos recuperados" en el dashboard |
| Fallas silenciosas de la API | Captura de excepciones y registro explícito de errores |
| Acumulación indefinida de datos | Logs excluidos del repositorio; recomendación de rotación periódica |
| Falta de trazabilidad ante incidentes | `logs/interacciones.jsonl` permite auditar cualquier interacción pasada por timestamp |
