# ⚽ FutPlayers.cl — Chatbot de Ventas con IA

**ISY0101 · Ingeniería de Soluciones con IA · DuocUC 2025**

Chatbot de ventas para FutPlayers.cl, tienda chilena de poleras de fútbol.
Implementa una arquitectura completa con LLM + RAG + Agente con Memoria.

---

## 🏗️ Arquitectura

```
Usuario
  │
  ▼
Streamlit (app.py)
  │
  ▼
FutPlayersAgent (src/4_agente.py)
  ├── Retriever RAG ──► ChromaDB ──► catalogo.csv + politicas.txt
  ├── Prompt Engine ──► System prompt + Few-Shot + CoT
  ├── LLM ────────────► GitHub Models API (gpt-4o-mini)
  └── Memoria ────────► ConversationBufferMemory (sesión)
```

## 📁 Estructura del Proyecto

```
futplayers-chatbot/
├── app.py                  # Interfaz Streamlit (chatbot)
├── dashboard.py            # Dashboard de observabilidad (EP3)
├── requirements.txt        # Dependencias
├── .env.example            # Variables de entorno (plantilla)
├── data/
│   ├── catalogo.csv        # 12 productos con precios y stock
│   └── politicas.txt       # Políticas de envío, pago, devoluciones
├── docs/
│   └── seguridad_responsabilidad.md   # Protocolos de seguridad y uso responsable (EP3)
├── scripts/
│   └── generar_trafico_prueba.py      # Genera interacciones de prueba para poblar logs (EP3)
├── logs/                   # Logs generados en runtime (no versionados)
└── src/
    ├── 1_conexion_llm.py   # Conexión LangChain + GitHub Models (IL1.1)
    ├── 2_prompts.py        # Prompt Engineering: zero-shot, few-shot, CoT (IL1.2)
    ├── 3_rag_pipeline.py   # Pipeline RAG: carga, chunking, embeddings, ChromaDB (IL1.3)
    ├── 4_agente.py         # Agente con memoria ConversationBufferMemory (RA2/IL2.1-2.2)
    ├── 5_evaluacion.py     # Métricas RAG: precision, recall, faithfulness, relevancy (IL1.4)
    ├── 9_observabilidad.py     # Instrumentación: latencia, errores, consistencia (EP3)
    └── 10_analisis_logs.py     # Análisis de logs y trazabilidad (EP3)
```

---

## 🚀 Instalación y Ejecución

### 1. Clonar el repositorio

```bash
git clone https://github.com/TU_USUARIO/futplayers-chatbot.git
cd futplayers-chatbot
```

### 2. Crear entorno virtual e instalar dependencias

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 3. Configurar variables de entorno

```bash
cp .env.example .env
# Edita .env y agrega tu GITHUB_TOKEN
```

Obtén tu token en: https://github.com/settings/tokens (sin permisos especiales necesarios)

### 4. Construir el índice RAG (solo la primera vez)

```bash
python src/3_rag_pipeline.py
```

Verás: `✅ Pipeline RAG listo.`

### 5. Lanzar el chatbot

```bash
streamlit run app.py
```

Se abrirá en http://localhost:8501

---

## 🧪 Pruebas individuales por módulo

```bash
# Probar conexión al LLM
python src/1_conexion_llm.py

# Verificar el vector store y retriever
python src/3_rag_pipeline.py

# Probar el agente en consola (sin UI)
python src/4_agente.py

# Ejecutar evaluación de métricas RAG
python src/5_evaluacion.py
```

---

## 📊 Métricas de Evaluación RAG

| Métrica | Descripción |
|---|---|
| Context Precision | % de docs recuperados que son relevantes |
| Context Recall | % de información necesaria efectivamente recuperada |
| Faithfulness | La respuesta se basa solo en el contexto real |
| Answer Relevancy | La respuesta responde directamente la pregunta |

Para ejecutar la evaluación completa desde la UI, usa el botón **"▶ Ejecutar Evaluación"** en el sidebar.

---

## 🛠️ Stack Tecnológico

| Componente | Tecnología |
|---|---|
| LLM | GitHub Models API (gpt-4o-mini) |
| Framework | LangChain |
| Vector Store | ChromaDB |
| Embeddings | text-embedding-3-small |
| Memoria | ConversationBufferMemory |
| UI | Streamlit |

---

## 📈 Observabilidad y Monitoreo

Módulos agregados en EP3 para instrumentar, analizar y visualizar el comportamiento del agente en ejecución.

### 1. Generar tráfico de prueba (opcional, para poblar los logs)

```bash
python scripts/generar_trafico_prueba.py
```

Ejecuta ~16 preguntas variadas (incluyendo repeticiones para medir consistencia) contra el agente instrumentado y guarda cada interacción en `logs/interacciones.jsonl`.

### 2. Analizar los logs

```bash
python src/10_analisis_logs.py
```

Calcula latencia promedio/p50/p95/p99, tasa de error y detecta posibles cuellos de botella (ej. preguntas sin documentos recuperados). Genera `logs/resumen_metricas.json`.

### 3. Lanzar el dashboard de monitoreo

```bash
streamlit run dashboard.py
```

Se abrirá en http://localhost:8501 con métricas de latencia, tasa de error, uso de Chain-of-Thought y trazabilidad de las últimas interacciones.

> Los logs (`logs/interacciones.jsonl`, `logs/resumen_metricas.json`, `logs/consistencia.jsonl`) no se suben al repositorio (ver `.gitignore`); se regeneran localmente con los pasos anteriores.

Más detalle sobre qué datos se registran y cómo se protegen en [`docs/seguridad_responsabilidad.md`](docs/seguridad_responsabilidad.md).

---

## ⚠️ Notas Importantes

- **No subas tu `.env`** al repositorio (está en `.gitignore`)
- El directorio `chroma_db/` se genera automáticamente; no es necesario subirlo
- Si actualizas `catalogo.csv`, vuelve a ejecutar `python src/3_rag_pipeline.py`
