# rag-eval-bench

[![CI](https://github.com/pabmatang/rag-eval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/pabmatang/rag-eval-bench/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Cloudflare_Workers-F38020?logo=cloudflare&logoColor=white)](https://rag-eval-bench.pablo-mateos.workers.dev)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=0B1220)](https://react.dev/)
[![pgvector](https://img.shields.io/badge/PostgreSQL_16-pgvector-336791?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

> **Demo en vivo (sin necesidad de instalar nada):** https://rag-eval-bench.pablo-mateos.workers.dev *(desplegada en Cloudflare Workers + D1 SQLite/FTS5 con el PDF AtlasPay v3.2 y un benchmark multi-modelo precargado)*.

Plataforma de **evaluación de sistemas RAG híbridos**, **observabilidad de costes** y **benchmarking multi-modelo** con citas verificables, detección de abstención y juez automático (*LLM-as-a-Judge*).

Diseñada para responder con datos reproducibles a una pregunta crítica de ingeniería de IA:

> *¿Qué modelo y estrategia de recuperación maximizan la fidelidad y precisión de citas al menor coste mensual por cada 10.000 consultas?*

---

## Arquitectura

```mermaid
flowchart LR
    subgraph Ingesta["1. Ingesta de Documentos"]
        PDF["PDFs (PyMuPDF)"] --> Chunker["Chunking por tokens\n(size=700, overlap=120)"]
        Chunker --> Embedder["Embeddings Adapter\n(mock / ollama / openai_compatible)"]
    end

    subgraph Storage["2. Almacenamiento Híbrido (PostgreSQL 16)"]
        Embedder --> PGV[("pgvector + HNSW\n(búsqueda densa coseno)")]
        Chunker --> TSV[("tsvector + GIN\n(búsqueda léxica BM25-like)")]
    end

    subgraph Retrieval["3. Recuperación Híbrida"]
        PGV --> RRF["Reciprocal Rank Fusion\n(RRF, k=60)"]
        TSV --> RRF
    end

    subgraph Generation["4. Generación Multi-Modelo"]
        RRF --> Adapter["LLM Adapter Unificado\n(mock / ollama / openai_compatible)"]
        Adapter --> Verify["Verificador Determinista\nde Citas y Abstención"]
    end

    subgraph Eval["5. Evaluación y Costes"]
        Verify --> Judge["LLM-as-a-Judge\n(faithfulness, relevance, correctness)"]
        Judge --> Cost["Proyección de Costes\n(USD / 10.000 queries)"]
    end

    subgraph UI["6. Dashboard Web (React + Recharts)"]
        Cost --> Dash["Comparativa de Modelos\nKPIs, Latencia p95 y Citas"]
    end
```

---

## Características principales

- **RAG Híbrido con RRF**: Combina recuperación vectorial densa (`pgvector`) y léxica (`tsvector`) mediante *Reciprocal Rank Fusion*, permitiendo comparar los modos `hybrid`, `vector` y `lexical` por consulta o benchmark.
- **Citas verificables deterministas**: Cada afirmación `[n]` se valida contra los `chunk_id` realmente recuperados, calculando `citation_precision`, citas válidas/inválidas y *extractos* trazables por página.
- **Detección de abstención**: El *golden dataset* incluye preguntas no respondibles (`is_unanswerable: true`) para medir si el modelo sabe decir *"no hay suficiente información"* en lugar de alucinar.
- **LLM-as-a-Judge desacoplado**: Evalúa cada respuesta en `faithfulness`, `relevance` y `correctness` (escala `0.0–1.0`), registra el razonamiento del juez y detecta alucinaciones.
- **Proyección de costes a 10.000 queries**: Calcula coste real por consulta (`tokens_in` / `tokens_out` según catálogo de precios USD por 1M de tokens), coste mensual proyectado a 10k consultas y el ratio `quality_per_dollar`.
- **Demo 1-click sin claves API**: Incluye un PDF de arquitectura de referencia (`sample_architecture.pdf`), un *golden dataset* (`atlaspay-golden-v1`) y proveedores `mock` deterministas para probar toda la plataforma al instante.

---

## Arranque rápido con Docker (Demo 1-click, sin API keys)

Requisitos: Docker y Docker Compose.

```bash
git clone https://github.com/pabmatang/rag-eval-bench.git
cd rag-eval-bench

# Opción 1: Local corporativo con Docker + PostgreSQL 16 (pgvector) + Ollama / Groq / Gemini
cp .env.example .env && docker compose up --build

# Opción 2: Activar modelos gratuitos reales (Groq / Gemini) en la demo pública de Cloudflare Workers
cd cloudflare
npx wrangler secret put GROQ_API_KEY
npx wrangler secret put GEMINI_API_KEY
```

Una vez todos los healthchecks estén en estado `healthy`:

| Servicio | URL |
| --- | --- |
| **Dashboard React** | http://localhost:3000 |
| **API REST / Swagger UI** | http://localhost:8000/docs |
| **Healthcheck Backend** | http://localhost:8000/api/v1/health |
| **PostgreSQL + pgvector** | `localhost:5432` (`rag_eval_bench`) |

> **Nota sobre Ollama desde Docker**: `docker-compose.yml` ya configura `extra_hosts: host.docker.internal:host-gateway` y `OLLAMA_BASE_URL=http://host.docker.internal:11434` para que el contenedor del backend pueda llamar directamente a Ollama instalado en tu máquina host. Al arrancar contra una base de datos vacía, el backend también ejecuta `CREATE EXTENSION IF NOT EXISTS vector`, crea las tablas y precarga automáticamente `sample_architecture.pdf` y `convenio_tic_rrhh_2026.pdf`.

---

## Desarrollo local (sin Docker para app)

### 1. Backend (Python 3.12 + FastAPI)

```bash
cd backend
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install --upgrade pip
pip install -e ".[dev]"

# Opción A: SQLite local (cero dependencias externas)
# export DATABASE_URL=sqlite+aiosqlite:///./rag_eval_bench.db
# Opción B: PostgreSQL 16 + pgvector levantado con Docker
# docker compose up -d postgres

uvicorn app.main:app --reload --port 8000
```

Comprobaciones de calidad y tests:

```bash
ruff check app tests
ruff format --check app tests
pytest -v
```

### 2. Frontend (Node 22 + React + Vite)

```bash
cd frontend
npm ci
npm run dev
```

Vite servirá la interfaz en `http://localhost:5173` y hará proxy automático de `/api` hacia `http://localhost:8000`.

Verificación de tipos y build de producción:

```bash
npx tsc --noEmit
npm run build
```

---

## Configuración de proveedores LLM y Embeddings

El adaptador soporta tres valores exactos para `LLM_PROVIDER`, `JUDGE_PROVIDER` y `EMBEDDING_PROVIDER`:

- `mock`: Simulación determinista y gratuita para demos, desarrollo y CI.
- `ollama`: Modelos locales servidos por Ollama.
- `openai_compatible`: Cualquier API compatible con el esquema OpenAI Chat/Embeddings (OpenAI, Groq, Google Gemini, vLLM, LM Studio).

### Modo Demo / Mock (por defecto)

```env
LLM_PROVIDER=mock
DEFAULT_MODEL=mock-rag-pro
JUDGE_PROVIDER=mock
JUDGE_MODEL=mock-rag-judge
EMBEDDING_PROVIDER=mock
EMBEDDING_MODEL=mock-embed-384
EMBEDDING_DIM=384
```

### Ollama (local, coste API $0.00)

```env
LLM_PROVIDER=ollama
DEFAULT_MODEL=llama3.2
JUDGE_PROVIDER=ollama
JUDGE_MODEL=qwen2.5:7b
OLLAMA_BASE_URL=http://localhost:11434        # Usa host.docker.internal dentro de Docker
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_DIM=768
```

### OpenAI

```env
LLM_PROVIDER=openai_compatible
DEFAULT_MODEL=gpt-4o-mini
JUDGE_PROVIDER=openai_compatible
JUDGE_MODEL=gpt-4o
OPENAI_API_BASE=https://api.openai.com/v1
OPENAI_API_KEY=sk-...
EMBEDDING_PROVIDER=openai_compatible
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIM=1536
```

### Groq (API compatible con OpenAI)

```env
LLM_PROVIDER=openai_compatible
DEFAULT_MODEL=llama-3.3-70b-versatile
JUDGE_PROVIDER=openai_compatible
JUDGE_MODEL=llama-3.3-70b-versatile
OPENAI_API_BASE=https://api.groq.com/openai/v1
OPENAI_API_KEY=gsk_...
```

### Google Gemini (endpoint compatible con OpenAI)

```env
LLM_PROVIDER=openai_compatible
DEFAULT_MODEL=gemini-2.0-flash
JUDGE_PROVIDER=openai_compatible
JUDGE_MODEL=gemini-2.0-flash
OPENAI_API_BASE=https://generativelanguage.googleapis.com/v1beta/openai
OPENAI_API_KEY=AIza...
```

> **Importante**: `EMBEDDING_DIM` debe coincidir exactamente con la dimensionalidad del modelo de embeddings configurado (`384` para `mock-embed-384`, `768` para `nomic-embed-text`, `1536` para `text-embedding-3-small`).

### Catálogo de modelos precargado (`MODEL_CATALOG`)

| `model_id` | Proveedor | Input (USD / 1M) | Output (USD / 1M) | Contexto |
| --- | --- | ---: | ---: | ---: |
| `mock-rag-pro` | `mock` | $0.25 | $1.00 | 128k |
| `mock-rag-fast` | `mock` | $0.05 | $0.15 | 64k |
| `mock-local-llama` | `mock` | $0.00 | $0.00 | 32k |
| `llama3.2` | `ollama` | $0.00 | $0.00 | 128k |
| `qwen2.5:7b` | `ollama` | $0.00 | $0.00 | 32k |
| `gpt-4o-mini` | `openai_compatible` | $0.15 | $0.60 | 128k |
| `gpt-4o` | `openai_compatible` | $2.50 | $10.00 | 128k |
| `gemini-2.0-flash` | `openai_compatible` | $0.10 | $0.40 | 1M |
| `llama-3.3-70b-versatile` | `openai_compatible` | $0.59 | $0.79 | 128k |

---

## Referencia de API REST (`/api/v1`)

La especificación interactiva OpenAPI está disponible en `http://localhost:8000/docs`.

| Método | Endpoint | Descripción |
| --- | --- | --- |
| `GET` | `/api/v1/health` | Estado del servicio, conectividad y dialecto de base de datos, proveedores activos. |
| `GET` | `/api/v1/documents` | Lista de documentos PDF indexados con metadatos y conteo de chunks. |
| `POST` | `/api/v1/documents/upload` | Ingesta de un archivo PDF (máx. `25 MB`), extracción, chunking e indexación vectorial/léxica. |
| `POST` | `/api/v1/documents/load-sample` | Carga e indexa de forma idempotente `sample_architecture.pdf`. |
| `GET` | `/api/v1/documents/{document_id}/chunks` | Vista previa de chunks almacenados con número de página y tokens. |
| `DELETE` | `/api/v1/documents/{document_id}` | Elimina un documento y sus chunks asociados. |
| `POST` | `/api/v1/chat/query` | Ejecuta una consulta RAG (`hybrid`, `vector` o `lexical`) con citas verificadas, latencia y coste. |
| `GET` | `/api/v1/benchmarks/models` | Catálogo de modelos con precios por 1M de tokens y modelo juez por defecto. |
| `GET` | `/api/v1/benchmarks/dataset/sample` | Devuelve el *golden dataset* por defecto (`atlaspay-golden-v1`). |
| `GET` | `/api/v1/benchmarks` | Historial de ejecuciones de benchmarks con resúmenes por modelo. |
| `POST` | `/api/v1/benchmarks/run` | Lanza una evaluación comparativa multi-modelo sobre el *golden dataset* (o preguntas personalizadas). |
| `GET` | `/api/v1/benchmarks/{run_id}` | Detalle completo de una ejecución incluyendo cada resultado por pregunta y modelo. |
| `GET` | `/api/v1/benchmarks/{run_id}/export?format=json\|csv` | Exporta los resultados completos de una ejecución en JSON o CSV descargable. |
| `DELETE` | `/api/v1/benchmarks/{run_id}` | Elimina una ejecución de benchmark histórica. |

---

## Metodología de evaluación y fórmulas

### 1. Reciprocal Rank Fusion (RRF)

Combina la clasificación de búsqueda densa (`pgvector`, similitud coseno) y léxica (`tsvector`):

$$\text{RRF}(d) = \sum_{r \in \{\text{vector}, \text{lexical}\}} \frac{1}{k + \text{rank}_r(d)}$$

donde $k = 60$ (`RRF_K`) amortigua el impacto de diferencias extremas en las primeras posiciones.

### 2. Precisión de citas (*Citation Precision*)

Verificación determinista sin LLM sobre cada referencia `[i]` emitida en la respuesta:

$$\text{Citation Precision} = \frac{\text{Citas válidas}}{\text{Citas totales}}$$

Una cita es válida si su índice `i` corresponde a un chunk efectivamente recuperado en la consulta actual.

### 3. Puntuación global de calidad (*Quality Score*)

Agregación de las métricas del juez automático (*LLM-as-a-Judge*):

$$\text{Quality Score} = \frac{\text{Faithfulness} + \text{Relevance} + \text{Correctness}}{3}$$

### 4. Tasa de alucinación (*Hallucination Rate*)

Proporción de respuestas marcadas por el juez como no fundamentadas en el contexto recuperado:

$$\text{Hallucination Rate} = \frac{\sum \mathbb{1}[\text{hallucination\_detected}]}{N}$$

### 5. Coste por consulta y proyección mensual (10.000 queries)

$$\text{Coste}_{\text{query}} = \frac{\text{tokens}_{\text{in}}}{10^6} \cdot P_{\text{in}} + \frac{\text{tokens}_{\text{out}}}{10^6} \cdot P_{\text{out}}$$

$$\text{Proyección}_{10\text{k}} = \text{Coste}_{\text{medio}} \times 10{,}000$$

Para modelos con coste mayor que cero, la plataforma también reporta la eficiencia **Calidad por Dólar**:

$$\text{Quality per Dollar} = \frac{\text{Quality Score}}{\text{Proyección}_{10\text{k}}}$$

---

## Estructura del proyecto

```text
rag-eval-bench/
├── .github/
│   └── workflows/
│       └── ci.yml                  # Lint, pytest (SQLite + pgvector), build frontend y Docker
├── backend/
│   ├── app/
│   │   ├── api/                    # Endpoints REST /api/v1/*
│   │   ├── core/                   # Settings (Pydantic v2), MODEL_CATALOG y logging
│   │   ├── domain/
│   │   │   ├── ingestion/          # Extracción PDF (PyMuPDF) y chunking por tokens
│   │   │   ├── llm/                # Adaptadores (mock/ollama/openai_compatible) y pricing
│   │   │   ├── rag/                # Embeddings, recuperación híbrida RRF y verificación
│   │   │   └── schemas.py          # Contratos Pydantic v2
│   │   └── infrastructure/         # SQLAlchemy async, modelos, pgvector/HNSW/GIN y SQLite
│   ├── data/
│   │   └── sample/                 # sample_architecture.pdf y golden_dataset.json
│   ├── tests/                      # Tests unitarios e integración
│   ├── Dockerfile                  # Multi-stage python:3.12-slim no-root
│   └── pyproject.toml              # Dependencias y configuración Ruff / Pytest
├── frontend/
│   ├── src/                        # Aplicación React 18 + TypeScript + Tailwind + Recharts
│   ├── Dockerfile                  # Multi-stage node:22-alpine -> nginx:1.27-alpine
│   ├── nginx.conf                  # SPA routing, gzip, caché estática y reverse proxy /api/
│   ├── package.json
│   └── vite.config.ts
├── .env.example                    # Plantilla documentada de variables de entorno
├── .gitignore
├── docker-compose.yml              # Orquestación PostgreSQL 16 (pgvector) + Backend + Frontend
└── README.md
```

---

## CI/CD

El flujo de GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) se ejecuta automáticamente en cada `push` a `main` y en cada `pull_request`:

1. **`backend-lint-and-test`**: Levanta `pgvector/pgvector:pg16`, ejecuta `ruff check`, `ruff format --check` y `pytest -v` (unitarios SQLite + integración PostgreSQL/pgvector).
2. **`frontend-build`**: Instala con `npm ci`, verifica tipos (`npx tsc --noEmit`) y genera el bundle de producción (`npm run build`).
3. **`docker-validate`**: Compila ambas imágenes multi-stage (`backend/Dockerfile` y `frontend/Dockerfile`) con caché de Buildx y `push: false` para garantizar despliegues reproducibles.

---

## Licencia

Distribuido bajo la licencia **MIT**. Consulta el repositorio para más información.
