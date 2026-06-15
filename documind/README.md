# DocuMind — Enterprise Document Intelligence & RAG Platform

A production-style **Retrieval-Augmented Generation (RAG)** system that ingests
enterprise documents (PDF, text, images via OCR), indexes them in a vector
store, answers questions with grounded citations, and continuously evaluates
itself for hallucinations — all exposed as a versioned REST API with
structured logging, metrics, tests, Docker, and CI.

> **Works 100% locally with zero API keys.** Flip one env var to switch to
> OpenAI, Azure OpenAI, or Ollama.

---

## Architecture

```
                ┌─────────────────────────────────────────────────┐
                │                 FastAPI  (app/main.py)          │
                │   request-id middleware · JSON logs · /metrics  │
                └──────┬───────────────┬──────────────┬───────────┘
                       │               │              │
              INGESTION│        RAG    │   OBSERVABILITY/EVAL
                       ▼               ▼              ▼
   upload/API ──► parsers.py      pipeline.py    grounding.py
   (PDF/TXT/      (PDF, OCR)      retrieve ──►   hallucination
    image)            │           generate       score per answer
                      ▼               │              │
                 chunking.py          ▼              ▼
                 clean+split     llm.py          harness.py
                      │          extractive |    offline benchmark
                      ▼          OpenAI | Azure  (recall@k, F1,
                 providers.py    | Ollama        grounding, latency)
                 embeddings:
                 local | OpenAI | Azure
                      │
        ┌─────────────┴─────────────┐
        ▼                           ▼
  store.py (vectors)         models.py (SQL)
  SQLite | Chroma            documents · chunks · query_logs
  (swap: Azure AI Search,    (SQLAlchemy → any RDBMS)
   pgvector, Qdrant...)
```

## JD skill → code mapping

| Skill in the job description              | Where it lives                                   |
|-------------------------------------------|--------------------------------------------------|
| RAG & intelligent retrieval                | `app/rag/pipeline.py`, `app/rag/llm.py`          |
| Document parsing, OCR, image extraction    | `app/ingestion/parsers.py` (pypdf, Tesseract)    |
| Data cleaning / transformation             | `app/ingestion/chunking.py`                      |
| Embedding pipelines & semantic search      | `app/embeddings/providers.py`, `/search` API     |
| Vector databases & indexing strategy       | `app/vectorstore/store.py` (SQLite + Chroma)     |
| SQL querying, enrichment, analytics        | `app/db/models.py`, `/analytics` endpoint        |
| Scalable APIs / AI backend services        | FastAPI app, versioned `/api/v1`, Pydantic       |
| AI evaluation: hallucination detection     | `app/evaluation/grounding.py`                    |
| Benchmark validation                       | `app/evaluation/harness.py`, `scripts/run_eval.py` |
| Prompt engineering / LLM orchestration     | `SYSTEM_PROMPT` + provider strategy in `llm.py`  |
| Observability: logging, metrics            | `app/observability/` (JSON logs, request IDs, p95 latency) |
| Deployment / MLOps / CI-CD                 | `docker/Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` |
| Azure AI services                          | `AzureOpenAIEmbedder` / `AzureOpenAILLM` (set provider=azure) |

## Quick start

```bash
cd documind
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                 # defaults = fully local

python scripts/seed_data.py        # ingest sample HR + IT policies
uvicorn app.main:app --reload      # API at http://localhost:8000/docs
```

Try it:

```bash
# Ask a question (full RAG with grounding score)
curl -X POST localhost:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave do employees get?"}'

# Pure semantic search
curl -X POST localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "password rotation", "top_k": 3}'

# Upload your own PDF
curl -X POST localhost:8000/api/v1/documents/upload -F "file=@mydoc.pdf"

# Analytics over the query log (SQL)
curl localhost:8000/api/v1/analytics
```

## Evaluation benchmark

```bash
python scripts/run_eval.py
```

Outputs per-question and aggregate metrics: **retrieval recall@k**,
**token-F1 vs golden answers**, **grounding (hallucination) score**, and
**latency**. The CI pipeline runs this as a quality gate on every push.

## Tests

```bash
pytest -v          # unit tests + end-to-end API tests
```

## Switching providers (no code changes)

| Env var               | Options                                   |
|-----------------------|-------------------------------------------|
| `EMBEDDING_PROVIDER`  | `local` (default) · `openai` · `azure`     |
| `LLM_PROVIDER`        | `extractive` (default) · `openai` · `azure` · `ollama` |
| `VECTOR_STORE`        | `sqlite` (default) · `chroma`              |

For Azure: `pip install openai`, set `LLM_PROVIDER=azure`,
`EMBEDDING_PROVIDER=azure` and fill the `AZURE_OPENAI_*` variables — this
demonstrates the JD's "Azure AI services" preferred skill.

For OCR: `pip install pillow pytesseract` and install the `tesseract-ocr`
system package, then upload PNG/JPEG files to `/documents/upload`.

## Docker

```bash
docker compose up --build
```

## Talking points for interviews

- **Why a provider abstraction?** Enterprises switch models/clouds; the
  Strategy pattern isolates vendors behind one interface (`BaseEmbedder`,
  `BaseLLM`, `BaseVectorStore`).
- **How do you detect hallucinations?** Every answer gets a grounding score
  (sentence-level support against retrieved context), logged to SQL; the
  `/analytics` endpoint surfaces low-grounding queries for review. Offline,
  a golden-set benchmark gates CI.
- **How does this scale?** Stateless API → horizontal scaling; vector store
  is swappable to Azure AI Search/pgvector/Qdrant; ingestion can move to a
  queue (Celery/Azure Service Bus) for high-volume document processing.
- **Observability?** Structured JSON logs with per-request correlation IDs,
  counters and p50/p95 latency at `/metrics`, health probe at `/health`.
