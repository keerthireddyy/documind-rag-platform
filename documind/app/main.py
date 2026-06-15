"""DocuMind — Enterprise Document Intelligence & RAG Platform.

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs
"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.api.routes import router
from app.config import get_settings
from app.db.models import init_db
from app.observability.logging_config import new_request_id, setup_logging
from app.observability.metrics import metrics

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger("documind")

@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    logger.info(
        "DocuMind started",
        extra={
            "ctx_embedding_provider": settings.embedding_provider,
            "ctx_llm_provider": settings.llm_provider,
            "ctx_vector_store": settings.vector_store,
        },
    )
    yield


app = FastAPI(
    lifespan=lifespan,
    title="DocuMind",
    description=(
        "Enterprise Document Intelligence & RAG Platform — "
        "ingestion, OCR, semantic search, grounded Q&A, evaluation and observability."
    ),
    version="1.0.0",
)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    """Attach a correlation id to every request and record latency."""
    rid = new_request_id()
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    metrics.observe("http_request_seconds", elapsed)
    metrics.incr(f"http_{response.status_code}")
    response.headers["X-Request-ID"] = rid
    logger.info(
        "HTTP request",
        extra={
            "ctx_method": request.method,
            "ctx_path": request.url.path,
            "ctx_status": response.status_code,
            "ctx_duration_ms": round(elapsed * 1000, 1),
        },
    )
    return response


@app.get("/health", tags=["observability"])
def health():
    """Liveness/readiness probe for container orchestrators."""
    return {
        "status": "ok",
        "embedding_provider": settings.embedding_provider,
        "llm_provider": settings.llm_provider,
        "vector_store": settings.vector_store,
    }


app.include_router(router, prefix="/api/v1")
