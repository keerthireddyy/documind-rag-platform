"""REST API routes — the enterprise integration surface."""
import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.api import schemas
from app.db.models import Chunk, Document, QueryLog, get_session
from app.ingestion.parsers import UnsupportedFormatError
from app.observability.metrics import metrics
from app.rag import pipeline
from app.vectorstore.store import get_vector_store

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Ingestion ────────────────────────────────────────────────────────
@router.post("/documents/upload", response_model=schemas.IngestResponse, tags=["ingestion"])
async def upload_document(file: UploadFile = File(...), session: Session = Depends(get_session)):
    """Upload a PDF / TXT / MD / image file. Images go through OCR."""
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    try:
        result = pipeline.ingest_document(session, file.filename, data, file.content_type)
    except UnsupportedFormatError as exc:
        raise HTTPException(415, str(exc))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return schemas.IngestResponse(**result.__dict__)


@router.post("/documents/text", response_model=schemas.IngestResponse, tags=["ingestion"])
def ingest_text(body: schemas.IngestTextRequest, session: Session = Depends(get_session)):
    """Ingest raw text directly (e.g. from another enterprise system / API)."""
    result = pipeline.ingest_document(
        session, body.filename, body.text.encode(), "text/plain",
        source="api", extra_metadata=body.metadata,
    )
    return schemas.IngestResponse(**result.__dict__)


@router.get("/documents", response_model=list[schemas.DocumentResponse], tags=["ingestion"])
def list_documents(session: Session = Depends(get_session)):
    return session.query(Document).order_by(Document.created_at.desc()).all()


@router.delete("/documents/{document_id}", tags=["ingestion"])
def delete_document(document_id: int, session: Session = Depends(get_session)):
    document = session.get(Document, document_id)
    if not document:
        raise HTTPException(404, "Document not found")
    get_vector_store().delete_by_document(document_id)
    session.delete(document)
    session.commit()
    metrics.incr("documents_deleted")
    return {"deleted": document_id}


# ── Retrieval / RAG ─────────────────────────────────────────────────
@router.post("/search", response_model=list[schemas.SearchHitResponse], tags=["rag"])
def search(body: schemas.SearchRequest):
    """Pure semantic search over the vector index (no generation)."""
    hits = pipeline.semantic_search(body.query, body.top_k)
    return [schemas.SearchHitResponse(**h.__dict__) for h in hits]


@router.post("/ask", response_model=schemas.AskResponse, tags=["rag"])
def ask(body: schemas.AskRequest, session: Session = Depends(get_session)):
    """Full RAG: retrieve → generate grounded answer → log + evaluate."""
    result = pipeline.answer_question(session, body.question, body.top_k)
    return schemas.AskResponse(
        question=result.question,
        answer=result.answer,
        sources=[schemas.SearchHitResponse(**s.__dict__) for s in result.sources],
        latency_ms=result.latency_ms,
        grounding_score=result.grounding,
        llm_provider=result.llm_provider,
    )


# ── Analytics / observability ───────────────────────────────────────
@router.get("/analytics", response_model=schemas.AnalyticsResponse, tags=["observability"])
def analytics(session: Session = Depends(get_session)):
    """SQL analytics over the query log — the 'enrichment & analytics' skill."""
    total_docs = session.query(func.count(Document.id)).scalar() or 0
    total_chunks = session.query(func.count(Chunk.id)).scalar() or 0
    total_queries = session.query(func.count(QueryLog.id)).scalar() or 0
    avg_latency = session.query(func.avg(QueryLog.latency_ms)).scalar() or 0.0
    avg_grounding = session.query(func.avg(QueryLog.grounding_score)).scalar() or 0.0
    low_grounding = session.query(func.count(QueryLog.id)).filter(QueryLog.grounding_score < 0.5).scalar() or 0
    return schemas.AnalyticsResponse(
        total_documents=total_docs,
        total_chunks=total_chunks,
        total_queries=total_queries,
        avg_latency_ms=round(avg_latency, 2),
        avg_grounding=round(avg_grounding, 3),
        low_grounding_queries=low_grounding,
    )


@router.get("/queries", response_model=list[schemas.QueryLogResponse], tags=["observability"])
def recent_queries(limit: int = 20, session: Session = Depends(get_session)):
    return session.query(QueryLog).order_by(QueryLog.created_at.desc()).limit(limit).all()


@router.get("/metrics", tags=["observability"])
def get_metrics():
    """In-process counters + latency percentiles (Prometheus-style)."""
    return metrics.snapshot()
