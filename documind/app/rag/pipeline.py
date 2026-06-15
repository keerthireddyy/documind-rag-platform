"""The RAG pipeline: ingest → embed → store → retrieve → generate → evaluate.

This module wires together every layer and is the heart of the project.
"""
import logging
import time
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Chunk, Document, QueryLog
from app.embeddings.providers import get_embedder
from app.evaluation.grounding import grounding_score
from app.ingestion.chunking import chunk_text
from app.ingestion.parsers import parse_document
from app.observability.metrics import metrics
from app.rag.llm import get_llm
from app.vectorstore.store import get_vector_store

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    document_id: int
    filename: str
    content_type: str
    num_chunks: int


@dataclass
class RetrievedChunk:
    text: str
    score: float
    document_id: int
    filename: str
    chunk_index: int


@dataclass
class AnswerResult:
    question: str
    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    latency_ms: float = 0.0
    grounding: float = 0.0
    llm_provider: str = "extractive"


def ingest_document(session: Session, filename: str, data: bytes, content_type: str | None = None,
                    source: str = "upload", extra_metadata: dict | None = None) -> IngestResult:
    settings = get_settings()

    with metrics.timer("ingest_seconds"):
        text, resolved_type = parse_document(filename, data, content_type)
        chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            raise ValueError("Document produced no text — is it empty or scanned without OCR?")

        document = Document(
            filename=filename,
            content_type=resolved_type,
            source=source,
            num_chunks=len(chunks),
            doc_metadata=extra_metadata or {},
        )
        session.add(document)
        session.flush()  # get document.id

        embedder = get_embedder()
        store = get_vector_store()

        texts = [c.text for c in chunks]
        embeddings = embedder.embed(texts)
        metadatas = [
            {"document_id": document.id, "filename": filename, "chunk_index": c.index}
            for c in chunks
        ]
        vector_ids = store.add(texts, embeddings, metadatas)

        for chunk, vid in zip(chunks, vector_ids):
            session.add(Chunk(document_id=document.id, chunk_index=chunk.index, text=chunk.text, vector_id=vid))
        session.commit()

    metrics.incr("documents_ingested")
    metrics.incr("chunks_indexed", len(chunks))
    logger.info("Document ingested",
                extra={"ctx_document_id": document.id, "ctx_chunks": len(chunks), "ctx_filename": filename})
    return IngestResult(document.id, filename, resolved_type, len(chunks))


def semantic_search(query: str, top_k: int | None = None) -> list[RetrievedChunk]:
    settings = get_settings()
    top_k = top_k or settings.top_k
    with metrics.timer("search_seconds"):
        query_embedding = get_embedder().embed_one(query)
        hits = get_vector_store().search(query_embedding, top_k=top_k)
    metrics.incr("searches")
    return [
        RetrievedChunk(
            text=hit.text,
            score=round(hit.score, 4),
            document_id=hit.metadata.get("document_id", -1),
            filename=hit.metadata.get("filename", "?"),
            chunk_index=hit.metadata.get("chunk_index", -1),
        )
        for hit in hits
    ]


def answer_question(session: Session, question: str, top_k: int | None = None) -> AnswerResult:
    start = time.perf_counter()
    sources = semantic_search(question, top_k)
    llm = get_llm()

    with metrics.timer("generation_seconds"):
        answer = llm.generate(question, [s.text for s in sources])

    latency_ms = (time.perf_counter() - start) * 1000
    grounding = grounding_score(answer, [s.text for s in sources])

    log = QueryLog(
        question=question,
        answer=answer,
        top_chunk_ids=[f"{s.document_id}:{s.chunk_index}" for s in sources],
        latency_ms=round(latency_ms, 2),
        grounding_score=grounding,
        llm_provider=llm.name,
    )
    session.add(log)
    session.commit()

    metrics.incr("questions_answered")
    logger.info("Question answered",
                extra={"ctx_latency_ms": round(latency_ms, 1), "ctx_grounding": grounding,
                       "ctx_sources": len(sources)})
    return AnswerResult(question, answer, sources, round(latency_ms, 2), grounding, llm.name)
