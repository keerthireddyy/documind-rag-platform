"""Pydantic request/response models — the API contract."""
import datetime as dt

from pydantic import BaseModel, Field


class IngestTextRequest(BaseModel):
    filename: str = Field(..., examples=["policy.txt"])
    text: str = Field(..., min_length=1)
    metadata: dict = Field(default_factory=dict)


class IngestResponse(BaseModel):
    document_id: int
    filename: str
    content_type: str
    num_chunks: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


class SearchHitResponse(BaseModel):
    text: str
    score: float
    document_id: int
    filename: str
    chunk_index: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SearchHitResponse]
    latency_ms: float
    grounding_score: float
    llm_provider: str


class DocumentResponse(BaseModel):
    id: int
    filename: str
    content_type: str
    source: str
    num_chunks: int
    created_at: dt.datetime

    model_config = {"from_attributes": True}


class QueryLogResponse(BaseModel):
    id: int
    question: str
    answer: str
    latency_ms: float
    grounding_score: float
    llm_provider: str
    created_at: dt.datetime

    model_config = {"from_attributes": True}


class AnalyticsResponse(BaseModel):
    total_documents: int
    total_chunks: int
    total_queries: int
    avg_latency_ms: float
    avg_grounding: float
    low_grounding_queries: int
