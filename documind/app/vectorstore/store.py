"""Vector store abstraction.

- SqliteVectorStore: embeddings persisted in SQLite, cosine search via
  numpy. Zero extra dependencies; fine for tens of thousands of chunks.
- ChromaVectorStore: drop-in backend using ChromaDB (pip install chromadb).

In production you'd point this interface at Azure AI Search, Pinecone,
Qdrant or pgvector — the rest of the app never changes.
"""
import json
import logging
import sqlite3
import threading
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class SearchHit:
    vector_id: str
    score: float
    text: str
    metadata: dict


class BaseVectorStore(ABC):
    @abstractmethod
    def add(self, texts: list[str], embeddings: list[list[float]], metadatas: list[dict]) -> list[str]:
        ...

    @abstractmethod
    def search(self, query_embedding: list[float], top_k: int = 4) -> list[SearchHit]:
        ...

    @abstractmethod
    def delete_by_document(self, document_id: int) -> int:
        ...

    @abstractmethod
    def count(self) -> int:
        ...


class SqliteVectorStore(BaseVectorStore):
    def __init__(self, path: str = "vectors.db"):
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS vectors (
                   vector_id TEXT PRIMARY KEY,
                   embedding BLOB NOT NULL,
                   dim INTEGER NOT NULL,
                   text TEXT NOT NULL,
                   metadata TEXT NOT NULL
               )"""
        )
        self._conn.commit()

    def add(self, texts, embeddings, metadatas):
        ids = []
        with self._lock:
            for text, emb, meta in zip(texts, embeddings, metadatas):
                vid = uuid.uuid4().hex
                blob = np.asarray(emb, dtype=np.float32).tobytes()
                self._conn.execute(
                    "INSERT INTO vectors VALUES (?, ?, ?, ?, ?)",
                    (vid, blob, len(emb), text, json.dumps(meta)),
                )
                ids.append(vid)
            self._conn.commit()
        return ids

    def search(self, query_embedding, top_k=4):
        with self._lock:
            rows = self._conn.execute("SELECT vector_id, embedding, dim, text, metadata FROM vectors").fetchall()
        if not rows:
            return []
        query = np.asarray(query_embedding, dtype=np.float32)
        query = query / (np.linalg.norm(query) or 1.0)

        matrix = np.vstack([np.frombuffer(row[1], dtype=np.float32) for row in rows])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        scores = (matrix / norms) @ query

        order = np.argsort(-scores)[:top_k]
        return [
            SearchHit(
                vector_id=rows[i][0],
                score=float(scores[i]),
                text=rows[i][3],
                metadata=json.loads(rows[i][4]),
            )
            for i in order
        ]

    def delete_by_document(self, document_id):
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM vectors WHERE json_extract(metadata, '$.document_id') = ?", (document_id,)
            )
            self._conn.commit()
            return cursor.rowcount

    def count(self):
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]


class ChromaVectorStore(BaseVectorStore):
    """Optional backend: pip install chromadb, set VECTOR_STORE=chroma."""

    def __init__(self, path: str = "./chroma_data"):
        import chromadb  # lazy import

        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection("documind")

    def add(self, texts, embeddings, metadatas):
        ids = [uuid.uuid4().hex for _ in texts]
        self.collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        return ids

    def search(self, query_embedding, top_k=4):
        result = self.collection.query(query_embeddings=[query_embedding], n_results=top_k)
        hits = []
        for vid, dist, text, meta in zip(
            result["ids"][0], result["distances"][0], result["documents"][0], result["metadatas"][0]
        ):
            hits.append(SearchHit(vector_id=vid, score=1.0 - dist, text=text, metadata=meta or {}))
        return hits

    def delete_by_document(self, document_id):
        self.collection.delete(where={"document_id": document_id})
        return -1

    def count(self):
        return self.collection.count()


_store: BaseVectorStore | None = None


def get_vector_store() -> BaseVectorStore:
    global _store
    if _store is None:
        settings = get_settings()
        if settings.vector_store.lower() == "chroma":
            _store = ChromaVectorStore()
        else:
            _store = SqliteVectorStore()
        logger.info("Vector store initialised", extra={"ctx_backend": settings.vector_store})
    return _store
