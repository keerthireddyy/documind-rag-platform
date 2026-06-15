"""End-to-end API tests: ingest → search → ask → analytics."""
import os
import tempfile

import pytest
from fastapi.testclient import TestClient

# isolate test databases
_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["EMBEDDING_PROVIDER"] = "local"
os.environ["LLM_PROVIDER"] = "extractive"
os.environ["VECTOR_STORE"] = "sqlite"

import app.vectorstore.store as store_module  # noqa: E402
from app.config import get_settings  # noqa: E402

get_settings.cache_clear()
store_module._store = store_module.SqliteVectorStore(f"{_tmp}/vectors.db")

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ingest_text(client):
    response = client.post(
        "/api/v1/documents/text",
        json={
            "filename": "refund_policy.txt",
            "text": "Customers can request a refund within 30 days of purchase. "
                    "Refunds are processed within 5 business days to the original payment method.",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["num_chunks"] >= 1


def test_upload_file(client):
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("shipping.txt", b"Standard shipping takes 3 to 5 business days. "
                                        b"Express shipping is delivered next day.", "text/plain")},
    )
    assert response.status_code == 200


def test_search(client):
    response = client.post("/api/v1/search", json={"query": "refund window", "top_k": 3})
    assert response.status_code == 200
    hits = response.json()
    assert hits and hits[0]["filename"] == "refund_policy.txt"


def test_ask_grounded(client):
    response = client.post("/api/v1/ask", json={"question": "How many days to request a refund?"})
    assert response.status_code == 200
    body = response.json()
    assert "30 days" in body["answer"]
    assert body["grounding_score"] > 0.0
    assert body["sources"]


def test_analytics(client):
    response = client.get("/api/v1/analytics")
    assert response.status_code == 200
    body = response.json()
    assert body["total_documents"] >= 2
    assert body["total_queries"] >= 1


def test_metrics(client):
    response = client.get("/api/v1/metrics")
    assert response.status_code == 200
    assert "counters" in response.json()
