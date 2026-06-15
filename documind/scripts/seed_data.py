"""Seed the system with the sample documents.

Run from the documind/ directory:  python scripts/seed_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db.models import init_db, get_session  # noqa: E402
from app.observability.logging_config import setup_logging  # noqa: E402
from app.rag.pipeline import ingest_document  # noqa: E402

setup_logging("INFO")
init_db()
session = next(get_session())

docs_dir = Path(__file__).resolve().parents[1] / "data" / "sample_docs"
for path in sorted(docs_dir.glob("*.txt")):
    result = ingest_document(session, path.name, path.read_bytes(), "text/plain", source="seed")
    print(f"Ingested {result.filename}: document_id={result.document_id}, chunks={result.num_chunks}")

print("Done. Start the API with: uvicorn app.main:app --reload")
