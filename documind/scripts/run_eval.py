"""Run the offline evaluation benchmark against the golden set.

Run from the documind/ directory:  python scripts/run_eval.py
(Seed data first: python scripts/seed_data.py)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db.models import init_db, get_session  # noqa: E402
from app.evaluation.harness import EvalCase, run_evaluation  # noqa: E402
from app.observability.logging_config import setup_logging  # noqa: E402

setup_logging("WARNING")
init_db()
session = next(get_session())

golden_path = Path(__file__).resolve().parents[1] / "data" / "golden_set.json"
cases = [EvalCase(**item) for item in json.loads(golden_path.read_text())]

report = run_evaluation(session, cases)

print("\n=== DocuMind Evaluation Report ===\n")
for r in report.results:
    status = "PASS" if r.retrieval_hit else "MISS"
    print(f"[{status}] f1={r.answer_f1:<5} grounding={r.grounding:<5} {r.latency_ms:>7.1f}ms  {r.question}")
    print(f"        -> {r.answer[:120]}")
print("\n--- Summary ---")
for key, value in report.summary.items():
    print(f"{key:>24}: {value}")
