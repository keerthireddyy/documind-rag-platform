"""Offline evaluation harness — benchmark the RAG system on a golden set.

Metrics per test case:
- retrieval_hit:   did the right document appear in top-k? (recall@k)
- answer_f1:       token-level F1 vs the expected answer
- grounding:       hallucination check on the generated answer
- latency_ms:      end-to-end response time

Run: python scripts/run_eval.py
"""
import re
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.evaluation.grounding import grounding_score
from app.rag.pipeline import answer_question


@dataclass
class EvalCase:
    question: str
    expected_answer: str
    expected_filename: str | None = None


@dataclass
class EvalResult:
    question: str
    answer: str
    answer_f1: float
    retrieval_hit: bool
    grounding: float
    latency_ms: float


@dataclass
class EvalReport:
    results: list[EvalResult] = field(default_factory=list)

    @property
    def summary(self) -> dict:
        n = len(self.results) or 1
        return {
            "cases": len(self.results),
            "avg_answer_f1": round(sum(r.answer_f1 for r in self.results) / n, 3),
            "retrieval_recall_at_k": round(sum(r.retrieval_hit for r in self.results) / n, 3),
            "avg_grounding": round(sum(r.grounding for r in self.results) / n, 3),
            "avg_latency_ms": round(sum(r.latency_ms for r in self.results) / n, 1),
        }


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def token_f1(predicted: str, expected: str) -> float:
    pred, exp = _tokens(predicted), _tokens(expected)
    if not pred or not exp:
        return 0.0
    common = set(pred) & set(exp)
    if not common:
        return 0.0
    precision = len(common) / len(set(pred))
    recall = len(common) / len(set(exp))
    return round(2 * precision * recall / (precision + recall), 3)


def run_evaluation(session: Session, cases: list[EvalCase]) -> EvalReport:
    report = EvalReport()
    for case in cases:
        result = answer_question(session, case.question)
        hit = True
        if case.expected_filename:
            hit = any(s.filename == case.expected_filename for s in result.sources)
        report.results.append(
            EvalResult(
                question=case.question,
                answer=result.answer,
                answer_f1=token_f1(result.answer, case.expected_answer),
                retrieval_hit=hit,
                grounding=grounding_score(result.answer, [s.text for s in result.sources]),
                latency_ms=result.latency_ms,
            )
        )
    return report
