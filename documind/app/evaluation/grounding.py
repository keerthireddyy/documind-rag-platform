"""Hallucination / grounding detection.

grounding_score: fraction of answer sentences supported by the retrieved
context (lexical entailment proxy). 1.0 = fully grounded, 0.0 = likely
hallucinated. In production you'd add an LLM-as-judge or NLI model on
top — this cheap check runs on every request.
"""
import re

_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is",
    "are", "was", "were", "be", "been", "it", "its", "this", "that",
    "with", "as", "by", "at", "from", "source",
}


def _content_terms(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS and len(t) > 2}


def grounding_score(answer: str, contexts: list[str]) -> float:
    if not answer.strip():
        return 0.0
    # Refusals are perfectly grounded behaviour
    if "could not find" in answer.lower() or "don't know" in answer.lower():
        return 1.0
    if not contexts:
        return 0.0

    context_terms = _content_terms(" ".join(contexts))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.strip()) > 10]
    if not sentences:
        sentences = [answer]

    supported = 0
    for sentence in sentences:
        terms = _content_terms(sentence)
        if not terms:
            supported += 1
            continue
        coverage = len(terms & context_terms) / len(terms)
        if coverage >= 0.6:
            supported += 1
    return round(supported / len(sentences), 3)
