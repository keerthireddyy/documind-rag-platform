"""LLM providers for answer generation (Strategy pattern).

- ExtractiveLLM: no API key needed. Picks the most relevant sentences
  from the retrieved context. Honest fallback that never hallucinates.
- OpenAI / Azure OpenAI / Ollama: real generative answers.

Set LLM_PROVIDER in .env to switch.
"""
import logging
import re
from abc import ABC, abstractmethod

from app.config import get_settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are DocuMind, an enterprise document assistant.
Answer ONLY using the provided context. Rules:
1. If the context does not contain the answer, say "I could not find this in the provided documents."
2. Cite sources inline as [source N] matching the numbered context blocks.
3. Be concise and factual. Never invent information."""


def build_user_prompt(question: str, contexts: list[str]) -> str:
    blocks = "\n\n".join(f"[source {i + 1}]\n{ctx}" for i, ctx in enumerate(contexts))
    return f"Context:\n{blocks}\n\nQuestion: {question}\n\nAnswer:"


class BaseLLM(ABC):
    name = "base"

    @abstractmethod
    def generate(self, question: str, contexts: list[str]) -> str:
        ...


class ExtractiveLLM(BaseLLM):
    """Lexical-overlap extractive answering — zero dependencies."""

    name = "extractive"

    def generate(self, question: str, contexts: list[str]) -> str:
        if not contexts:
            return "I could not find this in the provided documents."

        q_terms = set(re.findall(r"[a-z0-9]+", question.lower())) - {
            "what", "who", "when", "where", "why", "how", "is", "are", "the",
            "a", "an", "of", "in", "on", "for", "to", "do", "does", "did",
        }

        scored: list[tuple[float, int, str]] = []
        for src_idx, ctx in enumerate(contexts):
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", ctx):
                sentence = sentence.strip()
                if len(sentence) < 15:
                    continue
                terms = set(re.findall(r"[a-z0-9]+", sentence.lower()))
                overlap = len(q_terms & terms)
                if overlap:
                    scored.append((overlap / (len(q_terms) or 1), src_idx, sentence))

        if not scored:
            return "I could not find this in the provided documents."

        scored.sort(key=lambda item: -item[0])
        seen, parts = set(), []
        for _, src_idx, sentence in scored[:3]:
            if sentence not in seen:
                seen.add(sentence)
                parts.append(f"{sentence} [source {src_idx + 1}]")
        return " ".join(parts)


class OpenAILLM(BaseLLM):
    name = "openai"

    def __init__(self):
        from openai import OpenAI

        settings = get_settings()
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_chat_model

    def generate(self, question, contexts):
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, contexts)},
            ],
        )
        return response.choices[0].message.content.strip()


class AzureOpenAILLM(BaseLLM):
    name = "azure"

    def __init__(self):
        from openai import AzureOpenAI

        settings = get_settings()
        self.client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
        )
        self.model = settings.azure_openai_chat_deployment

    def generate(self, question, contexts):
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, contexts)},
            ],
        )
        return response.choices[0].message.content.strip()


class OllamaLLM(BaseLLM):
    name = "ollama"

    def __init__(self):
        settings = get_settings()
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model

    def generate(self, question, contexts):
        import httpx

        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(question, contexts)},
                ],
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()


_llm: BaseLLM | None = None


def get_llm() -> BaseLLM:
    global _llm
    if _llm is None:
        provider = get_settings().llm_provider.lower()
        registry = {"openai": OpenAILLM, "azure": AzureOpenAILLM, "ollama": OllamaLLM}
        _llm = registry.get(provider, ExtractiveLLM)()
        logger.info("LLM initialised", extra={"ctx_provider": _llm.name})
    return _llm
