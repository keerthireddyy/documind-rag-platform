"""Embedding providers behind a single interface (Strategy pattern).

- LocalHashingEmbedder: zero-dependency TF-style hashed n-gram vectors.
  Surprisingly decent for keyword-ish retrieval and great for demos/tests.
- OpenAIEmbedder / AzureOpenAIEmbedder: production-grade neural embeddings.

Swap providers via EMBEDDING_PROVIDER in .env — no other code changes.
"""
import hashlib
import logging
import math
import re
from abc import ABC, abstractmethod

from app.config import get_settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class BaseEmbedder(ABC):
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


class LocalHashingEmbedder(BaseEmbedder):
    """Hashed bag-of-words + bigrams, L2-normalised. No external deps."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        words = _TOKEN_RE.findall(text.lower())
        bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
        return words + bigrams

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            for token in self._tokens(text):
                digest = hashlib.md5(token.encode()).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self):
        from openai import OpenAI  # lazy import — optional dep

        settings = get_settings()
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_embed_model
        self.dim = 1536

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


class AzureOpenAIEmbedder(BaseEmbedder):
    def __init__(self):
        from openai import AzureOpenAI  # lazy import — optional dep

        settings = get_settings()
        self.client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
        )
        self.model = settings.azure_openai_embed_deployment
        self.dim = 1536

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


_embedder: BaseEmbedder | None = None


def get_embedder() -> BaseEmbedder:
    global _embedder
    if _embedder is None:
        settings = get_settings()
        provider = settings.embedding_provider.lower()
        if provider == "openai":
            _embedder = OpenAIEmbedder()
        elif provider == "azure":
            _embedder = AzureOpenAIEmbedder()
        else:
            _embedder = LocalHashingEmbedder(dim=settings.local_embedding_dim)
        logger.info("Embedder initialised", extra={"ctx_provider": provider, "ctx_dim": _embedder.dim})
    return _embedder
