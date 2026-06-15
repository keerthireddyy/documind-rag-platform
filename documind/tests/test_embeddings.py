import math

from app.embeddings.providers import LocalHashingEmbedder


def test_embedding_dim_and_norm():
    embedder = LocalHashingEmbedder(dim=128)
    vec = embedder.embed_one("hello world")
    assert len(vec) == 128
    norm = math.sqrt(sum(v * v for v in vec))
    assert abs(norm - 1.0) < 1e-6


def test_similar_texts_score_higher():
    embedder = LocalHashingEmbedder(dim=512)
    a = embedder.embed_one("annual leave policy for employees")
    b = embedder.embed_one("employee annual leave entitlement")
    c = embedder.embed_one("kubernetes pod networking configuration")
    sim_ab = sum(x * y for x, y in zip(a, b))
    sim_ac = sum(x * y for x, y in zip(a, c))
    assert sim_ab > sim_ac
