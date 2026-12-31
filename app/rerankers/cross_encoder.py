"""
Cross-encoder reranking. This is the single biggest quality lever
over naive top-k vector search: it scores (query, chunk) pairs
jointly instead of comparing independent embeddings.

Model downloads once from HuggingFace on first run and is cached.
"""
from sentence_transformers import CrossEncoder

from app.config.settings import settings

_model: CrossEncoder | None = None


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(settings.reranker_model, max_length=512)
    return _model


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    if not candidates:
        return []

    model = _get_model()
    pairs = [(query, c["text"]) for c in candidates]
    scores = model.predict(pairs)

    for c, score in zip(candidates, scores):
        c["rerank_score"] = float(score)

    candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
    return candidates[:top_k]
