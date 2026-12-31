"""
Web search fallback — only invoked when local retrieval context is
judged insufficient (see agents/graph.py `evaluate_context`).
"""
from duckduckgo_search import DDGS

from app.config.settings import settings


def web_fallback_search(query: str, max_results: int = 5) -> list[dict]:
    if not settings.web_search_enabled:
        return []

    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append(
                {
                    "id": r.get("href", ""),
                    "text": r.get("body", ""),
                    "metadata": {"source": r.get("href", "web"), "page": None},
                    "vector_score": 0.0,
                    "bm25_score": 0.0,
                    "fused_score": 0.0,
                    "is_web": True,
                }
            )
    return results
