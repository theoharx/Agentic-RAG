"""
Hybrid retrieval: fuses ChromaDB vector search results with BM25
keyword results using Reciprocal Rank Fusion (RRF) — more robust
than raw score-blending since vector cosine and BM25 scores live on
different scales.
"""
from app.config.settings import settings
from app.retrievers.bm25_retriever import bm25_retriever
from app.retrievers.vector_store import vector_store

RRF_K = 60  # standard RRF smoothing constant


def hybrid_search(query_text: str) -> list[dict]:
    vector_hits = vector_store.query(query_text, settings.top_k_vector)
    bm25_hits = bm25_retriever.query(query_text, settings.top_k_bm25)

    rrf_scores: dict[str, float] = {}
    chunk_lookup: dict[str, dict] = {}

    for rank, hit in enumerate(vector_hits):
        rrf_scores[hit["id"]] = rrf_scores.get(hit["id"], 0.0) + settings.hybrid_alpha * (
            1 / (RRF_K + rank + 1)
        )
        chunk_lookup[hit["id"]] = hit

    for rank, hit in enumerate(bm25_hits):
        rrf_scores[hit["id"]] = rrf_scores.get(hit["id"], 0.0) + (1 - settings.hybrid_alpha) * (
            1 / (RRF_K + rank + 1)
        )
        if hit["id"] not in chunk_lookup:
            chunk_lookup[hit["id"]] = hit
        else:
            chunk_lookup[hit["id"]]["bm25_score"] = hit["bm25_score"]

    ranked_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    merged = []
    for chunk_id, fused_score in ranked_ids:
        chunk = chunk_lookup[chunk_id]
        merged.append(
            {
                "id": chunk_id,
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "vector_score": chunk.get("vector_score", 0.0),
                "bm25_score": chunk.get("bm25_score", 0.0),
                "fused_score": fused_score,
            }
        )
    return merged
