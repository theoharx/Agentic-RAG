"""
BM25 keyword search over the same corpus stored in Chroma.

For MVP scale (single-node, up to a few hundred thousand chunks) an
in-memory rank_bm25 index rebuilt on ingestion is simplest. Swap for
Elasticsearch/OpenSearch when the corpus outgrows memory.
"""
import re

from rank_bm25 import BM25Okapi

from app.retrievers.vector_store import vector_store


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self):
        self._bm25: BM25Okapi | None = None
        self._docs: list[dict] = []

    def build(self):
        self._docs = vector_store.all_documents()
        tokenized = [_tokenize(d["text"]) for d in self._docs]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def query(self, query_text: str, top_k: int) -> list[dict]:
        if self._bm25 is None:
            self.build()
        if self._bm25 is None or not self._docs:
            return []

        scores = self._bm25.get_scores(_tokenize(query_text))
        ranked = sorted(zip(self._docs, scores), key=lambda x: x[1], reverse=True)[:top_k]

        max_score = max((s for _, s in ranked), default=1.0) or 1.0
        out = []
        for doc, score in ranked:
            out.append(
                {
                    "id": doc["id"],
                    "text": doc["text"],
                    "metadata": doc["metadata"],
                    "bm25_score": score / max_score,  # normalize to 0-1
                }
            )
        return out


bm25_retriever = BM25Retriever()
