"""
ChromaDB vector store, embedded via a local Ollama embedding model
(e.g. `bge-m3`, pulled with `ollama pull bge-m3`).

Swap the persistent client for Qdrant/Milvus in production without
touching callers — they only see `add_chunks` / `query`.
"""
import chromadb
import ollama

from app.config.settings import settings


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        self._ollama = ollama.Client(host=settings.ollama_base_url)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            resp = self._ollama.embeddings(model=settings.embedding_model, prompt=text)
            vectors.append(resp["embedding"])
        return vectors

    def add_chunks(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0
        ids = [c["id"] for c in chunks]
        texts = [c["text"] for c in chunks]
        metadatas = [
            {"source": c["source"], "page": c["page"], "chunk_index": c["chunk_index"]}
            for c in chunks
        ]
        embeddings = self._embed(texts)
        self.collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
        return len(ids)

    def query(self, query_text: str, top_k: int) -> list[dict]:
        query_embedding = self._embed([query_text])[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        out = []
        if not results["ids"] or not results["ids"][0]:
            return out
        for i, chunk_id in enumerate(results["ids"][0]):
            distance = results["distances"][0][i]
            score = 1 - distance  # cosine distance -> similarity
            out.append(
                {
                    "id": chunk_id,
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "vector_score": max(score, 0.0),
                }
            )
        return out

    def all_documents(self) -> list[dict]:
        """Used to (re)build the in-memory BM25 index."""
        data = self.collection.get(include=["documents", "metadatas"])
        docs = []
        for i, chunk_id in enumerate(data["ids"]):
            docs.append(
                {
                    "id": chunk_id,
                    "text": data["documents"][i],
                    "metadata": data["metadatas"][i],
                }
            )
        return docs


vector_store = VectorStore()
