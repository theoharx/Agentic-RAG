# Agentic RAG Platform (MVP)

A production-style Agentic RAG system: hybrid retrieval (vector + BM25),
cross-encoder reranking, LangGraph-orchestrated agent with retrieval
retries and web fallback, citation verification, groundedness scoring,
and hallucination detection — all running on local open-source models
via Ollama.

## Architecture

```
User -> FastAPI -> LangGraph Agent
                      rewrite_query -> hybrid_retrieve -> rerank -> evaluate_context
                        -> (insufficient) -> web_fallback -> rerank -> evaluate_context [loop]
                        -> (sufficient) -> generate -> verify_citations -> groundedness
                        -> hallucination -> (fail) -> regenerate -> finalize
```

See `app/agents/graph.py` for the exact state machine.

## Stack

| Layer            | Choice                                   |
|-------------------|-------------------------------------------|
| Orchestration      | LangGraph                                 |
| LLM                | Llama 3.1 8B via Ollama (swap freely)     |
| Embeddings         | BGE-M3 via Ollama                         |
| Vector DB          | ChromaDB (persistent, local)              |
| Keyword search     | BM25 (rank_bm25, in-memory)               |
| Reranker           | BAAI/bge-reranker-large (sentence-transformers) |
| Memory             | SQLite via SQLAlchemy async               |
| Web fallback       | DuckDuckGo search                         |
| API                | FastAPI                                   |

## Setup

### 1. Install Ollama and pull models

```bash
# Install Ollama: https://ollama.com/download
ollama serve &
bash scripts/setup_ollama.sh
```

### 2. Install Python dependencies

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
# edit .env if you want different models / ports
```

### 4. Run the API

```bash
uvicorn app.main:app --reload
```

Visit `http://localhost:8000/docs` for interactive API docs.

## Or run everything with Docker

```bash
cd docker
docker compose up -d
docker exec -it $(docker ps -qf "ancestor=ollama/ollama") ollama pull llama3.1:8b
docker exec -it $(docker ps -qf "ancestor=ollama/ollama") ollama pull bge-m3
```

## API Endpoints

| Endpoint          | Method | Purpose                              |
|-------------------|--------|---------------------------------------|
| `/upload`         | POST   | Ingest a PDF/TXT/MD into the index    |
| `/chat`           | POST   | Ask a question (full agentic pipeline)|
| `/search`         | POST   | Raw hybrid search, no generation      |
| `/feedback`       | POST   | Record thumbs up/down on an answer    |
| `/history/{id}`   | GET    | Get conversation history              |

### Example

```bash
curl -F "file=@handbook.pdf" http://localhost:8000/upload

curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "s1", "message": "What is the refund policy?"}'
```

## Tests

```bash
pytest tests/ -v
```

## Extending toward the full architecture doc

This MVP covers the v1 feature list. Natural next steps, each isolated
behind the existing module boundaries so swapping doesn't ripple:

- **Knowledge graph reasoning**: add `app/graph_db/neo4j_client.py`, extract
  entities/relations during ingestion, add a `graph_query` node to the LangGraph.
- **Production vector DB**: replace `ChromaDB` client in `vector_store.py` with
  Qdrant/Milvus — same `add_chunks`/`query` interface.
- **OCR / scanned PDFs**: swap `pdf_loader.py` internals for `unstructured.io`
  or add a Tesseract/PaddleOCR branch when `page.get_text()` returns empty.
- **Evaluation dashboard**: wire `ragas`/`DeepEval` metrics (context precision,
  faithfulness, answer relevancy) into a `/evaluate` endpoint, log to Langfuse.
- **Redis/Postgres memory**: swap `DATABASE_URL` and add a Redis session cache
  in front of it for hot conversations.
- **Kubernetes**: containerize per-service (api, ollama, vector db) and add
  `k8s/` manifests once traffic justifies it.
