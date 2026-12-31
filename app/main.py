import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.agents.graph import run_rag_pipeline
from app.chunking.semantic_chunker import chunk_document
from app.evaluators.citation import extract_cited_chunk_ids
from app.ingestion.pdf_loader import load_document
from app.memory.conversation_memory import add_feedback, add_message, format_history, get_history, init_db
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    FeedbackRequest,
    SearchRequest,
    SearchResult,
    UploadResponse,
)
from app.retrievers.bm25_retriever import bm25_retriever
from app.retrievers.hybrid import hybrid_search
from app.retrievers.vector_store import vector_store

UPLOAD_DIR = Path("./data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    bm25_retriever.build()
    yield


app = FastAPI(title="Agentic RAG Platform", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".pdf", ".txt", ".md"):
        raise HTTPException(400, f"Unsupported file type: {suffix}")

    dest = UPLOAD_DIR / file.filename
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    parsed = load_document(str(dest))
    chunks = chunk_document(parsed)
    n_indexed = vector_store.add_chunks(chunks)
    bm25_retriever.build()  # rebuild keyword index with new docs

    return UploadResponse(filename=file.filename, chunks_indexed=n_indexed, status="indexed")


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    start = time.perf_counter()

    history_rows = await get_history(req.session_id)
    history_str = format_history(history_rows)

    await add_message(req.session_id, "user", req.message)

    result = run_rag_pipeline(req.message, history_str)

    await add_message(req.session_id, "assistant", result["answer"])

    cited_ids = set(extract_cited_chunk_ids(result["answer"]))
    citations = []
    verification_by_chunk = {v.get("chunk_id"): v.get("supported", False) for v in result.get("citations", [])}
    for chunk in result.get("reranked", []):
        if chunk["id"] in cited_ids:
            citations.append(
                Citation(
                    chunk_id=chunk["id"],
                    source=chunk["metadata"].get("source", "unknown"),
                    page=chunk["metadata"].get("page"),
                    text_snippet=chunk["text"][:200],
                    supported=verification_by_chunk.get(chunk["id"], True),
                )
            )

    latency_ms = (time.perf_counter() - start) * 1000

    return ChatResponse(
        session_id=req.session_id,
        answer=result["answer"],
        citations=citations,
        groundedness_score=result.get("groundedness_score", 0.0),
        hallucination_flag=result.get("hallucination", {}).get("hallucination_detected", False),
        retries=result.get("retries", 0),
        latency_ms=round(latency_ms, 1),
    )


@app.post("/search", response_model=list[SearchResult])
async def search(req: SearchRequest):
    hits = hybrid_search(req.query)[: req.top_k]
    return [
        SearchResult(
            chunk_id=h["id"],
            source=h["metadata"].get("source", "unknown"),
            page=h["metadata"].get("page"),
            score=h.get("fused_score", 0.0),
            text=h["text"],
        )
        for h in hits
    ]


@app.post("/feedback")
async def feedback(req: FeedbackRequest):
    await add_feedback(req.session_id, req.message_id, req.rating, req.comment)
    return {"status": "recorded"}


@app.get("/history/{session_id}")
async def history(session_id: str):
    return await get_history(session_id, limit=50)
