from typing import Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Conversation/session identifier")
    message: str = Field(..., description="User's question")


class Citation(BaseModel):
    chunk_id: str
    source: str
    page: Optional[int] = None
    text_snippet: str
    supported: bool


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[Citation]
    groundedness_score: float
    hallucination_flag: bool
    retries: int
    latency_ms: float


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchResult(BaseModel):
    chunk_id: str
    source: str
    page: Optional[int] = None
    score: float
    text: str


class FeedbackRequest(BaseModel):
    session_id: str
    message_id: str
    rating: int = Field(..., ge=-1, le=1, description="-1 thumbs down, 1 thumbs up")
    comment: Optional[str] = None


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int
    status: str


class RetrievedChunk(BaseModel):
    chunk_id: str
    source: str
    page: Optional[int] = None
    text: str
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rerank_score: float = 0.0
