"""
Central application configuration.
Loaded once and imported everywhere via `from app.config.settings import settings`.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM / Embeddings
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "llama3.1:8b"
    embedding_model: str = "bge-m3"

    # Reranker
    reranker_model: str = "BAAI/bge-reranker-large"

    # Vector DB
    chroma_persist_dir: str = "./vector_db"
    chroma_collection: str = "agentic_rag"

    # Retrieval
    top_k_vector: int = 10
    top_k_bm25: int = 10
    top_k_reranked: int = 5
    hybrid_alpha: float = 0.5  # weight for vector vs bm25 in RRF blend

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Memory
    database_url: str = "sqlite+aiosqlite:///./data/app.db"

    # Web fallback
    web_search_enabled: bool = True

    # Quality gates
    max_retrieval_retries: int = 2
    min_context_score: float = 0.35
    groundedness_threshold: float = 0.7

    # App
    app_env: str = "development"
    log_level: str = "INFO"


settings = Settings()
