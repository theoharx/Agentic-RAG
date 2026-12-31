"""
Chunking strategy.

Uses a recursive splitter with paragraph/sentence-aware boundaries
(langchain-text-splitters) rather than naive fixed-length windows, so
chunks don't cut sentences in half. Each chunk keeps back-reference
metadata (source, page, chunk index) needed for citations later.
"""
import hashlib
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config.settings import settings
from app.ingestion.pdf_loader import ParsedDocument


def _chunk_id(source: str, page: int | None, idx: int) -> str:
    raw = f"{source}-{page}-{idx}-{uuid.uuid4().hex[:6]}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def chunk_document(doc: ParsedDocument) -> list[dict]:
    """
    Returns a list of dicts: {id, text, source, page, chunk_index}
    ready to be embedded and indexed.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict] = []
    global_idx = 0
    for page in doc.pages:
        page_splits = splitter.split_text(page.text)
        for split in page_splits:
            if not split.strip():
                continue
            chunks.append(
                {
                    "id": _chunk_id(doc.source, page.page_number, global_idx),
                    "text": split.strip(),
                    "source": doc.source,
                    "page": page.page_number,
                    "chunk_index": global_idx,
                }
            )
            global_idx += 1
    return chunks
