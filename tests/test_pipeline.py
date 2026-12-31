"""
Lightweight tests that don't require Ollama/Chroma to be running —
they validate the pure-Python pieces (chunking, tokenization, citation
regex) so CI can catch regressions fast. Full end-to-end tests belong
in a separate `test_integration.py` gated behind a running stack.
"""
from app.chunking.semantic_chunker import chunk_document
from app.evaluators.citation import extract_cited_chunk_ids
from app.ingestion.pdf_loader import ParsedDocument, PageContent
from app.retrievers.bm25_retriever import _tokenize


def test_chunking_splits_and_keeps_metadata():
    doc = ParsedDocument(
        source="test.pdf",
        pages=[PageContent(page_number=1, text="Sentence one. " * 200)],
    )
    chunks = chunk_document(doc)
    assert len(chunks) > 1
    assert all(c["source"] == "test.pdf" for c in chunks)
    assert all(c["page"] == 1 for c in chunks)
    assert all(len(c["id"]) == 16 for c in chunks)


def test_tokenize_lowercases_and_strips_punctuation():
    tokens = _tokenize("Hello, World! 2024")
    assert tokens == ["hello", "world", "2024"]


def test_extract_cited_chunk_ids():
    answer = "The API rate limit is 100 rpm [a1b2c3d4e5f6a1b2]. See docs [1234567890abcdef]."
    ids = extract_cited_chunk_ids(answer)
    assert ids == ["a1b2c3d4e5f6a1b2", "1234567890abcdef"]


def test_extract_cited_chunk_ids_empty_when_no_citations():
    assert extract_cited_chunk_ids("No citations here.") == []
