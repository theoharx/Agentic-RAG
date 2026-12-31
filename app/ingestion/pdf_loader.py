"""
Document ingestion. Uses PyMuPDF for PDFs (fast, keeps page numbers,
handles most real-world PDFs without external services). Falls back to
plain-text reading for .txt/.md.

Swap in `unstructured` or `docling` here later for scanned/complex PDFs
that need OCR or table extraction.
"""
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF


@dataclass
class PageContent:
    page_number: int
    text: str


@dataclass
class ParsedDocument:
    source: str
    pages: list[PageContent]

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


def load_pdf(file_path: str) -> ParsedDocument:
    path = Path(file_path)
    doc = fitz.open(file_path)
    pages: list[PageContent] = []
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if text:
            pages.append(PageContent(page_number=i + 1, text=text))
    doc.close()
    return ParsedDocument(source=path.name, pages=pages)


def load_text(file_path: str) -> ParsedDocument:
    path = Path(file_path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    return ParsedDocument(source=path.name, pages=[PageContent(page_number=1, text=text)])


def load_document(file_path: str) -> ParsedDocument:
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        return load_pdf(file_path)
    if suffix in (".txt", ".md"):
        return load_text(file_path)
    raise ValueError(f"Unsupported file type: {suffix}")
