"""Ingestion pipeline: load -> fixed-size chunking -> embed -> persist."""
from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

from .config import SAMPLE_REPORT_NAME, Settings
from .data_loader import download_pdf, load_document
from .exceptions import IngestionError
from .index_store import IndexManager

logger = logging.getLogger(__name__)


def chunk_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Fixed-size chunking: separator='' splits purely on character count."""
    if chunk_overlap >= chunk_size:
        raise IngestionError("chunk_overlap must be smaller than chunk_size")
    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    if not chunks:
        raise IngestionError("Chunking produced no chunks.")
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def ingest_file(
    manager: IndexManager,
    path: Path,
    display_name: str,
    chunk_size: int,
    chunk_overlap: int,
) -> int:
    """Load, chunk and index one file. Returns the number of chunks added."""
    pages = load_document(path, display_name)
    chunks = chunk_documents(pages, chunk_size, chunk_overlap)
    count = manager.add_document(display_name, chunks)
    logger.info("Ingested %s: %d sections -> %d chunks", display_name, len(pages), count)
    return count


def ingest_sample_report(manager: IndexManager, settings: Settings) -> int:
    """Download (if needed) and index the Invest Telangana summit report."""
    path = download_pdf(settings)
    return ingest_file(manager, path, SAMPLE_REPORT_NAME, settings.chunk_size, settings.chunk_overlap)
