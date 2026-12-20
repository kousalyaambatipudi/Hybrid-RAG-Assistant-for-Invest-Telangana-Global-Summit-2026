"""Secure acquisition, validation and loading of source documents."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import urlparse

import requests
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

from .config import ALLOWED_DOWNLOAD_HOSTS, Settings
from .exceptions import DataSourceError

logger = logging.getLogger(__name__)

_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"  # .docx is a zip container
_SAFE_NAME = re.compile(r"[^A-Za-z0-9 ._()\-]")


def _validate_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise DataSourceError("Only https URLs are allowed for the source document.")
    if parsed.hostname not in ALLOWED_DOWNLOAD_HOSTS:
        raise DataSourceError(f"Host {parsed.hostname!r} is not in the download allow-list.")


def download_pdf(settings: Settings, force: bool = False) -> Path:
    """Download the sample PDF if absent (host allow-list, size cap, magic-byte check)."""
    dest = settings.pdf_path
    if dest.exists() and not force:
        return dest

    _validate_url(settings.pdf_url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    try:
        with requests.get(
            settings.pdf_url, stream=True, timeout=settings.request_timeout_s
        ) as resp:
            resp.raise_for_status()
            _validate_url(resp.url)  # redirects must stay on allowed hosts
            size = 0
            with tmp.open("wb") as fh:
                for block in resp.iter_content(chunk_size=64 * 1024):
                    size += len(block)
                    if size > settings.max_pdf_bytes:
                        raise DataSourceError("Source PDF exceeds the maximum allowed size.")
                    fh.write(block)
        with tmp.open("rb") as fh:
            if fh.read(len(_PDF_MAGIC)) != _PDF_MAGIC:
                raise DataSourceError("Downloaded file is not a valid PDF.")
        tmp.replace(dest)
    except requests.RequestException as exc:
        raise DataSourceError(f"Could not download the source PDF: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    logger.info("Downloaded source PDF to %s", dest)
    return dest


def validate_upload(filename: str, data: bytes, settings: Settings) -> str:
    """Validate an untrusted upload and return a sanitised file name."""
    base = Path(filename or "").name
    ext = Path(base).suffix.lower()
    if ext not in settings.allowed_upload_ext:
        raise DataSourceError(f"Unsupported file type {ext or '(none)'}. Allowed: "
                              f"{', '.join(settings.allowed_upload_ext)}")
    if not data:
        raise DataSourceError(f"{base} is empty.")
    if len(data) > settings.max_upload_bytes:
        raise DataSourceError(
            f"{base} exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB limit."
        )
    if ext == ".pdf" and not data.startswith(_PDF_MAGIC):
        raise DataSourceError(f"{base} is not a valid PDF.")
    if ext == ".docx" and not data.startswith(_ZIP_MAGIC):
        raise DataSourceError(f"{base} is not a valid DOCX file.")
    if ext in (".txt", ".md"):
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DataSourceError(f"{base} is not valid UTF-8 text.") from exc
    safe = _SAFE_NAME.sub("_", base)[:100]
    return safe or f"upload{ext}"


def load_document(path: Path, display_name: str | None = None) -> list[Document]:
    """Load a PDF/DOCX/TXT/MD file; fail clearly on empty or unreadable files."""
    path = Path(path)
    ext = path.suffix.lower()
    if not path.is_file():
        raise DataSourceError(f"File not found: {path.name}")
    try:
        if ext == ".pdf":
            docs = PyPDFLoader(str(path)).load()
        elif ext == ".docx":
            docs = Docx2txtLoader(str(path)).load()
        elif ext in (".txt", ".md"):
            docs = TextLoader(str(path), encoding="utf-8").load()
        else:
            raise DataSourceError(f"Unsupported file type: {ext}")
    except DataSourceError:
        raise
    except Exception as exc:  # parser libraries raise many distinct types
        raise DataSourceError(f"Failed to read {path.name}: {exc}") from exc

    docs = [d for d in docs if d.page_content.strip()]
    if not docs:
        raise DataSourceError(f"{path.name} contains no extractable text.")
    name = display_name or path.name
    for d in docs:
        d.metadata["source"] = name
    return docs


def load_pdf(path: Path) -> list[Document]:
    """Backwards-compatible helper for the sample PDF."""
    return load_document(path)
