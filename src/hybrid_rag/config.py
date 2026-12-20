"""Central, validated configuration. Secrets come only from the environment."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .exceptions import ConfigurationError

BASE_DIR = Path(__file__).resolve().parents[2]

# Only these hosts may be used to fetch the source document (SSRF guard).
ALLOWED_DOWNLOAD_HOSTS = frozenset({"github.com", "raw.githubusercontent.com"})

DEFAULT_PDF_URL = (
    "https://github.com/list-tuple/Dec2026_Internship/raw/main/"
    "Invest%20Telangana%20Global%20Summit%202026%20Report.pdf"
)


def _get_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer, got {raw!r}") from exc
    if not minimum <= value <= maximum:
        raise ConfigurationError(f"{name} must be between {minimum} and {maximum}")
    return value


def _get_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number, got {raw!r}") from exc
    if not minimum <= value <= maximum:
        raise ConfigurationError(f"{name} must be between {minimum} and {maximum}")
    return value


@dataclass(frozen=True)
class Settings:
    pdf_url: str = DEFAULT_PDF_URL
    pdf_path: Path = BASE_DIR / "data" / "Invest_Telangana_Global_Summit_2026_Report.pdf"
    index_dir: Path = BASE_DIR / "index_store"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    bm25_weight: float = 0.5  # dense weight = 1 - bm25_weight
    chat_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    max_pdf_bytes: int = 20 * 1024 * 1024
    max_query_chars: int = 500
    max_upload_bytes: int = 20 * 1024 * 1024
    allowed_upload_ext: tuple = (".pdf", ".docx", ".txt", ".md")
    request_timeout_s: int = 30

    @classmethod
    def from_env(cls) -> "Settings":
        chunk_size = _get_int("CHUNK_SIZE", 500, 100, 4000)
        chunk_overlap = _get_int("CHUNK_OVERLAP", 50, 0, 1000)
        if chunk_overlap >= chunk_size:
            raise ConfigurationError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return cls(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=_get_int("TOP_K", 5, 1, 15),
            bm25_weight=_get_float("BM25_WEIGHT", 0.5, 0.0, 1.0),
            chat_model=os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
        )


def get_api_key(override: str | None = None) -> str:
    """Return the Gemini API key from an explicit value or the environment."""
    key = (override or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise ConfigurationError(
            "GOOGLE_API_KEY is not set. Add it to your environment, a .env file "
            "or .streamlit/secrets.toml (never hard-code it)."
        )
    return key


SAMPLE_REPORT_NAME = "Invest Telangana Global Summit 2026 Report.pdf"
