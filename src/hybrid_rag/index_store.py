"""Persistent, integrity-checked multi-document index (FAISS + plain-JSON chunks)."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import threading
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .config import Settings
from .exceptions import IndexIntegrityError, IngestionError

logger = logging.getLogger(__name__)

CHUNKS_FILE = "chunks.json"
MANIFEST_FILE = "manifest.json"
FAISS_FILES = ("index.faiss", "index.pkl")


@dataclass(frozen=True)
class IndexStats:
    documents: int
    chunks: int
    vectors: int
    dimension: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_chunks(path: Path) -> list[Document]:
    """Chunks are plain JSON (no pickle) so BM25 can be rebuilt safely."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return [Document(page_content=i["page_content"], metadata=i["metadata"]) for i in payload]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise IndexIntegrityError(f"Could not read stored chunks: {exc}") from exc


def verify_index(index_dir: Path) -> None:
    """Refuse to load any artifact whose SHA-256 differs from the manifest.

    FAISS metadata is a pickle, so it is only deserialised after this check proves the
    files are exactly what this application wrote.
    """
    manifest_path = index_dir / MANIFEST_FILE
    if not manifest_path.is_file():
        raise IndexIntegrityError("Index not found. Ingest a document first.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IndexIntegrityError("Index manifest is unreadable.") from exc
    for name in (*FAISS_FILES, CHUNKS_FILE):
        file = index_dir / name
        expected = manifest.get(name)
        if not expected or not file.is_file():
            raise IndexIntegrityError(f"Index artifact missing: {name}")
        if not hmac.compare_digest(sha256_file(file), expected):
            raise IndexIntegrityError(f"Checksum mismatch for {name}; index may be tampered with.")


class IndexManager:
    """Owns the FAISS store and chunk list; supports add / replace / remove / reload."""

    def __init__(self, settings: Settings, embeddings: Embeddings):
        self._settings = settings
        self._embeddings = embeddings
        self._store: FAISS | None = None
        self._chunks: list[Document] = []
        self._lock = threading.RLock()
        self.load_error: str | None = None

    # ---- read access -------------------------------------------------
    @property
    def vectorstore(self) -> FAISS | None:
        return self._store

    @property
    def chunks(self) -> list[Document]:
        return list(self._chunks)

    def documents(self) -> dict[str, int]:
        counts = Counter(c.metadata.get("source", "unknown") for c in self._chunks)
        return dict(sorted(counts.items()))

    def stats(self) -> IndexStats:
        index = self._store.index if self._store else None
        return IndexStats(
            documents=len(self.documents()),
            chunks=len(self._chunks),
            vectors=int(index.ntotal) if index else 0,
            dimension=int(index.d) if index else 0,
        )

    # ---- loading -----------------------------------------------------
    def load(self) -> bool:
        """Load the persisted index. Returns False if none exists; records integrity errors."""
        with self._lock:
            self.load_error = None
            index_dir = self._settings.index_dir
            if not (index_dir / MANIFEST_FILE).is_file():
                self._store, self._chunks = None, []
                return False
            try:
                verify_index(index_dir)
                store = FAISS.load_local(
                    str(index_dir),
                    self._embeddings,
                    allow_dangerous_deserialization=True,  # integrity verified above
                )
                chunks = read_chunks(index_dir / CHUNKS_FILE)
                if any("chunk_uid" not in c.metadata for c in chunks):
                    raise IndexIntegrityError(
                        "This index was created by an older version and is incompatible."
                    )
            except IndexIntegrityError as exc:
                self._store, self._chunks = None, []
                self.load_error = str(exc)
                logger.error("Index rejected: %s", exc)
                return False
            except Exception as exc:
                self._store, self._chunks = None, []
                self.load_error = "Failed to load the vector index."
                logger.exception("Index load failed")
                raise IndexIntegrityError(self.load_error) from exc
            self._store, self._chunks = store, chunks
            return True

    # ---- mutation ----------------------------------------------------
    def add_document(self, name: str, chunks: list[Document]) -> int:
        """Add (or replace) one document's chunks. Embedding happens before any state change."""
        if not chunks:
            raise IngestionError("No chunks to index.")
        with self._lock:
            uids = [uuid.uuid4().hex for _ in chunks]
            for chunk, uid in zip(chunks, uids):
                chunk.metadata["source"] = name
                chunk.metadata["chunk_uid"] = uid
            old_ids = [c.metadata["chunk_uid"] for c in self._chunks
                       if c.metadata.get("source") == name]
            try:
                if self._store is None:
                    store = FAISS.from_documents(chunks, self._embeddings, ids=uids)
                else:
                    store = self._store
                    store.add_documents(chunks, ids=uids)
                if old_ids:
                    store.delete(old_ids)
                kept = [c for c in self._chunks if c.metadata.get("source") != name]
                new_chunks = kept + chunks
                self._persist(store, new_chunks)
            except Exception as exc:
                logger.exception("Adding document failed")
                self._rollback()
                raise IngestionError(f"Failed to index {name}: {exc}") from exc
            self._store, self._chunks = store, new_chunks
            return len(chunks)

    def remove_document(self, name: str) -> int:
        with self._lock:
            ids = [c.metadata["chunk_uid"] for c in self._chunks
                   if c.metadata.get("source") == name]
            if not ids or self._store is None:
                raise IngestionError(f"Document not found in index: {name}")
            remaining = [c for c in self._chunks if c.metadata.get("source") != name]
            try:
                if not remaining:
                    self._wipe_files()
                    self._store, self._chunks = None, []
                    return len(ids)
                self._store.delete(ids)
                self._persist(self._store, remaining)
            except Exception as exc:
                logger.exception("Removing document failed")
                self._rollback()
                raise IngestionError(f"Failed to remove {name}: {exc}") from exc
            self._chunks = remaining
            return len(ids)

    # ---- internals ---------------------------------------------------
    def _persist(self, store: FAISS, chunks: list[Document]) -> None:
        index_dir = self._settings.index_dir
        index_dir.mkdir(parents=True, exist_ok=True)
        store.save_local(str(index_dir))
        payload = [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks]
        (index_dir / CHUNKS_FILE).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        manifest = {n: sha256_file(index_dir / n) for n in (*FAISS_FILES, CHUNKS_FILE)}
        (index_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def _wipe_files(self) -> None:
        for name in (*FAISS_FILES, CHUNKS_FILE, MANIFEST_FILE):
            (self._settings.index_dir / name).unlink(missing_ok=True)

    def _rollback(self) -> None:
        """Restore in-memory state from disk after a failed mutation."""
        try:
            self.load()
        except Exception:  # best effort only
            logger.exception("Rollback failed")
