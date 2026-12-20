"""Streamlit UI:  streamlit run app.py"""
import dataclasses
import logging
import os
import re
import tempfile
import time
from pathlib import Path

import streamlit as st

from src.hybrid_rag.config import Settings
from src.hybrid_rag.data_loader import validate_upload
from src.hybrid_rag.exceptions import ConfigurationError, RAGError
from src.hybrid_rag.index_store import IndexManager
from src.hybrid_rag.ingestion import ingest_file, ingest_sample_report
from src.hybrid_rag.models import create_chat_model, create_embeddings
from src.hybrid_rag.retrieval import HybridRAG, RetrievalParams

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app")

MIN_SECONDS_BETWEEN_QUERIES = 2.0
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._\-]{1,64}$")

st.set_page_config(page_title="Hybrid RAG", page_icon="🔀", layout="wide")


# ----------------------------------------------------------------- helpers
def _env_key() -> str:
    try:
        secret = st.secrets.get("GOOGLE_API_KEY")
        if secret:
            return str(secret).strip()
    except Exception:  # no secrets file
        pass
    return os.getenv("GOOGLE_API_KEY", "").strip()


@st.cache_resource(show_spinner="Loading index…")
def get_manager(api_key: str) -> IndexManager:
    settings = Settings.from_env()
    manager = IndexManager(settings, create_embeddings(settings, api_key))
    manager.load()  # integrity problems are recorded in manager.load_error
    return manager


def flash(level: str, message: str) -> None:
    st.session_state.setdefault("flash", []).append((level, message))


def render_flash() -> None:
    for level, message in st.session_state.pop("flash", []):
        getattr(st, level)(message)


# ----------------------------------------------------------------- sidebar
def sidebar(settings: Settings):
    """Draw the sidebar; returns (api_key, model, manager, params)."""
    st.sidebar.markdown("## 🔀 Hybrid RAG")

    # --- API ---
    st.sidebar.subheader("🔑 API")
    env_key = _env_key()
    typed = st.sidebar.text_input(
        "Gemini API key",
        type="password",
        placeholder="loaded from .env" if env_key else "paste your key",
        help="Read from GOOGLE_API_KEY (.env / secrets). Typing here overrides it for this "
        "session only and is never stored.",
    )
    api_key = typed.strip() or env_key
    model = st.sidebar.text_input("Generation model", value=settings.chat_model).strip()
    if not MODEL_NAME_RE.match(model):
        st.sidebar.error("Invalid model name.")
        model = settings.chat_model

    manager = None
    if api_key:
        try:
            manager = get_manager(api_key)
        except RAGError as exc:
            st.sidebar.error(str(exc))
    if manager is not None and manager.load_error:
        st.sidebar.error(f"{manager.load_error} Re-ingest a document to rebuild the index.")

    # --- Ingest ---
    st.sidebar.subheader("📥 Ingest documents")
    files = st.sidebar.file_uploader(
        "PDF, DOCX, TXT, MD",
        type=[e.lstrip(".") for e in settings.allowed_upload_ext],
        accept_multiple_files=True,
    )
    with st.sidebar.expander("Fixed chunking settings"):
        chunk_size = st.slider("Chunk size (chars)", 100, 2000, settings.chunk_size, 50)
        chunk_overlap = st.slider("Chunk overlap (chars)", 0, 500, settings.chunk_overlap, 10)
    overlap_ok = chunk_overlap < chunk_size
    if not overlap_ok:
        st.sidebar.error("Overlap must be smaller than chunk size.")

    can_ingest = manager is not None and overlap_ok
    if st.sidebar.button("Ingest", disabled=not (files and can_ingest), use_container_width=True):
        ingest_uploads(manager, files, settings, chunk_size, chunk_overlap)
    if st.sidebar.button("📄 Index summit report (sample)", disabled=not can_ingest,
                         use_container_width=True):
        run_ingest("Summit report", lambda: ingest_sample_report(manager, settings))

    # --- Indexed documents ---
    st.sidebar.subheader("📁 Indexed documents")
    if manager is None:
        st.sidebar.caption("Add your Gemini API key to load the index.")
    else:
        stats = manager.stats()
        st.sidebar.caption(
            f"{stats.documents} docs · {stats.chunks} chunks · {stats.vectors} FAISS vectors"
            f" · dim {stats.dimension} · persisted in `{settings.index_dir.name}/`"
        )
        for i, (name, count) in enumerate(manager.documents().items()):
            left, right = st.sidebar.columns([4, 1])
            left.markdown(f"**{name}**  \n{count} chunks")
            if right.button("🗑", key=f"del_{i}", help=f"Remove {name}"):
                try:
                    manager.remove_document(name)
                    flash("success", f"Removed {name}.")
                except RAGError as exc:
                    flash("error", str(exc))
                st.rerun()
        if st.sidebar.button("↻ Reload index from disk", use_container_width=True):
            try:
                manager.load()
                flash("success", "Index reloaded.")
            except RAGError as exc:
                flash("error", str(exc))
            st.rerun()

    # --- Retrieval ---
    st.sidebar.subheader("🔎 Hybrid retrieval")
    top_k = st.sidebar.slider("Top-K chunks", 1, 15, min(settings.top_k, 15))
    with st.sidebar.expander("BM25 parameters"):
        k1 = st.slider("k1 (term saturation)", 0.5, 3.0, 1.5, 0.1)
        b = st.slider("b (length normalisation)", 0.0, 1.0, 0.75, 0.05)
    rewrite = st.sidebar.checkbox(
        "Gemini keyword query rewriting (+1 LLM call)",
        help="Asks the model to extract search keywords and appends them to your question.",
    )
    bm25_weight = st.sidebar.slider(
        "BM25 weight (vs dense)", 0.0, 1.0, settings.bm25_weight, 0.05,
        help="0 = vector search only, 1 = keyword search only.",
    )
    st.sidebar.checkbox(
        "Always show sources",
        key="always_sources",
        help="Off by default: sources appear only when your question asks for them "
        "(e.g. 'cite your sources', 'which page says this?').",
    )
    if st.sidebar.button("Clear chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()

    params = RetrievalParams(top_k=top_k, bm25_weight=bm25_weight, k1=k1, b=b, rewrite=rewrite)
    return api_key, model, manager, params


def run_ingest(label: str, action) -> None:
    try:
        with st.spinner(f"Ingesting {label}…"):
            count = action()
        flash("success", f"Indexed {label}: {count} chunks.")
    except RAGError as exc:
        flash("error", str(exc))
    except Exception:
        logger.exception("Unexpected ingestion error")
        flash("error", f"Unexpected error while ingesting {label}. See server logs.")
    st.rerun()


def ingest_uploads(manager, files, settings, chunk_size, chunk_overlap) -> None:
    results = []
    with st.spinner("Ingesting…"):
        for upload in files:
            try:
                data = upload.getvalue()
                safe_name = validate_upload(upload.name, data, settings)
                with tempfile.TemporaryDirectory() as tmp:  # removed immediately after use
                    path = Path(tmp) / safe_name
                    path.write_bytes(data)
                    count = ingest_file(manager, path, safe_name, chunk_size, chunk_overlap)
                results.append(("success", f"Indexed {safe_name}: {count} chunks."))
            except RAGError as exc:
                results.append(("error", str(exc)))
            except Exception:
                logger.exception("Unexpected ingestion error")
                results.append(("error", f"Unexpected error while ingesting {upload.name}."))
    for level, message in results:
        flash(level, message)
    st.rerun()


# -------------------------------------------------------------------- main
def main() -> None:
    settings = Settings.from_env()
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("last_query_ts", 0.0)

    api_key, model, manager, params = sidebar(settings)

    st.title("Chat with your documents")
    st.caption(
        "Hybrid retrieval (BM25 keywords + FAISS vectors, fused with reciprocal-rank "
        "fusion) over fixed-size chunks → Gemini answers from the top chunks."
    )
    render_flash()

    for msg in st.session_state.history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for label, body in msg.get("sources", []):
                with st.expander(label):
                    st.markdown(body)

    question = st.chat_input("Ask a question about your documents…")
    if not question:
        return
    if not api_key:
        st.error("Add your Gemini API key (GOOGLE_API_KEY in .env, or the sidebar field).")
        return
    if manager is None or not manager.documents():
        st.info("No documents indexed yet. Upload a file or index the sample summit report.")
        return
    if time.monotonic() - st.session_state.last_query_ts < MIN_SECONDS_BETWEEN_QUERIES:
        st.warning("Please wait a moment before asking another question.")
        return
    st.session_state.last_query_ts = time.monotonic()

    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.history.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        try:
            llm = create_chat_model(dataclasses.replace(settings, chat_model=model), api_key)
            rag = HybridRAG(manager, llm, settings.max_query_chars)
            with st.spinner("Searching your documents…"):
                answer = rag.ask(question, params, st.session_state.get("always_sources", False))
            st.markdown(answer.text)
            if answer.search_query:
                st.caption(f"Search query: {answer.search_query}")
            sources = []
            for doc in answer.sources:
                page = doc.metadata.get("page")
                label = doc.metadata.get("source", "document")
                if page is not None:
                    label += f" · p. {int(page) + 1}"
                sources.append((f"Source: {label}", doc.page_content))
            for label, body in sources:
                with st.expander(label):
                    st.markdown(body)
            st.session_state.history.append(
                {"role": "assistant", "content": answer.text, "sources": sources}
            )
        except (RAGError, ConfigurationError) as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("Unexpected query error")
            st.error("Something went wrong. Please try again.")


main()
