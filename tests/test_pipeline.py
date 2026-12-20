import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.hybrid_rag.config import Settings, get_api_key
from src.hybrid_rag.data_loader import _validate_url, load_document, validate_upload
from src.hybrid_rag.exceptions import (
    ConfigurationError, DataSourceError, IndexIntegrityError, IngestionError,
    InvalidQueryError, RetrievalError,
)
from src.hybrid_rag.index_store import IndexManager, verify_index
from src.hybrid_rag.ingestion import chunk_documents, ingest_file
from src.hybrid_rag.retrieval import HybridRAG, RetrievalParams, validate_query

SETTINGS = Settings()
PDF = SETTINGS.pdf_path


@pytest.fixture()
def settings(tmp_path):
    return Settings(index_dir=tmp_path / "idx")


@pytest.fixture()
def manager(settings):
    return IndexManager(settings, DeterministicFakeEmbedding(size=64))


@pytest.fixture()
def loaded(manager):
    ingest_file(manager, PDF, "report.pdf", 300, 30)
    return manager


def test_fixed_chunking_sizes():
    chunks = chunk_documents(load_document(PDF), 300, 30)
    assert chunks and all(len(c.page_content) <= 300 for c in chunks)
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))


def test_bad_overlap_rejected():
    with pytest.raises(IngestionError):
        chunk_documents([Document(page_content="x" * 50)], 10, 10)


def test_hybrid_retrieval_finds_keyword(loaded):
    rag = HybridRAG(loaded, FakeListChatModel(responses=["ok"]))
    docs, _ = rag.retrieve("AdaniConneX Shadnagar", RetrievalParams(top_k=4))
    assert any("AdaniConneX" in d.page_content for d in docs)
    assert rag.ask("What is the investment total?").text == "ok"


def test_query_rewriting_appends_keywords(loaded):
    rag = HybridRAG(loaded, FakeListChatModel(responses=["AirTrunk investment", "ok"]))
    ans = rag.ask("Tell me about the Australian firm", RetrievalParams(rewrite=True))
    assert "AirTrunk investment" in ans.search_query


def test_rewrite_failure_falls_back(loaded):
    class Boom(FakeListChatModel):
        def _call(self, *a, **k):
            raise RuntimeError("nope")
    rag = HybridRAG(loaded, Boom(responses=["x"]))
    assert rag._rewrite("hello") == "hello"
    with pytest.raises(RetrievalError):  # answer step failing surfaces a clean error
        rag.ask("AdaniConneX")


def test_persist_reload_and_stats(loaded, settings):
    stats = loaded.stats()
    assert stats.documents == 1 and stats.chunks == stats.vectors > 0 and stats.dimension == 64
    fresh = IndexManager(settings, DeterministicFakeEmbedding(size=64))
    assert fresh.load() and fresh.stats().chunks == stats.chunks


def test_replace_same_name_does_not_duplicate(loaded):
    before = loaded.stats().chunks
    ingest_file(loaded, PDF, "report.pdf", 300, 30)
    assert loaded.stats().chunks == before == loaded.stats().vectors


def test_remove_document(loaded, settings):
    ingest_file(loaded, PDF, "second.pdf", 300, 30)
    assert set(loaded.documents()) == {"report.pdf", "second.pdf"}
    loaded.remove_document("second.pdf")
    assert list(loaded.documents()) == ["report.pdf"]
    assert loaded.stats().vectors == loaded.stats().chunks
    loaded.remove_document("report.pdf")
    assert loaded.stats().chunks == 0 and not (settings.index_dir / "manifest.json").exists()
    with pytest.raises(IngestionError):
        loaded.remove_document("report.pdf")


def test_empty_index_gives_clear_error(manager):
    with pytest.raises(RetrievalError):
        HybridRAG(manager, FakeListChatModel(responses=["ok"])).ask("anything")


def test_tamper_detection(loaded, settings):
    (settings.index_dir / "index.pkl").write_bytes(b"evil")
    with pytest.raises(IndexIntegrityError):
        verify_index(settings.index_dir)
    fresh = IndexManager(settings, DeterministicFakeEmbedding(size=64))
    assert fresh.load() is False and "Checksum" in fresh.load_error


@pytest.mark.parametrize("bad", ["", "   ", "x" * 501, 123])
def test_query_validation(bad):
    with pytest.raises(InvalidQueryError):
        validate_query(bad, 500)


def test_query_control_chars_stripped():
    assert validate_query("hi\x00 there", 500) == "hi there"


def test_retrieval_param_validation():
    with pytest.raises(ValueError):
        RetrievalParams(bm25_weight=1.5)


@pytest.mark.parametrize("url", ["http://github.com/x", "https://evil.com/a.pdf"])
def test_url_allowlist(url):
    with pytest.raises(DataSourceError):
        _validate_url(url)


@pytest.mark.parametrize(
    "name,data",
    [("a.exe", b"x"), ("a.pdf", b"not a pdf"), ("a.docx", b"nope"), ("a.txt", b"\xff\xfe"),
     ("a.txt", b""), ("a.txt", b"x" * (21 * 1024 * 1024))],
)
def test_upload_rejected(name, data):
    with pytest.raises(DataSourceError):
        validate_upload(name, data, SETTINGS)


def test_upload_name_sanitised():
    assert validate_upload("../../etc/<evil>.txt", b"hello", SETTINGS) == "_evil_.txt"


def test_docx_txt_md_ingest(manager, tmp_path):
    import docx
    d = docx.Document(); d.add_paragraph("Python classes use inheritance and polymorphism.")
    d.save(tmp_path / "n.docx")
    (tmp_path / "n.txt").write_text("plain text note about FAISS")
    (tmp_path / "n.md").write_text("# Title\nmarkdown note about BM25")
    for f in ("n.docx", "n.txt", "n.md"):
        assert ingest_file(manager, tmp_path / f, f, 200, 20) >= 1
    assert set(manager.documents()) == {"n.docx", "n.txt", "n.md"}


def test_bad_pdf_path(tmp_path):
    with pytest.raises(DataSourceError):
        load_document(tmp_path / "nope.pdf")


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ConfigurationError):
        get_api_key()


@pytest.mark.parametrize("q", [
    "Cite your sources for the total investment",
    "Which page says AdaniConneX is building 406 MW?",
    "What is the source of the 9.7 lakh crore figure?",
    "Where in the report is the Harvard campus mentioned?",
    "Give me references",
])
def test_wants_sources_true(q):
    from src.hybrid_rag.retrieval import wants_sources
    assert wants_sources(q)


@pytest.mark.parametrize("q", [
    "What was the total investment committed at the summit?",
    "Where was the summit held?",
    "Which sector led by value?",
    "When is the next edition?",
])
def test_wants_sources_false(q):
    from src.hybrid_rag.retrieval import wants_sources
    assert not wants_sources(q)


def test_sources_only_when_asked(loaded):
    rag = HybridRAG(loaded, FakeListChatModel(responses=["a", "b", "c"]))
    assert rag.ask("What was the total investment?").sources == []
    assert rag.ask("Cite the source for the total investment").sources
    assert rag.ask("What was the total investment?", always_show_sources=True).sources
