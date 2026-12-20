from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_renders_without_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "Chat with your documents"
    labels = [s.label for s in at.sidebar.slider]
    assert "Top-K chunks" in labels and "BM25 weight (vs dense)" in labels


def test_app_renders_with_key(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-key")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Hybrid retrieval" in s.value for s in at.sidebar.subheader)


def test_query_cli_reports_missing_key(monkeypatch, capsys):
    import importlib, sys
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["query.py", "hello"])
    sys.path.insert(0, str(Path(APP).parent))
    cli = importlib.import_module("query")
    assert cli.main() == 1
    assert "GOOGLE_API_KEY" in capsys.readouterr().err
