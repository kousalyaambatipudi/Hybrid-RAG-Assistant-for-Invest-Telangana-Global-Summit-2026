# Hybrid RAG Assistant – Invest Telangana Global Summit 2026

Ask questions about the **Invest Telangana Global Summit 2026 Report** and get answers grounded in
the document. Retrieval combines keyword search (BM25) with semantic search (FAISS) through
LangChain's `EnsembleRetriever`; answers come from Gemini.

| Part | Implementation |
|---|---|
| Ingestion | File → **fixed-size chunks** (`CharacterTextSplitter`, `separator=""`) → Gemini embeddings → FAISS; chunks also saved as JSON |
| Retrieval | **Hybrid**: `BM25Retriever` + FAISS retriever fused by `EnsembleRetriever` |
| Generation | Gemini (`gemini-3.5-flash-lite`) through an LCEL chain (`prompt \| llm \| parser`) |
| Frontend | Streamlit chat app with sidebar controls |
| Quality | Input validation, typed errors, no hard-coded secrets, integrity-checked index, offline tests |

## Quick start (Windows PowerShell)

```powershell
git clone <your-repo-url> ; cd <your-repo-folder>
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env          # open .env and set GOOGLE_API_KEY
streamlit run app.py
```

Get a free key at https://aistudio.google.com/apikey. Then click **📄 Index summit report (sample)**
in the sidebar (the PDF is in `data/`) and ask a question. See `examples/sample_questions.md`.

Command line alternative:

```powershell
python ingest.py
python query.py "What is the total investment announced at the summit?"
```

## Using the app

- **Ingest documents:** upload PDF/DOCX/TXT/MD, adjust fixed chunk size/overlap, press **Ingest**.
- **Indexed documents:** counts, per-document delete, reload from disk.
- **Hybrid retrieval:** Top-K, BM25 `k1`/`b`, optional Gemini keyword rewriting, BM25-vs-dense weight.
- **Sources:** plain answers by default. Ask "cite your sources" / "which page…" or tick
  **Always show sources** to see the chunks used.
- Empty, over-long (500+ chars) or invalid questions show a clear message.

## Project layout

```
app.py  ingest.py  query.py
src/hybrid_rag/   config · data_loader · ingestion · index_store · retrieval · models · exceptions
data/             the summit report PDF
docs/             ARCHITECTURE.md
examples/         sample_questions.md
tests/            offline tests (no API key needed)
```

## Configuration (`.env`)

| Variable | Default | Notes |
|---|---|---|
| `GOOGLE_API_KEY` | – | required |
| `CHAT_MODEL` | `gemini-3.5-flash-lite` | overrides the code default if set |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | changing it needs a re-ingest |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 500 / 50 | overlap must be smaller than size |
| `TOP_K` | 5 | chunks per retriever |
| `BM25_WEIGHT` | 0.5 | dense weight = 1 − BM25 weight |

## Security and error handling

- API key only from environment / Streamlit secrets; `.env` is git-ignored.
- Downloads limited to GitHub over https, with size cap and PDF header check.
- Uploads: extension allow-list, 20 MB cap, content-type checks, sanitised names, temp files deleted.
- FAISS metadata is a pickle, so each index file is checked against a SHA-256 manifest before loading.
- Prompts treat context and questions as untrusted data; questions are length-limited and cleaned.
- Typed exceptions give clear UI messages; technical details go to the logs only.

## Tests

```powershell
pytest
```

Covers chunking, hybrid retrieval, index add/replace/remove/tamper detection, validation,
upload checks and an app smoke test, all with fake models.

## Troubleshooting

| Problem | Fix |
|---|---|
| `GOOGLE_API_KEY is not set` | Create `.env` from `.env.example`; no quotes or spaces around `=` |
| `404 … model … no longer available` | Set `CHAT_MODEL=gemini-3.5-flash-lite`, or remove any old `CHAT_MODEL` line in `.env`; restart Streamlit |
| "Index not found" / "incompatible" | Delete `index_store/` and ingest again |
| `429` / quota | Free-tier limit; wait a minute |
| "language model request failed" | Read the Streamlit terminal for the full error |
| `faiss … AVX2` message | Harmless; FAISS falls back to the standard build |
