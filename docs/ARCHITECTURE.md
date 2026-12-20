# Architecture

## Data flow

```
INGESTION                                          QUERY
file (PDF/DOCX/TXT/MD)                             question
  │ validate (type, size, magic bytes)               │ validate_query (length, control chars)
  ▼                                                  ▼
load_document (PyPDFLoader / Docx2txtLoader /      optional keyword rewriting (Gemini)
  TextLoader)                                        │
  ▼                                                  ▼
chunk_documents                                    EnsembleRetriever
  CharacterTextSplitter(separator="")               ├─ BM25Retriever  (keywords, weight w)
  fixed size + overlap                              └─ FAISS retriever (meaning, weight 1-w)
  ▼                                                  │ reciprocal-rank fusion → top-K chunks
IndexManager.add_document                            ▼
  ├─ Gemini embeddings → FAISS                     prompt: <context> + <question>
  ├─ chunks.json (plain JSON, feeds BM25)            ▼
  └─ manifest.json (SHA-256 of each file)          Gemini → answer (+ sources if asked)
```

## Modules (`src/hybrid_rag/`)

| Module | Responsibility |
|---|---|
| `config.py` | Validated settings from environment variables; API key lookup |
| `data_loader.py` | Allow-listed download, upload validation, document loaders |
| `ingestion.py` | Fixed-size chunking and the ingest helpers |
| `index_store.py` | `IndexManager`: FAISS + chunks, add/replace/remove/reload, integrity check |
| `retrieval.py` | Hybrid retriever, query rewriting, answer chain, input validation |
| `models.py` | Gemini chat and embedding factories (easy to replace in tests) |
| `exceptions.py` | Typed errors so the UI shows clear messages |

## Design decisions

- **Why hybrid:** BM25 is strong on names and numbers (AdaniConneX, ₹9.7 lakh crore); vectors
  handle paraphrases. Reciprocal-rank fusion combines both rankings.
- **Why fixed chunking:** predictable size and overlap; overlap keeps sentences that cross a boundary.
- **Why JSON beside FAISS:** BM25 is rebuilt from plain JSON; FAISS's pickle file is only loaded
  after its SHA-256 matches the manifest.
- **Sources on request:** answers are plain by default; citations and source chunks appear when the
  question asks for them or "Always show sources" is ticked.
- **Error handling:** every layer raises a typed error; the UI shows a short message and logs details.
