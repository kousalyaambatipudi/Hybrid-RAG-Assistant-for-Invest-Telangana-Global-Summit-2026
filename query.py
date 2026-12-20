"""CLI: python query.py "your question" [--sources] [--top-k 5]

Asks one question against the saved index (build it first with `python ingest.py`
or the app's sidebar).
"""
import argparse
import logging
import sys

from src.hybrid_rag.config import Settings
from src.hybrid_rag.exceptions import RAGError
from src.hybrid_rag.index_store import IndexManager
from src.hybrid_rag.models import create_chat_model, create_embeddings
from src.hybrid_rag.retrieval import HybridRAG, RetrievalParams

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the hybrid RAG assistant a question.")
    parser.add_argument("question")
    parser.add_argument("--sources", action="store_true", help="always show source chunks")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    try:
        settings = Settings.from_env()
        manager = IndexManager(settings, create_embeddings(settings))
        manager.load()
        if manager.load_error:
            print(f"Index problem: {manager.load_error}", file=sys.stderr)
            return 1
        rag = HybridRAG(manager, create_chat_model(settings), settings.max_query_chars)
        params = RetrievalParams(top_k=args.top_k or settings.top_k,
                                 bm25_weight=settings.bm25_weight)
        answer = rag.ask(args.question, params, always_show_sources=args.sources)
    except (RAGError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(answer.text)
    for doc in answer.sources:
        page = doc.metadata.get("page")
        where = f"{doc.metadata.get('source')}" + (f", p. {int(page) + 1}" if page is not None else "")
        print(f"\n--- {where}\n{doc.page_content}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
