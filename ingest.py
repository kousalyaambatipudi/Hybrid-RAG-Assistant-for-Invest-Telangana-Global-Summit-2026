"""CLI: python ingest.py   (indexes the sample summit report)"""
import logging
import sys

from src.hybrid_rag.config import Settings
from src.hybrid_rag.exceptions import RAGError
from src.hybrid_rag.index_store import IndexManager
from src.hybrid_rag.ingestion import ingest_sample_report
from src.hybrid_rag.models import create_embeddings

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        settings = Settings.from_env()
        manager = IndexManager(settings, create_embeddings(settings))
        manager.load()
        count = ingest_sample_report(manager, settings)
    except RAGError as exc:
        logging.error("Ingestion failed: %s", exc)
        return 1
    print(f"Indexed {count} chunks into {settings.index_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
