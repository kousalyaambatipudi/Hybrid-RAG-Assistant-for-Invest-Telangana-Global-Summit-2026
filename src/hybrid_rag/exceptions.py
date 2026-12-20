"""Domain-specific exceptions so callers can handle failures precisely."""


class RAGError(Exception):
    """Base class for all application errors."""


class ConfigurationError(RAGError):
    """Missing or invalid configuration (e.g. no API key)."""


class DataSourceError(RAGError):
    """The source PDF could not be downloaded, validated or read."""


class IngestionError(RAGError):
    """Chunking, embedding or index persistence failed."""


class IndexIntegrityError(RAGError):
    """The persisted index is missing or fails its checksum verification."""


class InvalidQueryError(RAGError):
    """The user's question failed validation."""


class RetrievalError(RAGError):
    """Retrieval or answer generation failed."""
