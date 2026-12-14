"""Search curated evidence passages."""

from .tfidf import RetrievedPassage, TfidfRetriever
from .embeddings import EmbeddingProviderError, OllamaEmbeddingRetriever
from .hybrid import HybridRetriever

__all__ = [
    "EmbeddingProviderError",
    "HybridRetriever",
    "OllamaEmbeddingRetriever",
    "RetrievedPassage",
    "TfidfRetriever",
]

