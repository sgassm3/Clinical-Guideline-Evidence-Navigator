"""Search curated evidence passages."""

from .tfidf import RetrievedPassage, TfidfRetriever
from .embeddings import EmbeddingProviderError, OllamaEmbeddingRetriever

__all__ = [
    "EmbeddingProviderError",
    "OllamaEmbeddingRetriever",
    "RetrievedPassage",
    "TfidfRetriever",
]

