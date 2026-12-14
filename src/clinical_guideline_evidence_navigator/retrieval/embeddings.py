"""Semantic passage search using embeddings from a local Ollama server."""

import os
from collections.abc import Sequence

import httpx
import numpy as np

from clinical_guideline_evidence_navigator.ingestion import EvidencePassage

from .query_expansion import expand_query
from .tfidf import RetrievedPassage


class EmbeddingProviderError(RuntimeError):
    """An embedding could not be created by the local Ollama server."""


class OllamaEmbeddingRetriever:
    """Rank passages by cosine similarity from a local embedding model."""

    def __init__(
        self,
        passages: list[EvidencePassage],
        model: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if not passages:
            raise ValueError("At least one evidence passage is required.")

        self._passages = passages
        self.model = model or os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        self._client = client
        documents = [
            f"search_document: {passage.section}\n{passage.text}"
            for passage in passages
        ]
        self._passage_vectors = self._embed(documents)

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RetrievedPassage]:
        """Return the closest passages, with cosine scores mapped to 0..1."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between zero and one.")
        if not query.strip():
            return []

        expanded_query = expand_query(query)
        query_vector = self._embed([f"search_query: {expanded_query}"])[0]
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            return []

        passage_norms = np.linalg.norm(self._passage_vectors, axis=1)
        denominator = passage_norms * query_norm
        cosine_scores = np.divide(
            self._passage_vectors @ query_vector,
            denominator,
            out=np.zeros_like(passage_norms),
            where=denominator != 0,
        )
        # Keep scores compatible with the evaluator's 0..1 cutoff search.
        scores = (cosine_scores + 1.0) / 2.0
        ranked_indices = sorted(
            range(len(self._passages)),
            key=lambda index: (-scores[index], self._passages[index].passage_id),
        )

        results = []
        for index in ranked_indices:
            score = float(scores[index])
            if score < min_score:
                break
            results.append(RetrievedPassage(self._passages[index], score))
            if len(results) == top_k:
                break
        return results

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        request = {"model": self.model, "input": list(texts)}
        try:
            if self._client is not None:
                response = self._client.post(
                    "http://localhost:11434/api/embed",
                    json=request,
                )
                response.raise_for_status()
            else:
                with httpx.Client(timeout=120.0) as client:
                    response = client.post(
                        "http://localhost:11434/api/embed",
                        json=request,
                    )
                    response.raise_for_status()
        except httpx.HTTPError as error:
            raise EmbeddingProviderError(
                "Could not create local embeddings. Start Ollama and pull the configured "
                f"embedding model '{self.model}'."
            ) from error

        try:
            body = response.json()
            vectors = np.asarray(body["embeddings"], dtype=float)
        except (KeyError, TypeError, ValueError) as error:
            raise EmbeddingProviderError(
                "Ollama returned an invalid embedding response."
            ) from error

        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(texts)
            or vectors.shape[1] == 0
            or not np.isfinite(vectors).all()
        ):
            raise EmbeddingProviderError(
                "Ollama returned an incomplete or invalid set of embeddings."
            )
        return vectors
