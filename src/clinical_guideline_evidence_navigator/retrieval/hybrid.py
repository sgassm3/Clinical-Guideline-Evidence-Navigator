"""Combine lexical and semantic result lists using reciprocal rank fusion."""

from typing import Protocol

from clinical_guideline_evidence_navigator.ingestion import EvidencePassage

from .tfidf import RetrievedPassage


class PassageRetriever(Protocol):
    """The shared search interface used by the fusion retriever."""

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RetrievedPassage]:
        """Return passages ordered by relevance to a query."""


class HybridRetriever:
    """Combine two ranked lists without comparing their score scales."""

    def __init__(
        self,
        lexical_retriever: PassageRetriever,
        semantic_retriever: PassageRetriever,
        rank_constant: int = 60,
        candidate_depth: int = 20,
    ) -> None:
        if rank_constant <= 0:
            raise ValueError("rank_constant must be greater than zero.")
        if candidate_depth <= 0:
            raise ValueError("candidate_depth must be greater than zero.")

        self._retrievers = (lexical_retriever, semantic_retriever)
        self.rank_constant = rank_constant
        self.candidate_depth = candidate_depth

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RetrievedPassage]:
        """Return passages sorted by the sum of reciprocal rank contributions."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between zero and one.")
        if not query.strip():
            return []

        fusion_scores: dict[str, float] = {}
        passages_by_id: dict[str, EvidencePassage] = {}
        search_depth = max(top_k, self.candidate_depth)

        for retriever in self._retrievers:
            ranked_passages = retriever.search(
                query,
                top_k=search_depth,
                min_score=0.0,
            )
            ranked_passages = [result for result in ranked_passages if result.score > 0.0]
            for rank, result in enumerate(ranked_passages, start=1):
                passage = result.passage
                passages_by_id[passage.passage_id] = passage
                fusion_scores[passage.passage_id] = fusion_scores.get(
                    passage.passage_id, 0.0
                ) + 1.0 / (self.rank_constant + rank)

        ordered_ids = sorted(
            fusion_scores,
            key=lambda passage_id: (-fusion_scores[passage_id], passage_id),
        )
        results = []
        for passage_id in ordered_ids:
            score = fusion_scores[passage_id]
            if score < min_score:
                break
            results.append(RetrievedPassage(passages_by_id[passage_id], score))
            if len(results) == top_k:
                break
        return results
