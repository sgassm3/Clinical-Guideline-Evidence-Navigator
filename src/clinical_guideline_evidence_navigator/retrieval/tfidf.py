"""A small, local TF-IDF retriever for the curated evidence passages."""

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import Normalizer

from clinical_guideline_evidence_navigator.ingestion import EvidencePassage

from .query_expansion import expand_query


@dataclass(frozen=True)
class RetrievedPassage:
    """A passage and its retrieval score for a particular query."""

    passage: EvidencePassage
    score: float


class TfidfRetriever:
    """Rank source passages by how closely their words match the question."""

    def __init__(self, passages: list[EvidencePassage]) -> None:
        if not passages:
            raise ValueError("At least one evidence passage is required.")

        self._passages = passages
        self._vectorizer = make_pipeline(
            FeatureUnion(
                [
                    ("words", TfidfVectorizer(ngram_range=(1, 2))),
                    (
                        "characters",
                        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
                    ),
                ],
                transformer_weights={"words": 1.0, "characters": 2.0},
            ),
            Normalizer(),
        )
        documents = [f"{passage.section}\n{passage.text}" for passage in passages]
        self._passage_vectors = self._vectorizer.fit_transform(documents)

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.262,
    ) -> list[RetrievedPassage]:
        """Return relevant passages in score order, omitting weak matches.

        The default cutoff is the current evaluation-set recommendation. It is
        provisional because the evaluation set is small and does not validate
        whether a passage supports a generated claim.
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between zero and one.")
        if not query.strip():
            return []

        query_vector = self._vectorizer.transform([expand_query(query)])
        scores = (self._passage_vectors @ query_vector.T).toarray().ravel()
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
