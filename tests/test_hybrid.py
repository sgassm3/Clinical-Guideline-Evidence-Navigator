from dataclasses import dataclass

from clinical_guideline_evidence_navigator.ingestion import EvidencePassage
from clinical_guideline_evidence_navigator.retrieval import (
    HybridRetriever,
    RetrievedPassage,
)


@dataclass
class FixedRetriever:
    """Return a preset ranking so fusion behavior stays easy to inspect."""

    results: list[RetrievedPassage]

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RetrievedPassage]:
        return self.results[:top_k]


def test_hybrid_sums_rank_contributions_and_deduplicates_passages() -> None:
    shared = _result("shared", 0.7)
    lexical_only = _result("lexical-only", 0.6)
    semantic_only = _result("semantic-only", 0.9)
    retriever = HybridRetriever(
        FixedRetriever([lexical_only, shared]),
        FixedRetriever([shared, semantic_only]),
        rank_constant=1,
    )

    results = retriever.search("question", top_k=3)

    assert [result.passage.passage_id for result in results] == [
        "shared",
        "lexical-only",
        "semantic-only",
    ]
    assert [result.score for result in results] == [
        1 / 3 + 1 / 2,
        1 / 2,
        1 / 3,
    ]


def test_hybrid_respects_top_k() -> None:
    retriever = _make_hybrid_retriever()

    results = retriever.search("question", top_k=1)

    assert [result.passage.passage_id for result in results] == ["shared"]


def test_hybrid_respects_min_score() -> None:
    retriever = _make_hybrid_retriever()

    results = retriever.search("question", min_score=0.6)
    no_matches = retriever.search("question", min_score=0.9)

    assert [result.passage.passage_id for result in results] == ["shared"]
    assert no_matches == []


def _make_hybrid_retriever() -> HybridRetriever:
    shared = _result("shared", 0.7)
    lexical_only = _result("lexical-only", 0.6)
    semantic_only = _result("semantic-only", 0.9)
    return HybridRetriever(
        FixedRetriever([lexical_only, shared]),
        FixedRetriever([shared, semantic_only]),
        rank_constant=1,
    )


def _result(passage_id: str, score: float) -> RetrievedPassage:
    passage = EvidencePassage(
        passage_id=passage_id,
        source_id="example-source",
        source_title="Example source",
        source_url="https://example.org/workflow",
        source_publisher="Example publisher",
        page_reviewed="2025-03",
        section="Discharge workflow",
        text="A short workflow passage.",
    )
    return RetrievedPassage(passage=passage, score=score)
