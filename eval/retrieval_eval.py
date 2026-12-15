"""Compare lexical and semantic retrieval against labeled workflow questions."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import yaml

from clinical_guideline_evidence_navigator.ingestion import EvidencePassage, ingest_catalog
from clinical_guideline_evidence_navigator.ingestion.sources import SourceAccessError
from clinical_guideline_evidence_navigator.retrieval import (
    EmbeddingProviderError,
    HybridRetriever,
    OllamaEmbeddingRetriever,
    RetrievedPassage,
    TfidfRetriever,
)


class Retriever(Protocol):
    """The search interface shared by the lexical and embedding retrievers."""

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RetrievedPassage]:
        """Return passages ordered by relevance to a question."""


@dataclass(frozen=True)
class EvaluationQuestion:
    id: str
    question: str
    answerable: bool
    expected_source_ids: frozenset[str]
    category: str = "standard"
    expected_sections: frozenset[str] = frozenset()
    required_answer_phrases: tuple[str, ...] = ()


@dataclass(frozen=True)
class QuestionResult:
    question: EvaluationQuestion
    retrieved: tuple[RetrievedPassage, ...]
    relevant_rank: int | None
    evidence_rank: int | None


@dataclass(frozen=True)
class CutoffMetrics:
    min_score: float
    precision: float
    recall: float
    f1: float
    specificity: float
    false_accept_rate: float


@dataclass(frozen=True)
class EvaluationReport:
    top_k: int
    max_false_accept_rate: float
    recall_at_k: float
    mean_reciprocal_rank: float
    section_recall_at_k: float | None
    section_mean_reciprocal_rank: float | None
    recommended_min_score: float
    cutoff_metrics: CutoffMetrics
    question_results: tuple[QuestionResult, ...]


def load_questions(path: Path) -> list[EvaluationQuestion]:
    """Read and validate the small YAML evaluation set."""
    with path.open("r", encoding="utf-8") as questions_file:
        data = yaml.safe_load(questions_file)

    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise ValueError(f"The evaluation file has no 'questions' list: {path}")

    questions = []
    seen_ids = set()
    for item in data["questions"]:
        if not isinstance(item, dict):
            raise ValueError("Each evaluation question must be a mapping.")

        question_id = item.get("id")
        question_text = item.get("question")
        expected_sources = item.get("expected_source_ids")
        if not question_id or not question_text or not isinstance(expected_sources, list):
            raise ValueError("Each question needs an id, question, and expected_source_ids list.")
        if question_id in seen_ids:
            raise ValueError(f"Duplicate evaluation question id: {question_id}")
        seen_ids.add(question_id)

        answerable = item.get("answerable")
        if not isinstance(answerable, bool):
            raise ValueError(f"Question '{question_id}' must have a boolean answerable label.")
        category = item.get("category", "standard")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Question '{question_id}' must have a non-empty category.")
        expected_sections = item.get("expected_sections", [])
        if not isinstance(expected_sections, list) or any(
            not isinstance(section, str) or not section.strip()
            for section in expected_sections
        ):
            raise ValueError(f"Question '{question_id}' expected_sections must be a list of names.")
        required_answer_phrases = item.get("required_answer_phrases", [])
        if not isinstance(required_answer_phrases, list) or any(
            not isinstance(phrase, str) or not phrase.strip()
            for phrase in required_answer_phrases
        ):
            raise ValueError(
                f"Question '{question_id}' required_answer_phrases must be a list of phrases."
            )
        if answerable != bool(expected_sources):
            raise ValueError(
                f"Question '{question_id}' must list expected sources when answerable "
                "and no expected sources when unanswerable."
            )

        questions.append(
            EvaluationQuestion(
                id=str(question_id),
                question=str(question_text),
                answerable=answerable,
                expected_source_ids=frozenset(str(source_id) for source_id in expected_sources),
                category=category,
                expected_sections=frozenset(expected_sections),
                required_answer_phrases=tuple(required_answer_phrases),
            )
        )

    return questions


def evaluate_retrieval(
    retriever: Retriever,
    questions: list[EvaluationQuestion],
    top_k: int = 3,
    max_false_accept_rate: float = 0.0,
) -> EvaluationReport:
    """Score ranking quality and choose a score cutoff from the labeled set.

    A query is treated as successfully answerable when at least one expected
    source appears above the cutoff. For an unanswerable query, any returned
    passage counts as a false acceptance. This is a retrieval proxy, not a
    verification that a passage supports a generated claim.
    """
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if not questions:
        raise ValueError("At least one evaluation question is required.")
    if not any(question.answerable for question in questions):
        raise ValueError("The evaluation set needs at least one answerable question.")
    if not any(not question.answerable for question in questions):
        raise ValueError("The evaluation set needs at least one unanswerable question.")

    results = []
    for question in questions:
        # Keep all nonzero matches for offline cutoff tuning.
        retrieved = tuple(
            match
            for match in retriever.search(question.question, top_k=top_k, min_score=0.0)
            if match.score > 0.0
        )
        relevant_rank = next(
            (
                rank
                for rank, match in enumerate(retrieved, start=1)
                if match.passage.source_id in question.expected_source_ids
            ),
            None,
        )
        evidence_rank = next(
            (
                rank
                for rank, match in enumerate(retrieved, start=1)
                if _matches_expected_evidence(question, match)
            ),
            None,
        )
        results.append(QuestionResult(question, retrieved, relevant_rank, evidence_rank))

    answerable_results = [result for result in results if result.question.answerable]
    recall_at_k = sum(result.relevant_rank is not None for result in answerable_results) / len(
        answerable_results
    )
    reciprocal_ranks = [
        1.0 / result.relevant_rank if result.relevant_rank is not None else 0.0
        for result in answerable_results
    ]
    mean_reciprocal_rank = sum(reciprocal_ranks) / len(reciprocal_ranks)

    section_labeled_results = [
        result
        for result in answerable_results
        if result.question.expected_sections
    ]
    section_reciprocal_ranks = [
        1.0 / result.evidence_rank if result.evidence_rank is not None else 0.0
        for result in section_labeled_results
    ]

    cutoff_metrics = tune_cutoff(results, max_false_accept_rate)
    return EvaluationReport(
        top_k=top_k,
        max_false_accept_rate=max_false_accept_rate,
        recall_at_k=recall_at_k,
        mean_reciprocal_rank=mean_reciprocal_rank,
        section_recall_at_k=(
            sum(result.evidence_rank is not None for result in section_labeled_results)
            / len(section_labeled_results)
            if section_labeled_results
            else None
        ),
        section_mean_reciprocal_rank=(
            sum(section_reciprocal_ranks) / len(section_reciprocal_ranks)
            if section_reciprocal_ranks
            else None
        ),
        recommended_min_score=cutoff_metrics.min_score,
        cutoff_metrics=cutoff_metrics,
        question_results=tuple(results),
    )


def tune_cutoff(
    results: list[QuestionResult],
    max_false_accept_rate: float = 0.0,
) -> CutoffMetrics:
    """Maximize F1 while staying within the allowed false-accept rate."""
    if not 0.0 <= max_false_accept_rate <= 1.0:
        raise ValueError("max_false_accept_rate must be between zero and one.")
    if not any(result.question.answerable for result in results):
        raise ValueError("Cutoff tuning needs at least one answerable question.")
    if not any(not result.question.answerable for result in results):
        raise ValueError("Cutoff tuning needs at least one unanswerable question.")

    candidate_scores = {0.0, 1.0}
    for result in results:
        candidate_scores.update(match.score for match in result.retrieved)

    metrics = [
        _measure_cutoff(results, score)
        for score in candidate_scores
    ]
    safe_metrics = [
        item for item in metrics if item.false_accept_rate <= max_false_accept_rate
    ]
    return max(
        safe_metrics,
        key=lambda item: (item.f1, item.specificity, item.min_score),
    )


def _measure_cutoff(results: list[QuestionResult], min_score: float) -> CutoffMetrics:
    true_positive = false_positive = false_negative = true_negative = 0

    for result in results:
        accepted = [match for match in result.retrieved if match.score >= min_score]
        if result.question.answerable:
            retrieved_expected_evidence = any(
                _matches_expected_evidence(result.question, match)
                for match in accepted
            )
            if retrieved_expected_evidence:
                true_positive += 1
            else:
                false_negative += 1
        elif accepted:
            false_positive += 1
        else:
            true_negative += 1

    precision = _ratio(true_positive, true_positive + false_positive)
    recall = _ratio(true_positive, true_positive + false_negative)
    f1 = _ratio(2 * precision * recall, precision + recall)
    specificity = _ratio(true_negative, true_negative + false_positive)
    false_accept_rate = _ratio(false_positive, false_positive + true_negative)

    return CutoffMetrics(
        min_score=min_score,
        precision=precision,
        recall=recall,
        f1=f1,
        specificity=specificity,
        false_accept_rate=false_accept_rate,
    )


def _matches_expected_evidence(
    question: EvaluationQuestion, match: RetrievedPassage
) -> bool:
    if match.passage.source_id not in question.expected_source_ids:
        return False
    return not question.expected_sections or match.passage.section in question.expected_sections


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _print_report(name: str, report: EvaluationReport) -> None:
    print(f"\n{name}")
    print(f"Evaluated {len(report.question_results)} questions at k={report.top_k}")
    print(f"Recall@{report.top_k}: {report.recall_at_k:.3f}")
    print(f"MRR@{report.top_k}: {report.mean_reciprocal_rank:.3f}")
    if report.section_recall_at_k is not None:
        print(
            f"Expected-section Recall@{report.top_k}: "
            f"{report.section_recall_at_k:.3f} "
            f"(MRR={report.section_mean_reciprocal_rank:.3f})"
        )
    print(f"Maximum false accept rate: {report.max_false_accept_rate:.3f}")
    if report.cutoff_metrics.f1 == 0.0:
        print("Suggested min_score: none (no useful cutoff met the false-accept constraint)")
    else:
        print(f"Suggested min_score: {report.recommended_min_score:.3f}")
    print(f"Cutoff F1: {report.cutoff_metrics.f1:.3f}")
    print(f"False accept rate: {report.cutoff_metrics.false_accept_rate:.3f}")
    for result in report.question_results:
        best_score = result.retrieved[0].score if result.retrieved else 0.0
        relevant_rank = result.relevant_rank if result.relevant_rank is not None else "none"
        evidence_rank = result.evidence_rank if result.evidence_rank is not None else "none"
        print(
            f"{result.question.id}: top_score={best_score:.4f}, "
            f"source_rank={relevant_rank}, evidence_rank={evidence_rank}"
        )


def main() -> None:
    """Run the evaluation against the current curated AHRQ pages."""
    project_root = Path(__file__).resolve().parents[1]
    try:
        passages: list[EvidencePassage] = ingest_catalog(
            project_root / "data" / "sources.yaml"
        )
    except SourceAccessError as error:
        raise SystemExit(f"Could not load evaluation sources: {error}") from error

    questions = load_questions(project_root / "eval" / "questions.yaml")
    lexical_retriever = TfidfRetriever(passages)
    lexical_report = evaluate_retrieval(lexical_retriever, questions)
    _print_report("TF-IDF", lexical_report)

    try:
        embedding_retriever = OllamaEmbeddingRetriever(passages)
    except EmbeddingProviderError as error:
        print(f"\nEmbedding evaluation skipped: {error}")
        print("Download the embedding model with: ollama pull nomic-embed-text")
        return

    embedding_report = evaluate_retrieval(embedding_retriever, questions)
    _print_report(f"Ollama embeddings ({embedding_retriever.model})", embedding_report)

    hybrid_retriever = HybridRetriever(lexical_retriever, embedding_retriever)
    hybrid_report = evaluate_retrieval(hybrid_retriever, questions)
    _print_report(
        f"Hybrid reciprocal rank fusion (constant={hybrid_retriever.rank_constant})",
        hybrid_report,
    )


if __name__ == "__main__":
    main()
