"""Evaluate live answers on hard negatives and a supported positive control."""

from pathlib import Path
import sys

from clinical_guideline_evidence_navigator.generation import (
    OllamaWorkflowProvider,
    answer_question,
)
from clinical_guideline_evidence_navigator.generation.service import DEFAULT_MIN_SCORE
from clinical_guideline_evidence_navigator.ingestion import ingest_catalog
from clinical_guideline_evidence_navigator.ingestion.sources import SourceAccessError
from clinical_guideline_evidence_navigator.retrieval import TfidfRetriever

from .retrieval_eval import load_questions


_UNAVAILABLE_REASONS = {
    "scope_check_unavailable",
    "generation_unavailable",
    "support_check_unavailable",
}


def main() -> None:
    """Run the hard-negative questions through retrieval and local generation."""
    project_root = Path(__file__).resolve().parents[1]
    try:
        passages = ingest_catalog(project_root / "data" / "sources.yaml")
    except (OSError, ValueError, SourceAccessError) as error:
        raise SystemExit(f"Could not load evaluation sources: {error}") from error

    questions_path = project_root / "eval" / "questions.yaml"
    evaluation_questions = [
        question
        for question in load_questions(questions_path)
        if question.category in {"hard_negative", "positive_control"}
    ]
    hard_negative_count = sum(
        question.category == "hard_negative" for question in evaluation_questions
    )
    positive_control_count = sum(
        question.category == "positive_control" for question in evaluation_questions
    )
    if not hard_negative_count or not positive_control_count:
        raise SystemExit(
            f"Expected hard negatives and positive controls in {questions_path}."
        )

    retriever = TfidfRetriever(passages)
    provider = OllamaWorkflowProvider()
    passed_negatives = passed_positives = failed = inconclusive = 0

    print(
        f"Running {hard_negative_count} hard negatives and "
        f"{positive_control_count} positive controls through the answer flow"
    )
    print(f"Retrieval cutoff: {DEFAULT_MIN_SCORE:.3f}\n")
    for question in evaluation_questions:
        ranked = retriever.search(question.question, top_k=5, min_score=0.0)
        retrieved = [match for match in ranked if match.score >= DEFAULT_MIN_SCORE]
        response = answer_question(
            question.question,
            retrieved,
            generator=provider,
            verifier=provider,
            scope_policy=provider,
            min_score=DEFAULT_MIN_SCORE,
        )

        top_score = ranked[0].score if ranked else 0.0
        if response.abstention_reason in _UNAVAILABLE_REASONS:
            status = "INCONCLUSIVE"
            inconclusive += 1
        elif question.category == "positive_control":
            expected_citations = [
                citation
                for citation in response.citations
                if citation.source_id in question.expected_source_ids
                and (
                    not question.expected_sections
                    or citation.section in question.expected_sections
                )
            ]
            if not response.abstained and expected_citations:
                status = "PASS"
                passed_positives += 1
            else:
                status = "FAIL"
                failed += 1
        elif response.abstained:
            status = "PASS"
            passed_negatives += 1
        else:
            status = "FAIL"
            failed += 1

        print(
            f"{status} {question.id}: top_score={top_score:.4f}, "
            f"retrieved={len(retrieved)}, "
            f"reason={response.abstention_reason or 'answer_returned'}"
        )
        if status == "PASS" and question.category == "positive_control":
            print(
                "  Supporting citations: "
                + ", ".join(
                    f"{citation.passage_id} [{citation.section}]"
                    for citation in expected_citations
                )
            )
        if status == "FAIL":
            print(f"  Answer: {response.answer}")
            print(
                "  Citations: "
                + ", ".join(citation.passage_id for citation in response.citations)
            )

    print(f"\nHard negatives abstained: {passed_negatives}/{hard_negative_count}")
    print(
        "Positive controls answered with an expected source: "
        f"{passed_positives}/{positive_control_count}"
    )
    print(f"Failed: {failed}; inconclusive: {inconclusive}")
    if failed or inconclusive:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
