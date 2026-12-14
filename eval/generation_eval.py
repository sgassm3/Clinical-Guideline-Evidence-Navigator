"""Check that the live answer flow abstains on unsupported hard negatives."""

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
    hard_negatives = [
        question
        for question in load_questions(questions_path)
        if question.category == "hard_negative"
    ]
    if not hard_negatives:
        raise SystemExit(f"No hard-negative questions found in {questions_path}.")

    retriever = TfidfRetriever(passages)
    provider = OllamaWorkflowProvider()
    passed = failed = inconclusive = 0

    print(f"Running {len(hard_negatives)} hard negatives through the answer flow")
    print(f"Retrieval cutoff: {DEFAULT_MIN_SCORE:.3f}\n")
    for question in hard_negatives:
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
        elif response.abstained:
            status = "PASS"
            passed += 1
        else:
            status = "FAIL"
            failed += 1

        print(
            f"{status} {question.id}: top_score={top_score:.4f}, "
            f"retrieved={len(retrieved)}, "
            f"reason={response.abstention_reason or 'answer_returned'}"
        )
        if status == "FAIL":
            print(f"  Answer: {response.answer}")
            print(
                "  Citations: "
                + ", ".join(citation.passage_id for citation in response.citations)
            )

    print(
        f"\nSummary: {passed} abstained, {failed} answered, "
        f"{inconclusive} inconclusive."
    )
    if failed or inconclusive:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
