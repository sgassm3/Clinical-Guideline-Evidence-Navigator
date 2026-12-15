"""Evaluate live answers on hard negatives and a supported positive control."""

from pathlib import Path
import sys

from clinical_guideline_evidence_navigator.generation import (
    NavigatorResponse,
    OllamaWorkflowProvider,
    answer_question,
)
from clinical_guideline_evidence_navigator.generation.service import DEFAULT_MIN_SCORE
from clinical_guideline_evidence_navigator.ingestion import ingest_catalog
from clinical_guideline_evidence_navigator.ingestion.sources import SourceAccessError
from clinical_guideline_evidence_navigator.retrieval import TfidfRetriever

from .retrieval_eval import EvaluationQuestion, load_questions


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
        if question.category in {
            "hard_negative",
            "positive_control",
            "qualifier_control",
        }
    ]
    hard_negative_count = sum(
        question.category == "hard_negative" for question in evaluation_questions
    )
    positive_control_count = sum(
        question.category == "positive_control" for question in evaluation_questions
    )
    qualifier_control_count = sum(
        question.category == "qualifier_control" for question in evaluation_questions
    )
    if not hard_negative_count or not positive_control_count or not qualifier_control_count:
        raise SystemExit(
            f"Expected hard negatives, positive controls, and a qualifier control in {questions_path}."
        )

    retriever = TfidfRetriever(passages)
    provider = OllamaWorkflowProvider()
    passed_negatives = passed_positives = passed_qualifiers = failed = inconclusive = 0

    print(
        f"Running {hard_negative_count} hard negatives and "
        f"{positive_control_count} positive controls and {qualifier_control_count} qualifier "
        "control through the answer flow"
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
            preserves_qualifiers = _preserves_required_phrases(
                question, response.answer
            )
            if not response.abstained and expected_citations and preserves_qualifiers:
                status = "PASS"
                passed_positives += 1
            else:
                status = "FAIL"
                failed += 1
        elif question.category == "qualifier_control":
            if _qualifier_control_passes(question, response):
                status = "PASS"
                passed_qualifiers += 1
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
        elif status == "PASS" and question.category == "qualifier_control":
            if response.abstained:
                print("  Unsafe or unsupported draft was rejected by the support check.")
            else:
                print(
                    "  Supporting citations: "
                    + ", ".join(
                        f"{citation.passage_id} [{citation.section}]"
                        for citation in response.citations
                    )
                )
        if status == "FAIL":
            print(f"  Answer: {response.answer}")
            missing_phrases = [
                phrase
                for phrase in question.required_answer_phrases
                if phrase.casefold() not in response.answer.casefold()
            ]
            if missing_phrases:
                print(f"  Missing required qualifier(s): {', '.join(missing_phrases)}")
            print(
                "  Citations: "
                + ", ".join(citation.passage_id for citation in response.citations)
            )

    print(f"\nHard negatives abstained: {passed_negatives}/{hard_negative_count}")
    print(
        "Positive controls answered with an expected source: "
        f"{passed_positives}/{positive_control_count}"
    )
    print(f"Qualifier regressions safely handled: {passed_qualifiers}/{qualifier_control_count}")
    print(f"Failed: {failed}; inconclusive: {inconclusive}")
    if failed or inconclusive:
        raise SystemExit(1)


def _preserves_required_phrases(question: EvaluationQuestion, answer: str) -> bool:
    """Check answer text for qualifiers explicitly labeled in the evaluation set."""
    normalized_answer = answer.casefold()
    return all(
        phrase.casefold() in normalized_answer
        for phrase in question.required_answer_phrases
    )


def _qualifier_control_passes(
    question: EvaluationQuestion, response: NavigatorResponse
) -> bool:
    """Pass only a qualified, cited answer or a fail-closed rejection of its draft."""
    if response.abstained:
        return response.abstention_reason == "unsupported_claim"

    has_expected_citation = any(
        citation.source_id in question.expected_source_ids
        and (
            not question.expected_sections
            or citation.section in question.expected_sections
        )
        for citation in response.citations
    )
    return has_expected_citation and _preserves_required_phrases(question, response.answer)


if __name__ == "__main__":
    main()
