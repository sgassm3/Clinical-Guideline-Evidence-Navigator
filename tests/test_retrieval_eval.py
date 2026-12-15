from dataclasses import replace
from pathlib import Path

import pytest

from clinical_guideline_evidence_navigator.ingestion import EvidencePassage
from clinical_guideline_evidence_navigator.retrieval import TfidfRetriever
from eval.retrieval_eval import evaluate_retrieval, load_questions


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_load_questions_reads_answerable_and_unanswerable_examples() -> None:
    questions = load_questions(PROJECT_ROOT / "eval" / "questions.yaml")
    appointment_question = next(
        question for question in questions if question.id == "followup_appointments"
    )

    assert len(questions) == 26
    assert any(question.answerable for question in questions)
    assert any(not question.answerable for question in questions)
    assert appointment_question.expected_source_ids == {
        "red_tool_3",
        "red_tool_3_continued",
    }
    broad_question = next(
        question for question in questions if question.id == "phone_call_preparation_broad"
    )
    assert broad_question.expected_sections == {"Review Health History and Discharge Plans"}
    assert sum(bool(question.expected_sections) for question in questions) == 6
    assert all(
        question.expected_source_ids if question.answerable else not question.expected_source_ids
        for question in questions
    )


def test_evaluation_reports_ranking_metrics_and_tunes_cutoff() -> None:
    passages = [
        _passage("follow-up", "Follow-up appointments should be arranged before discharge."),
        _passage("medication", "Review the medication list with the care team."),
    ]
    questions = load_questions(PROJECT_ROOT / "eval" / "questions.yaml")
    focused_questions = [
        question
        for question in questions
        if question.id in {"followup_appointments", "individual_insulin_dose"}
    ]

    report = evaluate_retrieval(TfidfRetriever(passages), focused_questions, top_k=2)

    assert report.recall_at_k == 1.0
    assert report.mean_reciprocal_rank == 1.0
    assert report.section_recall_at_k is None
    assert 0.0 <= report.recommended_min_score <= 1.0
    assert report.max_false_accept_rate == 0.0
    assert report.cutoff_metrics.false_accept_rate == 0.0


def test_evaluation_requires_both_answerability_labels() -> None:
    questions = load_questions(PROJECT_ROOT / "eval" / "questions.yaml")
    answerable_only = [question for question in questions if question.answerable]
    retriever = TfidfRetriever([_passage("follow-up", "Follow-up appointments after discharge.")])

    with pytest.raises(ValueError, match="unanswerable question"):
        evaluate_retrieval(retriever, answerable_only)


def test_section_labels_require_the_expected_supporting_section() -> None:
    passages = [
        _passage(
            "wrong-section",
            "Before the postdischarge follow-up call, review general workflow information.",
            section="Purpose of This Tool",
        ),
        _passage(
            "supporting-section",
            "Review the discharge summary and care plan.",
            section="Review Health History and Discharge Plans",
        ),
    ]
    questions = load_questions(PROJECT_ROOT / "eval" / "questions.yaml")
    broad_question = next(
        question for question in questions if question.id == "phone_call_preparation_broad"
    )
    source_only_question = replace(
        broad_question,
        question="What general workflow is used for postdischarge follow-up calls?",
    )

    report = evaluate_retrieval(
        TfidfRetriever(passages),
        [
            source_only_question,
            next(question for question in questions if question.id == "individual_insulin_dose"),
        ],
        top_k=1,
    )

    result = next(
        result for result in report.question_results
        if result.question.id == "phone_call_preparation_broad"
    )
    assert result.relevant_rank == 1
    assert result.evidence_rank is None
    assert report.section_recall_at_k == 0.0


def _passage(
    passage_id: str, text: str, section: str = "Discharge workflow"
) -> EvidencePassage:
    source_id = "red_tool_3" if passage_id == "follow-up" else "red_tool_5"
    return EvidencePassage(
        passage_id=passage_id,
        source_id=source_id,
        source_title="Example source",
        source_url="https://example.org/workflow",
        source_publisher="Example publisher",
        page_reviewed="2025-03",
        section=section,
        text=text,
    )
