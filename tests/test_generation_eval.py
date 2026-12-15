from pathlib import Path

from clinical_guideline_evidence_navigator.generation import Citation, NavigatorResponse
from eval.generation_eval import _preserves_required_phrases, _qualifier_control_passes
from eval.retrieval_eval import load_questions


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_caregiver_answer_must_preserve_the_source_qualifier() -> None:
    questions = load_questions(PROJECT_ROOT / "eval" / "questions.yaml")
    question = next(
        question
        for question in questions
        if question.id == "caregiver_support_qualification"
    )

    assert _preserves_required_phrases(
        question,
        "In some cases, involve a caregiver in teaching and confirm their understanding.",
    )
    assert not _preserves_required_phrases(
        question,
        "Caregivers should always be involved in teaching and confirm their understanding.",
    )


def test_qualifier_control_accepts_rejection_but_not_an_uncaveated_answer() -> None:
    questions = load_questions(PROJECT_ROOT / "eval" / "questions.yaml")
    question = next(
        question
        for question in questions
        if question.id == "caregiver_support_qualification"
    )
    citation = Citation(
        passage_id="red_tool_3_continued:0036",
        source_id="red_tool_3_continued",
        source_title="Tool 3 Continued",
        source_url="https://example.org/tool-3",
        page_reviewed="2025-03",
        section="What If My Patient Cannot Understand the Discharge Plan?",
        excerpt="In some cases this will include care and support from caregivers.",
    )

    rejected_draft = NavigatorResponse(
        answer="Insufficient evidence in the indexed sources",
        citations=(),
        abstained=True,
        abstention_reason="unsupported_claim",
    )
    overgeneralized_answer = NavigatorResponse(
        answer="Caregivers should always be involved.",
        citations=(citation,),
        abstained=False,
    )
    qualified_answer = NavigatorResponse(
        answer="In some cases, involve a caregiver in the teaching process.",
        citations=(citation,),
        abstained=False,
    )

    assert _qualifier_control_passes(question, rejected_draft)
    assert _qualifier_control_passes(question, qualified_answer)
    assert not _qualifier_control_passes(question, overgeneralized_answer)
