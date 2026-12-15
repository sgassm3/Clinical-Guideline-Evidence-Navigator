import pytest

from clinical_guideline_evidence_navigator.ingestion import EvidencePassage
from clinical_guideline_evidence_navigator.retrieval import TfidfRetriever
from clinical_guideline_evidence_navigator.retrieval.query_expansion import expand_query


def test_search_ranks_relevant_passage_first() -> None:
    passages = [
        _passage("appointments", "Schedule follow-up appointments before discharge."),
        _passage("monitoring", "Track implementation measures during the program."),
    ]
    retriever = TfidfRetriever(passages)

    results = retriever.search(
        "How should follow-up appointments be arranged?",
        min_score=0.0,
    )

    assert results[0].passage.passage_id == "appointments"
    assert results[0].score > results[1].score


def test_search_filters_weak_matches() -> None:
    passages = [
        _passage("call", "Call the patient after discharge."),
        _passage("measures", "Measure whether the discharge process was completed."),
    ]
    retriever = TfidfRetriever(passages)

    results = retriever.search("intergalactic spacecraft", top_k=1)

    assert results == []


def test_search_respects_top_k() -> None:
    passages = [
        _passage("call", "Call the patient after discharge."),
        _passage("plan", "Review the discharge plan with the patient."),
    ]
    retriever = TfidfRetriever(passages)

    results = retriever.search("patient discharge", top_k=1, min_score=0.0)

    assert len(results) == 1


def test_search_keeps_negation_terms_in_the_vocabulary() -> None:
    passages = [
        _passage("not-approved", "Do not schedule the call before discharge."),
        _passage("approved", "Schedule the call before discharge."),
    ]
    retriever = TfidfRetriever(passages)

    results = retriever.search("not", min_score=0.1)

    assert [result.passage.passage_id for result in results] == ["not-approved"]


def test_search_matches_related_word_forms_in_section_headings() -> None:
    passages = [
        _passage(
            "documenting-call",
            "Document calls in the medical record for quality improvement.",
            section="Documenting Your Call",
        ),
        _passage(
            "call-followup",
            "Arrange a specialist visit before the patient leaves the hospital.",
            section="Appointment Scheduling",
        ),
    ]
    retriever = TfidfRetriever(passages)

    results = retriever.search(
        "What information should be documented after the postdischarge follow-up call?"
    )

    assert results[0].passage.passage_id == "documenting-call"


def test_search_returns_no_results_for_blank_question() -> None:
    retriever = TfidfRetriever([_passage("one", "Prepare the discharge plan.")])

    assert retriever.search("   ") == []


def test_query_expansion_adds_tool_language_for_followup_call_preparation() -> None:
    questions = [
        "What should staff review before making a postdischarge follow-up call?",
        "What should staff prepare before a post-discharge follow-up phone call?",
        "What should staff review before a follow-up phone call after discharge?",
    ]

    for question in questions:
        expanded = expand_query(question)
        assert "Review Health History and Discharge Plans" in expanded
        assert "AHCP" in expanded


def test_query_expansion_leaves_unrelated_questions_unchanged() -> None:
    question = "How soon should the discharge summary be sent to the primary care clinician?"

    assert expand_query(question) == question


def test_query_expansion_adds_tool_language_for_broad_teach_back_question() -> None:
    expanded = expand_query("How can we check that someone knows what to do once they get home?")

    assert "Assess the Degree of Patient Understanding" in expanded
    assert "Teach-Back" in expanded
    assert "own words" in expanded


def test_query_expansion_adds_tool_language_for_pending_test_result_question() -> None:
    expanded = expand_query("If a lab result is not back by discharge, what should happen next?")

    assert "Follow Up on Test or Lab Results That Are Pending at Discharge" in expanded
    assert "who will follow up" in expanded


def test_broad_followup_call_question_finds_the_preparation_section() -> None:
    retriever = TfidfRetriever(
        [
            _passage(
                "monitoring",
                "Monitor whether patients receive postdischarge care.",
                section="Are Patients Receiving Postdischarge Care?",
            ),
            _passage(
                "preparation",
                "Before calling, review the discharge summary, AHCP, and educator notes.",
                section="Review Health History and Discharge Plans",
            ),
        ]
    )

    results = retriever.search(
        "What should staff review before making a postdischarge follow-up call?",
        top_k=1,
        min_score=0.0,
    )

    assert results[0].passage.passage_id == "preparation"


def test_retriever_requires_passages() -> None:
    with pytest.raises(ValueError, match="At least one evidence passage"):
        TfidfRetriever([])


@pytest.mark.parametrize(
    ("top_k", "min_score"),
    [(0, 0.1), (1, -0.1), (1, 1.1)],
)
def test_search_rejects_invalid_limits(top_k: int, min_score: float) -> None:
    retriever = TfidfRetriever([_passage("one", "Prepare the discharge plan.")])

    with pytest.raises(ValueError):
        retriever.search("discharge", top_k=top_k, min_score=min_score)


def _passage(
    passage_id: str,
    text: str,
    section: str = "Discharge workflow",
) -> EvidencePassage:
    return EvidencePassage(
        passage_id=passage_id,
        source_id="example_source",
        source_title="Example source",
        source_url="https://example.org/workflow",
        source_publisher="Example publisher",
        page_reviewed="2025-03",
        section=section,
        text=text,
    )
