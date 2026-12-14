from collections.abc import Sequence

from clinical_guideline_evidence_navigator.generation import (
    ABSTENTION_TEXT,
    AnswerClaim,
    AnswerDraft,
    answer_question,
)
from clinical_guideline_evidence_navigator.ingestion import EvidencePassage
from clinical_guideline_evidence_navigator.retrieval import RetrievedPassage


def test_answer_question_returns_verified_claim_with_exact_citation() -> None:
    passage = _passage("Follow-up calls should be documented in the medical record.")
    claim = AnswerClaim("Document follow-up calls in the medical record.", (passage.passage_id,))
    generator = FakeGenerator(AnswerDraft((claim,)))
    verifier = FakeVerifier(supported=True)

    response = answer_question(
        "How should follow-up calls be recorded?",
        [RetrievedPassage(passage, 0.8)],
        generator,
        verifier,
        FakeScopePolicy(in_scope=True),
    )

    assert response.answer == claim.text
    assert response.abstained is False
    assert response.abstention_reason is None
    assert len(response.citations) == 1
    assert response.citations[0].passage_id == passage.passage_id
    assert response.citations[0].source_url == passage.source_url
    assert response.citations[0].excerpt == passage.text
    assert verifier.checked_passages == [passage]


def test_answer_question_abstains_out_of_scope_before_generation() -> None:
    generator = FakeGenerator(AnswerDraft(()))

    response = answer_question(
        "What insulin dose should this patient take?",
        [RetrievedPassage(_passage("Medication list."), 0.9)],
        generator,
        FakeVerifier(supported=True),
        FakeScopePolicy(in_scope=False),
    )

    assert response.answer == ABSTENTION_TEXT
    assert response.abstained is True
    assert response.abstention_reason == "out_of_scope"
    assert generator.called is False


def test_answer_question_abstains_when_retrieval_is_below_cutoff() -> None:
    generator = FakeGenerator(AnswerDraft(()))

    response = answer_question(
        "How are follow-up calls documented?",
        [RetrievedPassage(_passage("Document the call."), 0.2)],
        generator,
        FakeVerifier(supported=True),
        FakeScopePolicy(in_scope=True),
        min_score=0.262,
    )

    assert response.abstained is True
    assert response.abstention_reason == "insufficient_retrieval"
    assert generator.called is False


def test_answer_question_abstains_when_claim_has_no_citation() -> None:
    generator = FakeGenerator(AnswerDraft((AnswerClaim("Unsupported claim.", ()),)))

    response = answer_question(
        "How should calls be documented?",
        [RetrievedPassage(_passage("Document the call."), 0.8)],
        generator,
        FakeVerifier(supported=True),
        FakeScopePolicy(in_scope=True),
    )

    assert response.abstained is True
    assert response.abstention_reason == "missing_citation"
    assert response.citations == ()


def test_answer_question_abstains_for_unknown_passage_id() -> None:
    claim = AnswerClaim("Document the call.", ("not-retrieved",))
    response = answer_question(
        "How should calls be documented?",
        [RetrievedPassage(_passage("Document the call."), 0.8)],
        FakeGenerator(AnswerDraft((claim,))),
        FakeVerifier(supported=True),
        FakeScopePolicy(in_scope=True),
    )

    assert response.abstained is True
    assert response.abstention_reason == "unknown_citation"


def test_answer_question_abstains_when_verifier_rejects_claim() -> None:
    passage = _passage("The source only says to document calls.")
    claim = AnswerClaim("The source requires a call every day.", (passage.passage_id,))
    response = answer_question(
        "How often should calls occur?",
        [RetrievedPassage(passage, 0.8)],
        FakeGenerator(AnswerDraft((claim,))),
        FakeVerifier(supported=False),
        FakeScopePolicy(in_scope=True),
    )

    assert response.answer == ABSTENTION_TEXT
    assert response.abstained is True
    assert response.abstention_reason == "unsupported_claim"
    assert response.citations == ()


def test_answer_question_keeps_individually_verified_citation_after_combined_check_fails() -> None:
    related = _passage("The discharge plan is discussed with the patient.")
    direct = _passage(
        "Use the teach-back method to confirm the patient's understanding.",
        passage_id="red_tool_3_continued:0032",
    )
    claim = AnswerClaim(
        "Use teach-back to confirm patient understanding.",
        (related.passage_id, direct.passage_id),
    )
    verifier = SelectiveVerifier(direct_passage_id=direct.passage_id)

    response = answer_question(
        "How can understanding be checked?",
        [RetrievedPassage(related, 0.8), RetrievedPassage(direct, 0.7)],
        FakeGenerator(AnswerDraft((claim,))),
        verifier,
        FakeScopePolicy(in_scope=True),
    )

    assert response.abstained is False
    assert [citation.passage_id for citation in response.citations] == [direct.passage_id]


def test_answer_question_rejects_unsupported_numeric_detail() -> None:
    passage = _passage("The discharge summary should be sent to the next clinician.")
    claim = AnswerClaim(
        "The summary must be sent within 24 hours.",
        (passage.passage_id,),
    )
    verifier = FakeVerifier(supported=True)

    response = answer_question(
        "How soon must the summary be sent?",
        [RetrievedPassage(passage, 0.8)],
        FakeGenerator(AnswerDraft((claim,))),
        verifier,
        FakeScopePolicy(in_scope=True),
    )

    assert response.answer == ABSTENTION_TEXT
    assert response.abstained is True
    assert response.abstention_reason == "unsupported_claim"
    assert response.citations == ()
    assert verifier.checked_passages == []


def test_answer_question_abstains_when_generator_returns_no_claims() -> None:
    response = answer_question(
        "How should calls be documented?",
        [RetrievedPassage(_passage("Document the call."), 0.8)],
        FakeGenerator(AnswerDraft(())),
        FakeVerifier(supported=True),
        FakeScopePolicy(in_scope=True),
    )

    assert response.abstained is True
    assert response.abstention_reason == "empty_draft"


class FakeGenerator:
    def __init__(self, draft: AnswerDraft) -> None:
        self.draft = draft
        self.called = False

    def generate(self, question: str, passages: Sequence[EvidencePassage]) -> AnswerDraft:
        self.called = True
        return self.draft


class FakeVerifier:
    def __init__(self, supported: bool) -> None:
        self.supported = supported
        self.checked_passages: list[EvidencePassage] = []

    def supports(
        self,
        claim: AnswerClaim,
        cited_passages: Sequence[EvidencePassage],
    ) -> bool:
        self.checked_passages.extend(cited_passages)
        return self.supported


class FakeScopePolicy:
    def __init__(self, in_scope: bool) -> None:
        self.in_scope = in_scope

    def is_in_scope(self, question: str) -> bool:
        return self.in_scope


class SelectiveVerifier:
    def __init__(self, direct_passage_id: str) -> None:
        self.direct_passage_id = direct_passage_id

    def supports(
        self,
        claim: AnswerClaim,
        cited_passages: Sequence[EvidencePassage],
    ) -> bool:
        return (
            len(cited_passages) == 1
            and cited_passages[0].passage_id == self.direct_passage_id
        )


def _passage(
    text: str,
    passage_id: str = "red_tool_5:0001",
) -> EvidencePassage:
    return EvidencePassage(
        passage_id=passage_id,
        source_id="red_tool_5",
        source_title="Tool 5: Follow-up Phone Call",
        source_url="https://www.ahrq.gov/patient-safety/settings/hospital/red/toolkit/redtool5.html",
        source_publisher="Agency for Healthcare Research and Quality",
        page_reviewed="2025-03",
        section="Documenting Your Call",
        text=text,
    )
