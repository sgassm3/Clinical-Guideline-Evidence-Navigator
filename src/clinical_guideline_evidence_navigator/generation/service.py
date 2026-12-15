"""Coordinate evidence-grounded answers and fail closed when checks fail."""

from collections.abc import Sequence
import re
from typing import Protocol

from clinical_guideline_evidence_navigator.ingestion import EvidencePassage
from clinical_guideline_evidence_navigator.retrieval import RetrievedPassage

from .contracts import (
    AnswerDraft,
    ClaimSupportVerifier,
    Citation,
    ModelProviderError,
    NavigatorResponse,
    QuestionScopePolicy,
)

ABSTENTION_TEXT = "Insufficient evidence in the indexed sources"
DEFAULT_MIN_SCORE = 0.262
_NUMERIC_DETAIL = re.compile(r"(?<!\w)\d+(?:,\d{3})*(?:\.\d+)?%?")
_PASSAGE_ID_IN_TEXT = re.compile(r"\b[a-z][a-z0-9_-]*:\d{4,}\b", re.IGNORECASE)
_ABSENCE_ASSERTION = re.compile(
    r"\b(?:not\s+(?:specified|mentioned|stated|addressed|provided|identified|described)|"
    r"(?:does|do)\s+not\s+(?:specify|mention|state|address|provide|identify|describe))\b",
    re.IGNORECASE,
)


class AnswerGenerator(Protocol):
    """Create short claims using only the passages supplied to the generator."""

    def generate(
        self,
        question: str,
        passages: Sequence[EvidencePassage],
    ) -> AnswerDraft:
        """Return answer claims with the passage IDs that support each claim."""


def answer_question(
    question: str,
    retrieved: Sequence[RetrievedPassage],
    generator: AnswerGenerator,
    verifier: ClaimSupportVerifier,
    scope_policy: QuestionScopePolicy,
    min_score: float = DEFAULT_MIN_SCORE,
) -> NavigatorResponse:
    """Generate a response only when scope, retrieval, and support checks pass."""
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score must be between zero and one.")
    if not question.strip():
        return _abstain("empty_question")
    try:
        in_scope = scope_policy.is_in_scope(question)
    except ModelProviderError:
        return _abstain("scope_check_unavailable")
    if not in_scope:
        return _abstain("out_of_scope")

    evidence = [match for match in retrieved if match.score >= min_score]
    if not evidence:
        return _abstain("insufficient_retrieval")

    passages_by_id = {match.passage.passage_id: match.passage for match in evidence}
    try:
        draft = generator.generate(question, [match.passage for match in evidence])
    except ModelProviderError:
        return _abstain("generation_unavailable")
    if not draft.claims:
        return _abstain("empty_draft")

    citations_by_id: dict[str, Citation] = {}
    for claim in draft.claims:
        if not claim.text.strip() or not claim.passage_ids:
            return _abstain("missing_citation")

        cited_passages = []
        for passage_id in claim.passage_ids:
            passage = passages_by_id.get(passage_id)
            if passage is None:
                return _abstain("unknown_citation")
            cited_passages.append(passage)

        if not _numeric_details_are_supported(claim.text, cited_passages):
            return _abstain("unsupported_claim")
        if not _absence_assertions_are_supported(claim.text, cited_passages):
            return _abstain("unsupported_claim")

        try:
            is_supported = verifier.supports(claim, cited_passages)
            if not is_supported and len(cited_passages) > 1:
                cited_passages = [
                    passage
                    for passage in cited_passages
                    if verifier.supports(claim, [passage])
                ]
                is_supported = bool(cited_passages)
        except ModelProviderError:
            return _abstain("support_check_unavailable")
        if not is_supported:
            return _abstain("unsupported_claim")

        for passage in cited_passages:
            citations_by_id.setdefault(
                passage.passage_id,
                Citation(
                    passage_id=passage.passage_id,
                    source_id=passage.source_id,
                    source_title=passage.source_title,
                    source_url=passage.source_url,
                    page_reviewed=passage.page_reviewed,
                    section=passage.section,
                    excerpt=passage.text,
                ),
            )

    answer = " ".join(claim.text.strip() for claim in draft.claims)
    return NavigatorResponse(answer, tuple(citations_by_id.values()), abstained=False)


def _abstain(reason: str) -> NavigatorResponse:
    return NavigatorResponse(
        answer=ABSTENTION_TEXT,
        citations=(),
        abstained=True,
        abstention_reason=reason,
    )


def _numeric_details_are_supported(
    claim_text: str,
    cited_passages: Sequence[EvidencePassage],
) -> bool:
    """Reject numeric specifics that do not appear in the cited passage text."""
    text_without_passage_ids = _PASSAGE_ID_IN_TEXT.sub("", claim_text)
    claim_numbers = set(_NUMERIC_DETAIL.findall(text_without_passage_ids))
    if not claim_numbers:
        return True

    evidence_text = " ".join(passage.text for passage in cited_passages)
    evidence_numbers = set(_NUMERIC_DETAIL.findall(evidence_text))
    return claim_numbers.issubset(evidence_numbers)


def _absence_assertions_are_supported(
    claim_text: str,
    cited_passages: Sequence[EvidencePassage],
) -> bool:
    """Require cited text to explicitly support claims that information is absent."""
    absence_phrases = [
        match.group(0).casefold() for match in _ABSENCE_ASSERTION.finditer(claim_text)
    ]
    if not absence_phrases:
        return True

    evidence_text = " ".join(passage.text for passage in cited_passages).casefold()
    return all(phrase in evidence_text for phrase in absence_phrases)
