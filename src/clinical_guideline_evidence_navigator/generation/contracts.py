"""Simple typed contracts between retrieval, generation, and support checking."""

from dataclasses import dataclass
from typing import Protocol, Sequence

from clinical_guideline_evidence_navigator.ingestion import EvidencePassage


@dataclass(frozen=True)
class AnswerClaim:
    """One answer statement and the passage IDs offered as its evidence."""

    text: str
    passage_ids: tuple[str, ...]


@dataclass(frozen=True)
class AnswerDraft:
    """A generated answer before citation and support checks."""

    claims: tuple[AnswerClaim, ...]


@dataclass(frozen=True)
class Citation:
    """A traceable citation that includes the exact retrieved passage text."""

    passage_id: str
    source_id: str
    source_title: str
    source_url: str
    page_reviewed: str
    section: str
    excerpt: str


@dataclass(frozen=True)
class NavigatorResponse:
    answer: str
    citations: tuple[Citation, ...]
    abstained: bool
    abstention_reason: str | None = None


class ClaimSupportVerifier(Protocol):
    """Check whether the supplied passages entail or support a claim."""

    def supports(
        self,
        claim: AnswerClaim,
        cited_passages: Sequence[EvidencePassage],
    ) -> bool:
        """Return True only when the passages support the whole claim."""


class QuestionScopePolicy(Protocol):
    """Decide whether a question fits the workflow-only intended use."""

    def is_in_scope(self, question: str) -> bool:
        """Return False for patient-specific clinical or out-of-domain requests."""


class ModelProviderError(RuntimeError):
    """A model call failed, so the answer workflow should fail closed."""
