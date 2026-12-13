"""Construct answers only from retrieved evidence that passes support checks."""

from .contracts import (
    AnswerClaim,
    AnswerDraft,
    ClaimSupportVerifier,
    Citation,
    ModelProviderError,
    NavigatorResponse,
    QuestionScopePolicy,
)
from .service import ABSTENTION_TEXT, AnswerGenerator, answer_question
from .ollama_provider import OllamaWorkflowProvider

__all__ = [
    "ABSTENTION_TEXT",
    "AnswerGenerator",
    "AnswerClaim",
    "AnswerDraft",
    "ClaimSupportVerifier",
    "Citation",
    "ModelProviderError",
    "NavigatorResponse",
    "OllamaWorkflowProvider",
    "QuestionScopePolicy",
    "answer_question",
]
