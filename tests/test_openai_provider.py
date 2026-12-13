import json
from types import SimpleNamespace

import pytest

pytest.importorskip("openai")
pytest.importorskip("pydantic")

from openai import OpenAIError

from clinical_guideline_evidence_navigator.generation import (
    AnswerClaim,
    ModelProviderError,
)
from clinical_guideline_evidence_navigator.generation.openai_provider import (
    OpenAIWorkflowProvider,
)
from clinical_guideline_evidence_navigator.ingestion import EvidencePassage


def test_openai_provider_uses_structured_responses_for_each_role() -> None:
    client = FakeClient(
        [
            SimpleNamespace(
                claims=[
                    SimpleNamespace(
                        text="Document the call in the medical record.",
                        passage_ids=["red_tool_5:0001"],
                    )
                ]
            ),
            SimpleNamespace(supported=True),
            SimpleNamespace(in_scope=True),
        ]
    )
    provider = OpenAIWorkflowProvider(model="test-model", client=client)
    passage = _passage()

    draft = provider.generate("How do we document the call?", [passage])
    supported = provider.supports(draft.claims[0], [passage])
    in_scope = provider.is_in_scope("How should discharge calls be documented?")

    assert draft.claims == (
        AnswerClaim("Document the call in the medical record.", ("red_tool_5:0001",)),
    )
    assert supported is True
    assert in_scope is True
    assert len(client.responses.calls) == 3
    assert all(call["model"] == "test-model" for call in client.responses.calls)
    assert all(call["store"] is False for call in client.responses.calls)

    answer_request = json.loads(client.responses.calls[0]["input"][1]["content"])
    assert answer_request["passages"][0]["passage_id"] == passage.passage_id
    assert "Do not offer patient-specific" in client.responses.calls[0]["input"][0]["content"]


def test_openai_provider_returns_empty_answer_when_response_is_refused() -> None:
    provider = OpenAIWorkflowProvider(client=FakeClient([None]))

    assert provider.generate("Question", [_passage()]).claims == ()


def test_openai_provider_fails_closed_when_request_fails() -> None:
    provider = OpenAIWorkflowProvider(client=FakeClient([OpenAIError("offline")]))

    with pytest.raises(ModelProviderError, match="model request failed"):
        provider.is_in_scope("General workflow question")


class FakeClient:
    def __init__(self, outputs: list[object]) -> None:
        self.responses = FakeResponses(outputs)


class FakeResponses:
    def __init__(self, outputs: list[object]) -> None:
        self.outputs = outputs
        self.calls: list[dict[str, object]] = []

    def parse(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return SimpleNamespace(output_parsed=output)


def _passage() -> EvidencePassage:
    return EvidencePassage(
        passage_id="red_tool_5:0001",
        source_id="red_tool_5",
        source_title="Tool 5: Follow-up Phone Call",
        source_url="https://www.ahrq.gov/patient-safety/settings/hospital/red/toolkit/redtool5.html",
        source_publisher="Agency for Healthcare Research and Quality",
        page_reviewed="2025-03",
        section="Documenting Your Call",
        text="Document calls in the patient's medical record.",
    )
