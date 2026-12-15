import json

import httpx
import pytest

from clinical_guideline_evidence_navigator.generation import (
    AnswerClaim,
    ModelProviderError,
    OllamaWorkflowProvider,
)
from clinical_guideline_evidence_navigator.ingestion import EvidencePassage


def test_ollama_provider_uses_local_structured_chat_for_all_roles() -> None:
    outputs = [
        {
            "claims": [
                {
                    "text": "Document the call in the medical record "
                    "(passage_id: red_tool_5:0001).",
                    "passage_ids": ["red_tool_5:0001"],
                }
            ]
        },
        {"supported": True},
        {"in_scope": True},
    ]
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url == "http://localhost:11434/api/chat"
        assert request.headers.get("Authorization") is None
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps(outputs.pop(0))}},
        )

    passage = _passage()
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        provider = OllamaWorkflowProvider(model="test-model", client=client)
        draft = provider.generate("How do we document the call?", [passage])
        supported = provider.supports(draft.claims[0], [passage])
        in_scope = provider.is_in_scope("How should discharge calls be documented?")

    assert draft.claims == (
        AnswerClaim("Document the call in the medical record.", ("red_tool_5:0001",)),
    )
    assert supported is True
    assert in_scope is True
    assert len(requests) == 3
    body = json.loads(requests[0].content)
    assert body["model"] == "test-model"
    assert body["stream"] is False
    assert body["format"]["type"] == "object"
    assert body["options"]["temperature"] == 0
    assert "red_tool_5:0001" in body["messages"][1]["content"]
    assert "Preserve conditions and qualifiers" in body["messages"][0]["content"]
    assert "Prefer one concise claim" in body["messages"][0]["content"]
    assert "Do not add related metrics" in body["messages"][0]["content"]
    assert "never in claim text" in body["messages"][0]["content"]


def test_ollama_provider_fails_closed_on_unstructured_output() -> None:
    def invalid_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "not JSON"}})

    with httpx.Client(transport=httpx.MockTransport(invalid_json)) as client:
        provider = OllamaWorkflowProvider(client=client)
        draft = provider.generate("Question", [_passage()])
        supported = provider.supports(AnswerClaim("Claim", ("red_tool_5:0001",)), [_passage()])
        in_scope = provider.is_in_scope("Question")

    assert draft.claims == ()
    assert supported is False
    assert in_scope is False


def test_ollama_provider_wraps_local_server_errors() -> None:
    def connection_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("server unavailable", request=request)

    with httpx.Client(transport=httpx.MockTransport(connection_error)) as client:
        provider = OllamaWorkflowProvider(client=client)

        with pytest.raises(ModelProviderError, match="local Ollama"):
            provider.is_in_scope("General workflow question")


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
