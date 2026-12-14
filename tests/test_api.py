from fastapi.testclient import TestClient

from clinical_guideline_evidence_navigator.api.main import create_app
from clinical_guideline_evidence_navigator.generation import Citation, NavigatorResponse


class FakePipeline:
    def __init__(self, response: NavigatorResponse) -> None:
        self.response = response
        self.questions: list[str] = []

    def answer(self, question: str) -> NavigatorResponse:
        self.questions.append(question)
        return self.response


def test_query_route_returns_answer_and_citation_fields() -> None:
    citation = Citation(
        passage_id="red_tool_3:0001",
        source_id="red_tool_3",
        source_title="Tool 3",
        source_url="https://example.org/tool-3",
        page_reviewed="2025-03",
        section="Discharge teaching",
        excerpt="Teach the discharge plan in a way the patient can understand.",
    )
    pipeline = FakePipeline(
        NavigatorResponse("Use teach-back.", (citation,), abstained=False)
    )

    with TestClient(create_app(pipeline)) as client:
        response = client.post("/query", json={"question": "How can understanding be checked?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Use teach-back.",
        "citations": [
            {
                "passage_id": "red_tool_3:0001",
                "source_id": "red_tool_3",
                "source_title": "Tool 3",
                "source_url": "https://example.org/tool-3",
                "page_reviewed": "2025-03",
                "section": "Discharge teaching",
                "excerpt": "Teach the discharge plan in a way the patient can understand.",
            }
        ],
        "abstained": False,
        "abstention_reason": None,
    }
    assert pipeline.questions == ["How can understanding be checked?"]


def test_query_route_preserves_abstention() -> None:
    pipeline = FakePipeline(
        NavigatorResponse(
            "Insufficient evidence in the indexed sources",
            (),
            abstained=True,
            abstention_reason="insufficient_retrieval",
        )
    )

    with TestClient(create_app(pipeline)) as client:
        response = client.post("/query", json={"question": "Which billing code applies?"})

    assert response.status_code == 200
    assert response.json()["abstained"] is True
    assert response.json()["citations"] == []
    assert response.json()["abstention_reason"] == "insufficient_retrieval"


def test_query_route_rejects_blank_questions() -> None:
    pipeline = FakePipeline(NavigatorResponse("", (), abstained=True))

    with TestClient(create_app(pipeline)) as client:
        response = client.post("/query", json={"question": "   "})

    assert response.status_code == 422
    assert pipeline.questions == []
