"""FastAPI application for the local evidence navigator."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol

from fastapi import FastAPI, HTTPException, Request

from clinical_guideline_evidence_navigator.generation import (
    OllamaWorkflowProvider,
    answer_question,
)
from clinical_guideline_evidence_navigator.generation.contracts import NavigatorResponse
from clinical_guideline_evidence_navigator.generation.service import DEFAULT_MIN_SCORE
from clinical_guideline_evidence_navigator.ingestion import ingest_catalog
from clinical_guideline_evidence_navigator.ingestion.sources import SourceAccessError
from clinical_guideline_evidence_navigator.retrieval import TfidfRetriever

from .schemas import CitationResponse, QueryRequest, QueryResponse


class QueryPipeline(Protocol):
    """The answer interface injected into the HTTP route."""

    def answer(self, question: str) -> NavigatorResponse:
        """Return a grounded answer or an abstention."""


class LocalQueryPipeline:
    """Connect the local catalog, TF-IDF retrieval, and Ollama provider."""

    def __init__(self, retriever: TfidfRetriever, provider: OllamaWorkflowProvider) -> None:
        self._retriever = retriever
        self._provider = provider

    def answer(self, question: str) -> NavigatorResponse:
        retrieved = self._retriever.search(
            question,
            top_k=5,
            min_score=DEFAULT_MIN_SCORE,
        )
        return answer_question(
            question,
            retrieved,
            generator=self._provider,
            verifier=self._provider,
            scope_policy=self._provider,
            min_score=DEFAULT_MIN_SCORE,
        )


def _build_pipeline() -> LocalQueryPipeline:
    """Load the cached source catalog and create local query dependencies."""
    project_root = Path(__file__).resolve().parents[3]
    catalog_path = project_root / "data" / "sources.yaml"
    try:
        passages = ingest_catalog(catalog_path)
    except (OSError, ValueError, SourceAccessError) as error:
        raise RuntimeError(f"Could not load the source collection: {error}") from error

    return LocalQueryPipeline(
        retriever=TfidfRetriever(passages),
        provider=OllamaWorkflowProvider(),
    )


def create_app(pipeline: QueryPipeline | None = None) -> FastAPI:
    """Create the API, with an optional pipeline for isolated tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline or _build_pipeline()
        yield

    app = FastAPI(
        title="Clinical Guideline Evidence Navigator",
        description=(
            "Informational support for hospital discharge workflows. "
            "Not for patient-specific diagnosis or treatment decisions."
        ),
        lifespan=lifespan,
    )

    @app.post("/query", response_model=QueryResponse)
    def query(payload: QueryRequest, request: Request) -> QueryResponse:
        try:
            response = request.app.state.pipeline.answer(payload.question)
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

        return QueryResponse(
            answer=response.answer,
            citations=[
                CitationResponse(
                    passage_id=citation.passage_id,
                    source_id=citation.source_id,
                    source_title=citation.source_title,
                    source_url=citation.source_url,
                    page_reviewed=citation.page_reviewed,
                    section=citation.section,
                    excerpt=citation.excerpt,
                )
                for citation in response.citations
            ],
            abstained=response.abstained,
            abstention_reason=response.abstention_reason,
        )

    return app


app = create_app()
