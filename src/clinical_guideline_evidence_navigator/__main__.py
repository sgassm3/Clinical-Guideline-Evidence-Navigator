"""Ask one workflow question using the local source catalog and Ollama."""

import argparse
from pathlib import Path
import sys

from clinical_guideline_evidence_navigator.generation import (
    OllamaWorkflowProvider,
    answer_question,
)
from clinical_guideline_evidence_navigator.generation.service import DEFAULT_MIN_SCORE
from clinical_guideline_evidence_navigator.ingestion import ingest_catalog
from clinical_guideline_evidence_navigator.ingestion.sources import SourceAccessError
from clinical_guideline_evidence_navigator.retrieval import TfidfRetriever


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask an informational question about hospital discharge workflows."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="A general workflow question. Do not include patient-identifying information.",
    )
    parser.add_argument(
        "--model",
        help="An installed Ollama model (defaults to OLLAMA_MODEL or qwen3:8b).",
    )
    args = parser.parse_args()

    question = args.question or input("Workflow question: ").strip()
    if not question:
        parser.error("Please enter a question.")

    project_root = Path(__file__).resolve().parents[2]
    catalog_path = project_root / "data" / "sources.yaml"
    try:
        passages = ingest_catalog(catalog_path)
    except (OSError, ValueError, SourceAccessError) as error:
        print(f"Could not load the source collection: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    retriever = TfidfRetriever(passages)
    retrieved = retriever.search(question, top_k=5, min_score=DEFAULT_MIN_SCORE)
    provider = OllamaWorkflowProvider(model=args.model)
    response = answer_question(
        question,
        retrieved,
        generator=provider,
        verifier=provider,
        scope_policy=provider,
        min_score=DEFAULT_MIN_SCORE,
    )

    print(f"\n{response.answer}")
    for number, citation in enumerate(response.citations, start=1):
        print(f"\n[{number}] {citation.source_title} — {citation.section}")
        print(f"    {citation.source_url}")
        if citation.page_reviewed:
            print(f"    Page reviewed: {citation.page_reviewed}")
        print(f"    Passage {citation.passage_id}: {citation.excerpt}")

    if response.abstained and response.abstention_reason:
        print(f"\nReason: {response.abstention_reason}")


if __name__ == "__main__":
    main()

