"""Inspect the local model's claim and support checks for an evaluation question."""

import argparse
from pathlib import Path

from clinical_guideline_evidence_navigator.generation import (
    ModelProviderError,
    OllamaWorkflowProvider,
)
from clinical_guideline_evidence_navigator.generation.service import (
    DEFAULT_MIN_SCORE,
    _absence_assertions_are_supported,
    _numeric_details_are_supported,
)
from clinical_guideline_evidence_navigator.ingestion import ingest_catalog
from clinical_guideline_evidence_navigator.ingestion.sources import SourceAccessError
from clinical_guideline_evidence_navigator.retrieval import TfidfRetriever

from .retrieval_eval import load_questions


DEFAULT_QUESTION_ID = "discharge_summary_timeframe"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repeat and inspect generation checks for one evaluation question."
    )
    parser.add_argument(
        "--question-id",
        default=DEFAULT_QUESTION_ID,
        help=f"evaluation question to inspect (default: {DEFAULT_QUESTION_ID})",
    )
    parser.add_argument(
        "--runs",
        type=_positive_integer,
        default=3,
        help="number of local generation and support-check runs (default: 3)",
    )
    arguments = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    try:
        passages = ingest_catalog(project_root / "data" / "sources.yaml")
    except (OSError, ValueError, SourceAccessError) as error:
        raise SystemExit(f"Could not load evaluation sources: {error}") from error

    questions = load_questions(project_root / "eval" / "questions.yaml")
    question = next(
        (item for item in questions if item.id == arguments.question_id), None
    )
    if question is None:
        raise SystemExit(
            f"Could not find '{arguments.question_id}' in eval/questions.yaml."
        )

    retriever = TfidfRetriever(passages)
    ranked = retriever.search(question.question, top_k=5, min_score=0.0)
    evidence = [match.passage for match in ranked if match.score >= DEFAULT_MIN_SCORE]
    provider = OllamaWorkflowProvider()

    print(f"Question: {question.question}")
    print(f"Retrieval cutoff: {DEFAULT_MIN_SCORE:.3f}")
    print("Retrieved passages:")
    for match in ranked:
        print(
            f"  {match.passage.passage_id} score={match.score:.4f} "
            f"section={match.passage.section}"
        )
    print(f"\nRunning {arguments.runs} generation checks\n")

    for run_number in range(1, arguments.runs + 1):
        print(f"Run {run_number}")
        try:
            in_scope = provider.is_in_scope(question.question)
            print(f"  Scope check: {in_scope}")
            if not in_scope:
                print("  Final result: would abstain (out_of_scope)\n")
                continue
            if not evidence:
                print("  Final result: would abstain (insufficient_retrieval)\n")
                continue

            draft = provider.generate(question.question, evidence)
            if not draft.claims:
                print("  Generator returned no claims.")
                print("  Final result: would abstain (empty_draft)\n")
                continue

            all_claims_supported = True
            passages_by_id = {passage.passage_id: passage for passage in evidence}
            for claim_number, claim in enumerate(draft.claims, start=1):
                print(f"  Claim {claim_number}: {claim.text}")
                print(f"    Cited IDs: {', '.join(claim.passage_ids) or 'none'}")

                cited_passages = [
                    passages_by_id[passage_id]
                    for passage_id in claim.passage_ids
                    if passage_id in passages_by_id
                ]
                missing_ids = [
                    passage_id
                    for passage_id in claim.passage_ids
                    if passage_id not in passages_by_id
                ]
                if missing_ids or not cited_passages:
                    print(f"    Citation IDs valid: {not missing_ids and bool(cited_passages)}")
                    all_claims_supported = False
                    continue

                numeric_supported = _numeric_details_are_supported(
                    claim.text, cited_passages
                )
                print(f"    Numeric details supported: {numeric_supported}")
                if not numeric_supported:
                    all_claims_supported = False
                    continue

                absence_supported = _absence_assertions_are_supported(
                    claim.text, cited_passages
                )
                print(f"    Source-absence claim supported: {absence_supported}")
                if not absence_supported:
                    all_claims_supported = False
                    continue

                combined_support = provider.supports(claim, cited_passages)
                print(f"    Combined support check: {combined_support}")
                individually_supported = []
                if not combined_support and len(cited_passages) > 1:
                    individually_supported = [
                        provider.supports(claim, [passage])
                        for passage in cited_passages
                    ]
                    print(
                        "    Individual support checks: "
                        + ", ".join(
                            f"{passage.passage_id}={supported}"
                            for passage, supported in zip(
                                cited_passages, individually_supported
                            )
                        )
                    )

                if not combined_support and not any(individually_supported):
                    all_claims_supported = False

            decision = "answer could pass checks" if all_claims_supported else "would abstain (unsupported_claim)"
            print(f"  Final result: {decision}\n")
        except ModelProviderError as error:
            print(f"  Diagnostic failed: {error}\n")


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


if __name__ == "__main__":
    main()
