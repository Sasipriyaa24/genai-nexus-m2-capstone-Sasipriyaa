"""Main application pipeline. All questions must pass through ask()."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from helpdesk.chunker import create_chunks
from helpdesk.config import DOCUMENTS_DIR, get_gemini_api_key
from helpdesk.document_loader import load_documents
from helpdesk.generator import generate_answer
from helpdesk.retriever import HybridRetriever
from helpdesk.validator import (
    EvidenceAssessment,
    assess_evidence_coverage,
    format_prediction_decline_fallback,
    is_mutation_request,
    validate_citation_sources,
)

logger = logging.getLogger(__name__)

_RETRIEVER_CACHE: HybridRetriever | None = None


def get_retriever(documents_dir: str | Path = DOCUMENTS_DIR) -> HybridRetriever:
    """Return a lazily built HybridRetriever cached across ask() calls."""
    global _RETRIEVER_CACHE
    if _RETRIEVER_CACHE is None or Path(documents_dir) != DOCUMENTS_DIR:
        pages = load_documents(documents_dir)
        chunks = create_chunks(pages)
        instance = HybridRetriever(chunks)
        if Path(documents_dir) == DOCUMENTS_DIR:
            _RETRIEVER_CACHE = instance
        return instance
    return _RETRIEVER_CACHE


def reset_pipeline_cache() -> None:
    """Clear cached retriever instance (useful for testing)."""
    global _RETRIEVER_CACHE
    _RETRIEVER_CACHE = None


def evaluate_evidence(
    question: str,
    *,
    retriever: HybridRetriever | None = None,
    top_k: int = 6,
) -> tuple[list[dict[str, Any]], EvidenceAssessment]:
    """Retrieve evidence and run deterministic coverage & precedence validation."""
    clean_q = (question or "").strip()
    if not clean_q:
        return [], EvidenceAssessment(status="unsupported", reason="empty_question")

    if is_mutation_request(clean_q):
        return [], EvidenceAssessment(
            status="mutation_refusal",
            reason="request_to_modify_records_or_policies",
        )

    active_retriever = retriever or get_retriever()
    evidence = active_retriever.retrieve(clean_q, top_k=top_k)
    assessment = assess_evidence_coverage(clean_q, evidence, retriever=active_retriever)
    return evidence, assessment


def ask(
    question: str,
    *,
    client: Any | None = None,
    retriever: HybridRetriever | None = None,
    top_k: int = 6,
) -> dict[str, Any]:
    """Answer a student question with validated evidence, citations, and abstention."""
    try:
        clean_q = (question or "").strip()
        if not clean_q:
            return {"answer": "I don't know.", "sources": [], "dont_know": True}

        evidence, assessment = evaluate_evidence(clean_q, retriever=retriever, top_k=top_k)

        if assessment.status == "mutation_refusal":
            return {
                "answer": (
                    "I cannot change, update, waive, or modify NFIT policies, fees, grades, "
                    "attendance, or student records. Please contact the relevant institute office."
                ),
                "sources": [],
                "dont_know": True,
            }

        if assessment.status == "unsupported":
            return {"answer": "I don't know.", "sources": [], "dont_know": True}

        if assessment.status == "prediction":
            if client is not None or get_gemini_api_key():
                generated = generate_answer(
                    clean_q,
                    assessment.validated_evidence,
                    assessment=assessment,
                    client=client,
                )
                answer_text = generated["answer"]
            else:
                answer_text = format_prediction_decline_fallback(assessment.validated_evidence)
            return {
                "answer": answer_text,
                "sources": [],
                "dont_know": True,
            }

        # Supported or partially supported question: generate and post-validate strictly.
        result = generate_answer(
            clean_q,
            assessment.validated_evidence,
            assessment=assessment,
            client=client,
        )
        verified_sources = validate_citation_sources(
            result.get("sources"), assessment.validated_evidence
        )

        if result.get("dont_know") or not verified_sources:
            return {
                "answer": result.get("answer") or "I don't know.",
                "sources": [],
                "dont_know": True,
            }

        return {
            "answer": result["answer"],
            "sources": verified_sources,
            "dont_know": False,
        }
    except Exception as exc:
        logger.exception("Unhandled error inside ask() pipeline: %s", exc)
        return {"answer": "I don't know.", "sources": [], "dont_know": True}
