"""Main application pipeline. All questions must pass through ask()."""

from __future__ import annotations

import logging
from pathlib import Path
import re
import threading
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

_INDEX_LOCK = threading.Lock()
_RETRIEVER_CACHE: dict[Path, HybridRetriever] = {}

_ABSTAIN_RESPONSE: dict[str, Any] = {
    "answer": "I don't know.",
    "sources": [],
    "dont_know": True,
}


def validate_question(question: Any) -> str | None:
    """Validate and normalize raw user input; return None for empty or invalid queries."""
    if not isinstance(question, str):
        return None
    cleaned = question.strip()
    if not cleaned or not re.search(r"[A-Za-z0-9]", cleaned):
        return None
    return cleaned


def build_index(documents_dir: str | Path = DOCUMENTS_DIR) -> HybridRetriever:
    """Load PDFs, build clause/table chunks, and initialize the hybrid retrieval index."""
    pages = load_documents(documents_dir)
    if not pages:
        raise RuntimeError(f"No readable PDF pages found in {documents_dir}.")
    chunks = create_chunks(pages)
    if not chunks:
        raise RuntimeError(f"No chunks produced from documents in {documents_dir}.")
    return HybridRetriever(chunks)


def get_retriever(documents_dir: str | Path = DOCUMENTS_DIR) -> HybridRetriever:
    """Return a cached HybridRetriever so embeddings are built only once per directory."""
    resolved = Path(documents_dir).resolve()
    with _INDEX_LOCK:
        cached = _RETRIEVER_CACHE.get(resolved)
        if cached is None:
            cached = build_index(resolved)
            _RETRIEVER_CACHE[resolved] = cached
        return cached


def reset_pipeline_cache() -> None:
    """Clear cached retriever instances (useful for testing)."""
    with _INDEX_LOCK:
        _RETRIEVER_CACHE.clear()


def _format_response(answer: str, sources: list[dict[str, Any]], dont_know: bool) -> dict[str, Any]:
    """Enforce the exact 3-key JSON response contract."""
    if dont_know:
        return {
            "answer": str(answer).strip() or "I don't know.",
            "sources": [],
            "dont_know": True,
        }
    return {
        "answer": str(answer).strip(),
        "sources": list(sources),
        "dont_know": False,
    }


def evaluate_evidence(
    question: str,
    *,
    retriever: HybridRetriever | None = None,
    top_k: int = 6,
) -> tuple[list[dict[str, Any]], EvidenceAssessment]:
    """Run question validation, hybrid retrieval, coverage checks, and precedence validation."""
    clean_q = validate_question(question)
    if clean_q is None:
        return [], EvidenceAssessment(status="unsupported", reason="empty_or_invalid_question")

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
    """End-to-end help desk entry point returning {answer, sources, dont_know}."""
    try:
        # 1. Question validation & mutation guardrail.
        clean_q = validate_question(question)
        if clean_q is None:
            return dict(_ABSTAIN_RESPONSE)

        if is_mutation_request(clean_q):
            return _format_response(
                "I cannot change, update, waive, or modify NFIT policies, fees, grades, "
                "attendance, or student records. Please contact the relevant institute office.",
                [],
                True,
            )

        # 2-6. Document loading, indexing (cached), and hybrid retrieval (FAISS + BM25 + clause).
        try:
            active_retriever = retriever or get_retriever()
            evidence = active_retriever.retrieve(clean_q, top_k=top_k)
        except Exception as exc:
            logger.error("Retrieval failed for question %r: %s", clean_q, exc)
            return dict(_ABSTAIN_RESPONSE)

        if not evidence:
            return dict(_ABSTAIN_RESPONSE)

        # 7-8. Evidence sufficiency validation and circular precedence resolution.
        assessment = assess_evidence_coverage(clean_q, evidence, retriever=active_retriever)

        if assessment.status == "unsupported":
            return dict(_ABSTAIN_RESPONSE)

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
            return _format_response(answer_text, [], True)

        # 9. Grounded Gemini answer generation.
        result = generate_answer(
            clean_q,
            assessment.validated_evidence,
            assessment=assessment,
            client=client,
        )

        # 10-11. Citation validation & abstention enforcement.
        verified_sources = validate_citation_sources(
            result.get("sources"), assessment.validated_evidence
        )
        if result.get("dont_know") or not verified_sources or not result.get("answer"):
            return _format_response(result.get("answer") or "I don't know.", [], True)

        return _format_response(result["answer"], verified_sources, False)

    except Exception as exc:
        logger.exception("Unhandled error inside ask() pipeline: %s", exc)
        return dict(_ABSTAIN_RESPONSE)
