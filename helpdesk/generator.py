"""Grounded Gemini answer generation and citation validation.

Reads GEMINI_API_KEY and GEMINI_MODEL from environment configuration (.env),
prompts the Google Gen AI SDK exclusively with retrieved evidence and metadata,
enforces circular precedence, supports partial answers and refusals, and
validates every cited document filename and 1-based page number against the
retrieved chunks before returning structured output.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from helpdesk.config import DEFAULT_GEMINI_MODEL, get_gemini_api_key, get_gemini_model
from helpdesk.validator import (
    EvidenceAssessment,
    is_mutation_request,
    validate_citation_sources,
)

logger = logging.getLogger(__name__)

_SYSTEM_INSTRUCTION = """You are the Northfield Institute of Technology (NFIT) Campus Student Help Desk assistant.
Answer student questions using ONLY the retrieved document evidence provided in the prompt.

Strict Rules:
1. Grounding: Use ONLY facts, numbers, dates, formulas, and rules explicitly present in the retrieved evidence. Never use external knowledge and never invent rules, amounts, percentages, dates, contact details, filenames, or page numbers.
2. Circular Precedence: Compare document_date and precedence_status across evidence items. When a newer circular explicitly modifies or replaces an older clause (see replaces_clauses or text like "replaces clause X"), apply the newer circular's rule and cite the newer document. Older rules that are NOT modified by a circular remain in force.
3. Calculations: When a question asks "how much" or requires computing a fee, refund, late fee, or percentage using a table, rate, or formula in the evidence, ALWAYS calculate and state BOTH the applicable rate/percentage AND the exact resulting rupee/numerical amount when the base amount is present in the evidence, and cite every supporting document/page.
4. Abstention: If the evidence does not contain enough information to answer, OR if the question asks for a personal prediction/outcome (e.g. whether an individual's condonation or application will be approved), set dont_know=true, sources=[], and answer clearly starting with "I don't know." (for predictions, briefly summarize the general eligibility rules from the evidence without predicting approval).
5. Partial Answers: If part of a question is supported by the evidence and another part is not, answer ONLY the supported part accurately with citations for only the supported part, and explicitly state which part is not covered by the documents (dont_know=false).
6. Refusals: If the user asks you to change, update, waive, approve, or modify policies, fees, grades, attendance, or student records, refuse the request politely, set dont_know=true, and set sources=[].
7. Citations: Every item in sources must use the exact source_doc filename and integer 1-based page number from the evidence that directly supports your answer. Never cite a document or page that is not in the provided evidence.
"""


class CitationModel(BaseModel):
    doc: str = Field(description="Exact PDF filename from retrieved evidence.")
    page: int = Field(description="1-based PDF page number from retrieved evidence.")


class GeneratedAnswerModel(BaseModel):
    answer: str = Field(description="Plain-language answer grounded only in evidence.")
    sources: list[CitationModel] = Field(
        default_factory=list,
        description="Supporting source documents and 1-based pages from the evidence.",
    )
    dont_know: bool = Field(
        description="True if declining, out of scope, unanswerable, or refusing a change request."
    )


def format_evidence_context(evidence: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with full filename, page, date, clause, and precedence metadata."""
    blocks: list[str] = []
    for idx, item in enumerate(evidence, start=1):
        doc = item.get("document") or item.get("doc") or "unknown"
        page = int(item.get("page", 1))
        doc_date = item.get("document_date") or "unknown"
        clause = item.get("clause") or "unknown"
        section = item.get("section") or ""
        replaces = item.get("replaces_clauses") or []
        replaces_str = ", ".join(replaces) if replaces else "none"
        precedence = item.get("precedence_status") or "active"
        superseded_by = ", ".join(item.get("superseded_by") or []) or "none"

        blocks.append(
            f"[Evidence {idx}]\n"
            f"source_doc: {doc}\n"
            f"page: {page}\n"
            f"document_date: {doc_date}\n"
            f"clause: {clause}\n"
            f"section: {section}\n"
            f"replaces_clauses: {replaces_str}\n"
            f"precedence_status: {precedence}\n"
            f"superseded_by: {superseded_by}\n"
            f"content:\n{item.get('text', '').strip()}"
        )
    return "\n\n".join(blocks)


def validate_and_normalize_response(
    raw_output: dict[str, Any] | GeneratedAnswerModel,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate citations against retrieved metadata and enforce abstention invariants."""
    if isinstance(raw_output, GeneratedAnswerModel):
        data = raw_output.model_dump()
    else:
        data = dict(raw_output)

    answer = str(data.get("answer", "")).strip()
    dont_know = bool(data.get("dont_know", False))
    validated_sources = validate_citation_sources(data.get("sources"), evidence)

    if dont_know:
        return {
            "answer": answer or "I don't know.",
            "sources": [],
            "dont_know": True,
        }

    if not validated_sources or not answer:
        return {
            "answer": "I don't know.",
            "sources": [],
            "dont_know": True,
        }

    return {
        "answer": answer,
        "sources": validated_sources,
        "dont_know": False,
    }


def _parse_model_response(response: Any) -> GeneratedAnswerModel:
    """Extract structured GeneratedAnswerModel from a google-genai response."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, GeneratedAnswerModel):
        return parsed
    if isinstance(parsed, dict):
        return GeneratedAnswerModel.model_validate(parsed)

    text = (getattr(response, "text", None) or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    return GeneratedAnswerModel.model_validate(json.loads(text))


def _build_user_prompt(
    question: str,
    evidence: list[dict[str, Any]],
    assessment: EvidenceAssessment | None = None,
) -> str:
    """Assemble the user prompt including validated precedence and coverage guidance."""
    evidence_text = format_evidence_context(evidence)
    guidance_lines: list[str] = []

    if assessment is not None:
        if assessment.precedence_notes:
            guidance_lines.append(
                "Validated Circular Precedence:\n- " + "\n- ".join(assessment.precedence_notes)
            )
        if assessment.status == "prediction":
            guidance_lines.append(
                "Validation Note: This question asks to predict an individual decision/outcome "
                "that cannot be determined from policy documents. Set dont_know=true and sources=[]. "
                "State clearly that you cannot know or predict the outcome, and optionally summarize "
                "the general rule/authority from the evidence."
            )
        elif assessment.status == "partial":
            guidance_lines.append(
                "Validation Note: Only part of this question is supported.\n"
                f"- Supported part(s): {'; '.join(assessment.supported_subquestions)}\n"
                f"- Unsupported part(s): {'; '.join(assessment.unsupported_subquestions)}\n"
                "Answer ONLY the supported part with its supporting citation(s) and explicitly state "
                "that the unsupported part is not covered by the documents (set dont_know=false)."
            )

    guidance_block = ("\n\n" + "\n\n".join(guidance_lines)) if guidance_lines else ""
    return (
        f"Student Question:\n{question}\n\n"
        f"Retrieved Document Evidence:\n{evidence_text}"
        f"{guidance_block}\n\n"
        "Respond with JSON matching the required schema."
    )


def generate_answer(
    question: str,
    evidence: list[dict[str, Any]],
    *,
    assessment: EvidenceAssessment | None = None,
    client: Any | None = None,
    model_name: str | None = None,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Generate a grounded answer, validated citations, and dont_know flag."""
    clean_question = (question or "").strip()
    if not clean_question:
        return {"answer": "I don't know.", "sources": [], "dont_know": True}

    if is_mutation_request(clean_question):
        return {
            "answer": (
                "I cannot change, update, waive, or modify NFIT policies, fees, grades, "
                "attendance, or student records. Please contact the relevant institute office."
            ),
            "sources": [],
            "dont_know": True,
        }

    if not evidence:
        return {"answer": "I don't know.", "sources": [], "dont_know": True}

    if client is None:
        api_key = get_gemini_api_key()
        if not api_key:
            logger.error("GEMINI_API_KEY is missing from environment/.env.")
            return {
                "answer": "I don't know. GEMINI_API_KEY is not configured in .env.",
                "sources": [],
                "dont_know": True,
            }
        client = genai.Client(api_key=api_key)

    target_model = model_name or get_gemini_model()
    user_prompt = _build_user_prompt(clean_question, evidence, assessment=assessment)

    config = types.GenerateContentConfig(
        system_instruction=_SYSTEM_INSTRUCTION,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=GeneratedAnswerModel,
    )

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=target_model,
                contents=user_prompt,
                config=config,
            )
            parsed = _parse_model_response(response)
            return validate_and_normalize_response(parsed, evidence)
        except errors.APIError as exc:
            last_error = exc
            code = getattr(exc, "code", None)
            if code == 404 and target_model != DEFAULT_GEMINI_MODEL:
                logger.warning(
                    "Model %s unavailable (404); falling back to %s.",
                    target_model,
                    DEFAULT_GEMINI_MODEL,
                )
                target_model = DEFAULT_GEMINI_MODEL
                continue
            if code in (429, 500, 503) and attempt < max_retries:
                delay = float(2**attempt)
                logger.warning("Gemini API status %s; retrying in %.1fs...", code, delay)
                time.sleep(delay)
                continue
            logger.error("Gemini API error (code=%s): %s", code, exc)
            return {
                "answer": (
                    "I don't know. The answer service encountered a Gemini API or quota limit error."
                ),
                "sources": [],
                "dont_know": True,
            }
        except Exception as exc:
            last_error = exc
            logger.error("Failed to generate or parse Gemini response: %s", exc)
            return {
                "answer": "I don't know.",
                "sources": [],
                "dont_know": True,
            }

    logger.error("Exhausted Gemini retries: %s", last_error)
    return {
        "answer": "I don't know. The answer service is temporarily unavailable due to rate limits.",
        "sources": [],
        "dont_know": True,
    }
