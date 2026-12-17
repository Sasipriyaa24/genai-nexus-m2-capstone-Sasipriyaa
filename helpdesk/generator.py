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

from helpdesk.config import get_gemini_api_key, get_gemini_model

logger = logging.getLogger(__name__)

_MUTATION_REQUEST_RE = re.compile(
    r"(?i)\b(?:please\s+)?(?:change|modify|update|edit|alter|reduce|increase|waive|cancel|"
    r"delete|remove|override|approve|grant)\s+(?:my|the|this)?\s*"
    r"(?:attendance|grade|grades|marks?|cgpa|sgpa|fee|fees|late\s*fee|refund|policy|"
    r"policies|regulations?|record|records|condonation|detention|status|fine)\b"
)

_SYSTEM_INSTRUCTION = """You are the Northfield Institute of Technology (NFIT) Campus Student Help Desk assistant.
Answer student questions using ONLY the retrieved document evidence provided in the prompt.

Strict Rules:
1. Grounding: Use ONLY facts, numbers, dates, formulas, and rules explicitly present in the retrieved evidence. Never use external knowledge and never invent rules, amounts, percentages, dates, contact details, filenames, or page numbers.
2. Circular Precedence: Compare document_date across evidence items. When a newer circular explicitly modifies or replaces an older clause (see replaces_clauses or text like "replaces clause X"), apply the newer circular's rule and cite the newer document. Older rules that are NOT modified by a circular remain in force.
3. Calculations: When a question asks you to compute a fee, refund, late fee, or percentage using a table or formula in the evidence, perform the arithmetic accurately from the evidence and cite every supporting document/page.
4. Abstention: If the evidence does not contain enough information to answer, OR if the question asks for a personal prediction/outcome (e.g. whether an individual's condonation or application will be approved), set dont_know=true, sources=[], and answer clearly starting with "I don't know." (for predictions, you may briefly summarize the general eligibility rules from the evidence without predicting approval).
5. Partial Answers: If part of a question is supported by the evidence and another part is not, answer the supported part accurately with citations for only the supported part, and explicitly identify which part is not covered by the documents (dont_know=false).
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


def _is_mutation_request(question: str) -> bool:
    """Detect direct requests asking the help desk to modify records, fees, or policies."""
    stripped = question.strip()
    if not stripped:
        return False
    # Allow informational questions like 'How can regulations be changed?' or 'What did the circular change?'.
    if re.match(r"(?i)^(?:what|how|when|why|which|where|does|did|can\s+a\s+student)\b", stripped):
        return False
    return bool(_MUTATION_REQUEST_RE.search(stripped))


def format_evidence_context(evidence: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with full filename, page, date, and clause metadata."""
    blocks: list[str] = []
    for idx, item in enumerate(evidence, start=1):
        doc = item.get("document") or item.get("doc") or "unknown"
        page = int(item.get("page", 1))
        doc_date = item.get("document_date") or "unknown"
        clause = item.get("clause") or "unknown"
        section = item.get("section") or ""
        replaces = item.get("replaces_clauses") or []
        replaces_str = ", ".join(replaces) if replaces else "none"

        blocks.append(
            f"[Evidence {idx}]\n"
            f"source_doc: {doc}\n"
            f"page: {page}\n"
            f"document_date: {doc_date}\n"
            f"clause: {clause}\n"
            f"section: {section}\n"
            f"replaces_clauses: {replaces_str}\n"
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
    raw_sources = data.get("sources") or []

    # Build lookup of valid (doc, page) pairs and canonical filenames from retrieved evidence.
    canonical_docs: dict[str, str] = {}
    allowed_pairs: set[tuple[str, int]] = set()
    for item in evidence:
        doc_name = str(item.get("document") or item.get("doc") or "").strip()
        if not doc_name:
            continue
        canonical_docs[doc_name.lower()] = doc_name
        try:
            page_num = int(item.get("page"))
        except (TypeError, ValueError):
            continue
        allowed_pairs.add((doc_name.lower(), page_num))

    validated_sources: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, int]] = set()
    for src in raw_sources:
        if not isinstance(src, dict):
            continue
        doc_val = str(src.get("doc", "")).strip()
        try:
            page_val = int(src.get("page"))
        except (TypeError, ValueError):
            continue
        key = (doc_val.lower(), page_val)
        if key in allowed_pairs and key not in seen_pairs:
            seen_pairs.add(key)
            validated_sources.append({
                "doc": canonical_docs[doc_val.lower()],
                "page": page_val,
            })

    if dont_know:
        return {
            "answer": answer or "I don't know.",
            "sources": [],
            "dont_know": True,
        }

    # Prevent ungrounded positive answers when no valid retrieved source remains.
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


def generate_answer(
    question: str,
    evidence: list[dict[str, Any]],
    *,
    client: Any | None = None,
    model_name: str | None = None,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Generate a grounded answer, validated citations, and dont_know flag."""
    clean_question = (question or "").strip()
    if not clean_question:
        return {"answer": "I don't know.", "sources": [], "dont_know": True}

    if _is_mutation_request(clean_question):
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
    evidence_text = format_evidence_context(evidence)
    user_prompt = (
        f"Student Question:\n{clean_question}\n\n"
        f"Retrieved Document Evidence:\n{evidence_text}\n\n"
        "Respond with JSON matching the required schema."
    )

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
            # Retry transient rate-limit / quota / server errors with short backoff.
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
