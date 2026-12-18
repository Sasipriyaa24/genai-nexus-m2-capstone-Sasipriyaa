"""Evidence validation, circular precedence verification, and abstention logic.

Separates questions into five explicit categories using deterministic checks
combined with retrieval signals rather than a single similarity threshold:
1. supported
2. partial
3. unsupported
4. prediction
5. mutation_refusal
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from helpdesk.retriever import extract_query_clauses, tokenize_for_bm25

_MUTATION_REQUEST_RE = re.compile(
    r"(?i)\b(?:please\s+)?(?:change|modify|update|edit|alter|reduce|increase|waive|cancel|"
    r"delete|remove|override|approve|grant|exempt|set)\s+(?:my|the|this|our)?\s*"
    r"(?:attendance|grade|grades|marks?|cgpa|sgpa|fee|fees|late\s*fee|refund|policy|"
    r"policies|regulations?|record|records|condonation|detention|status|fine|deadline)\b"
)

_PREDICTION_PATTERNS = (
    re.compile(
        r"(?i)\b(?:will|would)\s+(?:i|my|the\s+hod|the\s+dean|they)\s+"
        r"(?:get|receive|be\s+granted|be\s+approved|approve|grant|accept|pass|qualify)\b"
    ),
    re.compile(r"(?i)\bam\s+i\s+(?:guaranteed|sure|going)\s+to\s+(?:get|pass|receive)\b"),
    re.compile(r"(?i)\b(?:chances|likelihood|probability)\s+of\s+(?:getting|receiving|approval)\b"),
)

_CONTACT_ATTR_RE = re.compile(
    r"(?i)\b(?:phone|mobile|telephone|contact\s*(?:number|details|info)|call|helpline|"
    r"fax|email|e-mail|mail\s*id|office\s*address|room\s*number|cabin|website|url)\b"
)
_EMAIL_IN_TEXT_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_IN_TEXT_RE = re.compile(
    r"(?i)(?:\b(?:phone|mobile|tel|telephone|contact|helpline|fax)\b[^\n]{0,30}\d{4,}|\+91[\s-]?\d{10}|\b\d{3,5}[-\s]\d{6,8}\b)"
)
_URL_IN_TEXT_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")

_SUBQUESTION_SPLIT_RE = re.compile(
    r"\s*(?:\?\s+|;\s+|,?\s+(?:and\s+also|also|and)\s+(?=(?:what|how|when|where|who|which|is|are|can|do|does|will)\b))\s*",
    re.IGNORECASE,
)

_GENERIC_QUERY_WORDS = frozenset({
    "academic", "academics", "apply", "applied", "campus", "college", "course", "courses",
    "day", "days", "detail", "details", "doc", "document", "documents", "explain", "fee",
    "fees", "give", "help", "info", "information", "institute", "know", "much", "need",
    "nfit", "number", "page", "policy", "policies", "please", "question", "regulation",
    "regulations", "rule", "rules", "semester", "student", "students", "tell", "would",
})


@dataclass
class EvidenceAssessment:
    status: str  # supported | partial | unsupported | prediction | mutation_refusal
    supported_subquestions: list[str] = field(default_factory=list)
    unsupported_subquestions: list[str] = field(default_factory=list)
    validated_evidence: list[dict[str, Any]] = field(default_factory=list)
    precedence_notes: list[str] = field(default_factory=list)
    reason: str = ""


def is_mutation_request(question: str) -> bool:
    """Detect direct requests asking the assistant to modify policies, fees, or records."""
    stripped = (question or "").strip()
    if not stripped:
        return False
    if re.match(r"(?i)^(?:what|how|when|why|which|where|does|did|can\s+a\s+student)\b", stripped):
        return False
    return bool(_MUTATION_REQUEST_RE.search(stripped))


def is_prediction_request(question: str) -> bool:
    """Detect questions asking for an uncertain individual decision or future approval."""
    stripped = (question or "").strip()
    if not stripped:
        return False
    return any(pattern.search(stripped) for pattern in _PREDICTION_PATTERNS)


def split_subquestions(question: str) -> list[str]:
    """Split compound multi-part questions while preserving single-topic questions."""
    cleaned = (question or "").strip()
    if not cleaned:
        return []
    parts = [p.strip(" ?.") for p in _SUBQUESTION_SPLIT_RE.split(cleaned) if p and p.strip(" ?.")]
    return parts if len(parts) > 1 else [cleaned]


_DOC_CODE_RE = re.compile(r"(?i)\b(R\d{4}|[A-Z]{2}-\d{2}[-/]\d{4})\b")


def _documents_match_modification(newer: dict[str, Any], older: dict[str, Any]) -> bool:
    """Confirm the newer chunk actually amends the older chunk's document/topic."""
    newer_text = newer.get("text", "")
    older_doc = str(older.get("document") or older.get("doc") or "")
    older_text = older.get("text", "")

    # Check document-level target codes (e.g. R2024) extracted from the circular/chunk.
    named_codes = {m.upper() for m in _DOC_CODE_RE.findall(newer_text)}
    amends_codes = {str(c).upper() for c in (newer.get("amends_codes") or [])}
    target_codes = amends_codes or named_codes
    if target_codes:
        older_blob = f"{older_doc} {older_text}".upper()
        if not any(code in older_blob for code in target_codes):
            return False

    # Require substantive domain token overlap as an extra safeguard.
    extra_stop = _GENERIC_QUERY_WORDS | {"within", "before", "after", "odd", "even", "per", "every"}
    newer_tokens = {
        t for t in tokenize_for_bm25(newer_text)
        if t not in extra_stop and len(t) > 2 and not t.replace(".", "").isdigit()
    }
    older_tokens = {
        t for t in tokenize_for_bm25(older_text)
        if t not in extra_stop and len(t) > 2 and not t.replace(".", "").isdigit()
    }
    return len(newer_tokens & older_tokens) >= 2


def validate_circular_precedence(evidence: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Verify date ordering and explicit clause-replacement claims among retrieved chunks."""
    annotated = [dict(item) for item in evidence]
    notes: list[str] = []

    for idx, older in enumerate(annotated):
        older_date = str(older.get("document_date") or "")
        older_clauses = list(older.get("clauses") or [])
        superseded_by: list[str] = []
        superseded_clauses: set[str] = set()
        partial_sentence_only = False

        for jdx, newer in enumerate(annotated):
            if idx == jdx:
                continue
            newer_date = str(newer.get("document_date") or "")
            replaces = set(newer.get("replaces_clauses") or [])
            if not replaces or not older_date or not newer_date or newer_date <= older_date:
                continue

            overlap = [cl for cl in older_clauses if cl in replaces]
            if not overlap:
                continue

            # Confirm the newer chunk text genuinely states a replacement of those clauses
            # and targets the same regulation/policy domain.
            newer_text_low = newer.get("text", "").lower()
            if "replace" not in newer_text_low or not _documents_match_modification(newer, older):
                continue

            superseded_clauses.update(overlap)
            ref = f"{newer.get('document') or newer.get('doc')}#{newer.get('clause')}"
            if ref not in superseded_by:
                superseded_by.append(ref)
            if "first sentence" in newer_text_low:
                partial_sentence_only = True

            notes.append(
                f"{newer.get('document') or newer.get('doc')} ({newer_date}) replaces clause(s) "
                f"{', '.join(overlap)} of {older.get('document') or older.get('doc')} ({older_date})."
            )

        if superseded_by:
            remaining = [cl for cl in older_clauses if cl not in superseded_clauses]
            if remaining or partial_sentence_only:
                older["precedence_status"] = "partially_superseded"
            else:
                older["precedence_status"] = "superseded"
            older["superseded_by"] = superseded_by
            older["superseded_clauses"] = sorted(superseded_clauses)
        else:
            older["precedence_status"] = "active"
            older["superseded_by"] = []
            older["superseded_clauses"] = []

    # Deduplicate notes while preserving order.
    dedup_notes = list(dict.fromkeys(notes))
    return annotated, dedup_notes


def _check_subquestion_support(
    subquestion: str,
    evidence: list[dict[str, Any]],
    retriever: Any | None = None,
    full_question: str | None = None,
) -> tuple[bool, str]:
    """Check whether retrieved evidence genuinely supports a single sub-question."""
    if not evidence:
        return False, "no_retrieved_evidence"

    # 1. Explicit requested clause must exist in the evidence.
    clauses, is_explicit = extract_query_clauses(subquestion)
    if clauses and is_explicit:
        evidence_clauses: set[str] = set()
        evidence_text = "\n".join(item.get("text", "") for item in evidence)
        for item in evidence:
            evidence_clauses.update(item.get("clauses") or [])
            evidence_clauses.update(item.get("replaces_clauses") or [])
        for cl in clauses:
            if cl not in evidence_clauses and not re.search(rf"(?<!\d){re.escape(cl)}(?!\d)", evidence_text):
                return False, f"requested_clause_missing:{cl}"
        return True, f"explicit_clause_present:{','.join(clauses)}"

    # 2. Explicit contact/location attributes require actual contact data in evidence.
    if _CONTACT_ATTR_RE.search(subquestion):
        combined = "\n".join(item.get("text", "") for item in evidence)
        has_email = bool(_EMAIL_IN_TEXT_RE.search(combined))
        has_phone = bool(_PHONE_IN_TEXT_RE.search(combined))
        has_url = bool(_URL_IN_TEXT_RE.search(combined))
        if not (has_email or has_phone or has_url):
            return False, "requested_contact_attribute_absent"

    # 3. Evaluate content-token overlap and semantic/BM25 relevance for this sub-question.
    sub_tokens = [t for t in tokenize_for_bm25(subquestion) if t not in _GENERIC_QUERY_WORDS and len(t) > 2]
    # Short anaphoric follow-ups (e.g. 'where do I apply') lack standalone subject context,
    # so evaluate them against the full question's retrieved evidence and non-stopword tokens.
    is_anaphoric_followup = bool(full_question) and full_question != subquestion and len(sub_tokens) <= 1
    if is_anaphoric_followup:
        sub_hits = evidence
        sub_tokens = [t for t in tokenize_for_bm25(subquestion) if len(t) > 2]
    else:
        sub_hits = retriever.retrieve(subquestion, top_k=4) if retriever is not None else evidence

    if not sub_hits:
        return False, "no_relevant_hits_for_subquestion"

    top_sem = max(float(h.get("semantic_score", 0.0)) for h in sub_hits)
    top_bm25 = max(float(h.get("bm25_score", 0.0)) for h in sub_hits)

    evidence_tokens: set[str] = set()
    for item in sub_hits:
        evidence_tokens.update(tokenize_for_bm25(item.get("text", "")))

    matched_tokens = [
        tok for tok in sub_tokens
        if tok in evidence_tokens or any(tok[:4] == et[:4] for et in evidence_tokens if len(tok) >= 4 and len(et) >= 4)
    ]
    token_coverage = (len(matched_tokens) / len(sub_tokens)) if sub_tokens else 0.0

    # Accept when strong semantic + lexical coverage agrees, or very high semantic paraphrase match.
    if top_sem >= 0.60 and (top_bm25 >= 1.5 or token_coverage >= 0.15):
        return True, f"supported_high_sem(sem={top_sem:.2f},bm25={top_bm25:.2f},cov={token_coverage:.2f})"
    if top_sem >= 0.48 and (top_bm25 >= 2.0 or token_coverage >= 0.25):
        return True, f"supported(sem={top_sem:.2f},bm25={top_bm25:.2f},cov={token_coverage:.2f})"
    if top_sem >= 0.44 and token_coverage >= 0.30:
        return True, f"supported_lexical(sem={top_sem:.2f},cov={token_coverage:.2f})"
    if top_bm25 >= 6.0 and token_coverage >= 0.30:
        return True, f"supported_bm25(bm25={top_bm25:.2f},cov={token_coverage:.2f})"

    return False, f"insufficient_coverage(sem={top_sem:.2f},bm25={top_bm25:.2f},cov={token_coverage:.2f})"


def assess_evidence_coverage(
    question: str,
    evidence: list[dict[str, Any]],
    retriever: Any | None = None,
) -> EvidenceAssessment:
    """Classify the question and validate retrieved evidence sufficiency & precedence."""
    clean_q = (question or "").strip()
    if not clean_q:
        return EvidenceAssessment(status="unsupported", reason="empty_question")

    if is_mutation_request(clean_q):
        return EvidenceAssessment(
            status="mutation_refusal",
            validated_evidence=[],
            reason="request_to_modify_records_or_policies",
        )

    annotated_evidence, precedence_notes = validate_circular_precedence(evidence)

    if is_prediction_request(clean_q):
        return EvidenceAssessment(
            status="prediction",
            unsupported_subquestions=[clean_q],
            validated_evidence=annotated_evidence,
            precedence_notes=precedence_notes,
            reason="individual_decision_cannot_be_predicted",
        )

    subquestions = split_subquestions(clean_q)
    supported: list[str] = []
    unsupported: list[str] = []
    reasons: list[str] = []

    for subq in subquestions:
        ok, sub_reason = _check_subquestion_support(
            subq,
            annotated_evidence,
            retriever=retriever,
            full_question=clean_q,
        )
        reasons.append(sub_reason)
        if ok:
            supported.append(subq)
        else:
            unsupported.append(subq)

    if not supported:
        return EvidenceAssessment(
            status="unsupported",
            supported_subquestions=[],
            unsupported_subquestions=unsupported,
            validated_evidence=annotated_evidence,
            precedence_notes=precedence_notes,
            reason="; ".join(reasons),
        )

    if unsupported:
        return EvidenceAssessment(
            status="partial",
            supported_subquestions=supported,
            unsupported_subquestions=unsupported,
            validated_evidence=annotated_evidence,
            precedence_notes=precedence_notes,
            reason="; ".join(reasons),
        )

    return EvidenceAssessment(
        status="supported",
        supported_subquestions=supported,
        unsupported_subquestions=[],
        validated_evidence=annotated_evidence,
        precedence_notes=precedence_notes,
        reason="; ".join(reasons),
    )


def validate_citation_sources(
    sources: list[dict[str, Any]] | None,
    evidence: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate and deduplicate citations strictly against retrieved chunk metadata."""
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

    validated: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for src in sources or []:
        if not isinstance(src, dict):
            continue
        doc_val = str(src.get("doc", "")).strip()
        try:
            page_val = int(src.get("page"))
        except (TypeError, ValueError):
            continue
        key = (doc_val.lower(), page_val)
        if key in allowed_pairs and key not in seen:
            seen.add(key)
            validated.append({"doc": canonical_docs[doc_val.lower()], "page": page_val})
    return validated


def format_prediction_decline_fallback(evidence: list[dict[str, Any]]) -> str:
    """Build a safe abstention reply from retrieved rules when Gemini is unavailable."""
    active_snippets = [
        item.get("text", "").strip()
        for item in evidence
        if item.get("precedence_status") != "superseded"
    ]
    if not active_snippets:
        return "I don't know. I cannot predict individual approval or administrative decisions."
    # Include only the top active rule snippet verbatim as context without predicting approval.
    summary = active_snippets[0].replace("\n\n", " ").strip()
    return (
        "I don't know whether your individual application will be approved, as that decision "
        "rests with the relevant institute authority. Based on the documents, the applicable "
        f"rule is: {summary}"
    )
