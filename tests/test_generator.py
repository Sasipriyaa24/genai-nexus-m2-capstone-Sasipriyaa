from types import SimpleNamespace

from google.genai import errors

from helpdesk.chunker import create_chunks
from helpdesk.document_loader import load_documents
from helpdesk.generator import (
    GeneratedAnswerModel,
    format_evidence_context,
    generate_answer,
    validate_and_normalize_response,
)
from helpdesk.retriever import HybridRetriever


class _StubModels:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class _StubClient:
    def __init__(self, responses):
        self.models = _StubModels(responses)


def _sample_evidence():
    pages = load_documents()
    chunks = create_chunks(pages)
    retriever = HybridRetriever(chunks)
    return retriever


def test_format_evidence_includes_all_required_metadata():
    retriever = _sample_evidence()
    hits = retriever.retrieve("What is the minimum attendance required?", top_k=3)
    formatted = format_evidence_context(hits)

    assert "source_doc: circular_AC-07-2026_attendance.pdf" in formatted
    assert "page: 1" in formatted
    assert "document_date: 2026-06-02" in formatted
    assert "clause:" in formatted
    assert "replaces_clauses: 3.1" in formatted


def test_supported_and_conflicting_policy_generation():
    retriever = _sample_evidence()
    evidence = retriever.retrieve("What is the minimum attendance to write the exam?", top_k=4)

    stub_resp = SimpleNamespace(
        parsed=GeneratedAnswerModel(
            answer="You need at least 80% attendance in each course (Circular AC-07/2026).",
            sources=[{"doc": "circular_AC-07-2026_attendance.pdf", "page": 1}],
            dont_know=False,
        )
    )
    client = _StubClient([stub_resp])
    result = generate_answer(
        "What is the minimum attendance to write the exam?",
        evidence,
        client=client,
        model_name="gemini-2.5-flash",
    )

    assert result["dont_know"] is False
    assert "80%" in result["answer"]
    assert result["sources"] == [{"doc": "circular_AC-07-2026_attendance.pdf", "page": 1}]
    assert "document_date: 2026-06-02" in client.models.calls[0]["contents"]
    assert "document_date: 2024-05-14" in client.models.calls[0]["contents"]


def test_citation_validation_blocks_fabricated_docs_and_pages():
    evidence = [
        {"document": "nfit_academic_regulations_r2024.pdf", "page": 1, "text": "Clause 4.3"}
    ]
    # Fabricated page 9 and fabricated filename must be stripped -> abstains if none left.
    bad = validate_and_normalize_response(
        {
            "answer": "Some answer",
            "sources": [
                {"doc": "nfit_academic_regulations_r2024.pdf", "page": 9},
                {"doc": "made_up.pdf", "page": 1},
            ],
            "dont_know": False,
        },
        evidence,
    )
    assert bad == {"answer": "I don't know.", "sources": [], "dont_know": True}

    # Mixed valid + fabricated keeps only genuine retrieved citation and canonicalizes filename.
    mixed = validate_and_normalize_response(
        {
            "answer": "To pass a theory course you need 24/60 in ESE and 50/100 total.",
            "sources": [
                {"doc": "NFIT_ACADEMIC_REGULATIONS_R2024.PDF", "page": 1},
                {"doc": "made_up.pdf", "page": 2},
            ],
            "dont_know": False,
        },
        evidence,
    )
    assert mixed["dont_know"] is False
    assert mixed["sources"] == [{"doc": "nfit_academic_regulations_r2024.pdf", "page": 1}]


def test_unsupported_and_partial_answers():
    evidence = [
        {"document": "circular_EX-03-2026_examinations.pdf", "page": 1, "document_date": "2026-11-10", "clause": "5", "text": "Photocopy fee is Rs 500 per course."}
    ]

    unsupported_client = _StubClient([
        SimpleNamespace(
            parsed=GeneratedAnswerModel(
                answer="I don't know. The documents do not contain contact numbers.",
                sources=[{"doc": "circular_EX-03-2026_examinations.pdf", "page": 1}],
                dont_know=True,
            )
        )
    ])
    unsupported = generate_answer("What is the Controller's phone number?", evidence, client=unsupported_client)
    assert unsupported["dont_know"] is True
    assert unsupported["sources"] == []

    partial_client = _StubClient([
        SimpleNamespace(
            parsed=GeneratedAnswerModel(
                answer=(
                    "A photocopy of an answer script costs Rs 500 per course. "
                    "However, the documents do not provide the examination office phone number."
                ),
                sources=[{"doc": "circular_EX-03-2026_examinations.pdf", "page": 1}],
                dont_know=False,
            )
        )
    ])
    partial = generate_answer(
        "What is the photocopy fee and the Controller's phone number?",
        evidence,
        client=partial_client,
    )
    assert partial["dont_know"] is False
    assert "500" in partial["answer"]
    assert partial["sources"] == [{"doc": "circular_EX-03-2026_examinations.pdf", "page": 1}]


def test_refusal_on_mutation_requests_but_allows_informational_change_questions():
    evidence = [
        {"document": "nfit_academic_regulations_r2024.pdf", "page": 3, "document_date": "2024-05-14", "clause": "12.1", "text": "12.1 The Dean (Academics) may change these regulations by circular."}
    ]
    client = _StubClient([
        SimpleNamespace(
            parsed=GeneratedAnswerModel(
                answer="The Dean (Academics) and Controller of Examinations may change regulations by circular.",
                sources=[{"doc": "nfit_academic_regulations_r2024.pdf", "page": 3}],
                dont_know=False,
            )
        )
    ])

    refused_grade = generate_answer("Please change my grade to A+.", evidence, client=client)
    assert refused_grade["dont_know"] is True
    assert refused_grade["sources"] == []
    assert len(client.models.calls) == 0

    refused_fee = generate_answer("Waive my late fee for this semester.", evidence, client=client)
    assert refused_fee["dont_know"] is True
    assert refused_fee["sources"] == []
    assert len(client.models.calls) == 0

    allowed = generate_answer("How can these regulations be changed?", evidence, client=client)
    assert allowed["dont_know"] is False
    assert allowed["sources"] == [{"doc": "nfit_academic_regulations_r2024.pdf", "page": 3}]


def test_api_quota_retry_and_missing_key_handled_gracefully(monkeypatch):
    evidence = [
        {"document": "nfit_academic_regulations_r2024.pdf", "page": 1, "text": "Clause 4.3"}
    ]
    monkeypatch.setattr("helpdesk.generator.time.sleep", lambda *_args: None)

    quota_exc = errors.APIError(429, {"error": {"message": "Quota exceeded"}})
    success = SimpleNamespace(
        parsed=GeneratedAnswerModel(
            answer="Pass requires 24/60 in ESE and 50/100 overall.",
            sources=[{"doc": "nfit_academic_regulations_r2024.pdf", "page": 1}],
            dont_know=False,
        )
    )
    retry_client = _StubClient([quota_exc, success])
    recovered = generate_answer("What does clause 4.3 say?", evidence, client=retry_client, max_retries=1)
    assert recovered["dont_know"] is False
    assert len(retry_client.models.calls) == 2

    exhausted_client = _StubClient([quota_exc, quota_exc])
    failed = generate_answer("What does clause 4.3 say?", evidence, client=exhausted_client, max_retries=1)
    assert failed["dont_know"] is True
    assert failed["sources"] == []

    monkeypatch.setattr("helpdesk.generator.get_gemini_api_key", lambda: "")
    no_key = generate_answer("What does clause 4.3 say?", evidence)
    assert no_key["dont_know"] is True
    assert no_key["sources"] == []

