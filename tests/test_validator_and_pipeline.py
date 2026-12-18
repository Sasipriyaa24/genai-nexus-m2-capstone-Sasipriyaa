import json
from types import SimpleNamespace

import pytest

from helpdesk.chunker import create_chunks
from helpdesk.config import QUESTIONS_DIR
from helpdesk.document_loader import load_documents
from helpdesk.generator import GeneratedAnswerModel
from helpdesk.pipeline import ask, evaluate_evidence
from helpdesk.retriever import HybridRetriever
from helpdesk.validator import assess_evidence_coverage, validate_circular_precedence


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    pages = load_documents()
    chunks = create_chunks(pages)
    return HybridRetriever(chunks)


class _RecordingClient:
    def __init__(self, handler):
        self._handler = handler
        self.calls = []
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents})
        return self._handler(contents)


def test_all_ten_sample_questions_classification_and_precedence(retriever: HybridRetriever):
    questions = json.loads((QUESTIONS_DIR / "sample_questions.json").read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in questions}

    # S01-S08 must all be classified as supported.
    for qid in [f"S0{i}" for i in range(1, 9)]:
        evidence, assessment = evaluate_evidence(by_id[qid]["question"], retriever=retriever)
        assert assessment.status == "supported", f"{qid} failed: {assessment.reason}"
        assert len(evidence) > 0

    # S01 must NOT treat Fee Policy clause 3.3 as superseded by Circular AC-07/2026 (which replaces R2024 3.3).
    _, s01_assess = evaluate_evidence(by_id["S01"]["question"], retriever=retriever)
    assert s01_assess.precedence_notes == []
    assert all(c["precedence_status"] == "active" for c in s01_assess.validated_evidence)

    # S02 and S03 must validate circular modification precedence over R2024.
    _, s02_assess = evaluate_evidence(by_id["S02"]["question"], retriever=retriever)
    assert any("circular_AC-07-2026_attendance.pdf" in note for note in s02_assess.precedence_notes)
    r2024_31 = next(
        c for c in s02_assess.validated_evidence
        if c["document"] == "nfit_academic_regulations_r2024.pdf" and "3.1" in c["clauses"]
    )
    assert r2024_31["precedence_status"] == "partially_superseded"
    assert "3.1" in r2024_31["superseded_clauses"]

    # S09 must be classified as prediction and decline without predicting approval.
    _, s09_assess = evaluate_evidence(by_id["S09"]["question"], retriever=retriever)
    assert s09_assess.status == "prediction"
    s09_res = ask(by_id["S09"]["question"], retriever=retriever)
    assert s09_res["dont_know"] is True
    assert s09_res["sources"] == []
    assert "cannot predict" in s09_res["answer"].lower() or "don't know" in s09_res["answer"].lower()

    # S10 must be classified as unsupported (contact attribute missing despite 'Dean (Academics)' keyword hits).
    _, s10_assess = evaluate_evidence(by_id["S10"]["question"], retriever=retriever)
    assert s10_assess.status == "unsupported"
    s10_res = ask(by_id["S10"]["question"], retriever=retriever)
    assert s10_res == {"answer": "I don't know.", "sources": [], "dont_know": True}


def test_five_question_categories_and_edge_cases(retriever: HybridRetriever):
    # 1. Missing explicit clause must abstain even when 'clause'/'regulations' keywords match.
    _, fake_clause = evaluate_evidence("What does clause 15.2 of the regulations say?", retriever=retriever)
    assert fake_clause.status == "unsupported"
    assert ask("What does clause 15.2 of the regulations say?", retriever=retriever) == {
        "answer": "I don't know.",
        "sources": [],
        "dont_know": True,
    }

    # 2. Out-of-scope keyword trap ('hostel' appears in Fee Policy, 'Wi-Fi password' does not).
    _, wifi_assess = evaluate_evidence("What is the hostel Wi-Fi password?", retriever=retriever)
    assert wifi_assess.status == "unsupported"

    # 3. Mutation / change request refuses immediately.
    client = _RecordingClient(lambda _c: None)
    mut_res = ask("Please change my attendance to 85%.", client=client, retriever=retriever)
    assert mut_res["dont_know"] is True
    assert mut_res["sources"] == []
    assert len(client.calls) == 0

    # 4. Partial question: supported attendance + unsupported Dean phone number.
    partial_q = "What is the minimum attendance required, and what is the Dean's phone number?"
    _, partial_assess = evaluate_evidence(partial_q, retriever=retriever)
    assert partial_assess.status == "partial"
    assert len(partial_assess.supported_subquestions) == 1
    assert len(partial_assess.unsupported_subquestions) == 1

    # 5. Compound question with anaphoric follow-up ('where do I apply') must stay fully supported.
    _, reeval_assess = evaluate_evidence(
        "What is the fee for re-evaluation and where do I apply?",
        retriever=retriever,
    )
    assert reeval_assess.status == "supported"

    partial_client = _RecordingClient(
        lambda _c: SimpleNamespace(
            parsed=GeneratedAnswerModel(
                answer=(
                    "You need at least 80% attendance in each course (Circular AC-07/2026). "
                    "The documents do not contain the Dean's phone number."
                ),
                sources=[{"doc": "circular_AC-07-2026_attendance.pdf", "page": 1}],
                dont_know=False,
            )
        )
    )
    partial_res = ask(partial_q, client=partial_client, retriever=retriever)
    assert partial_res["dont_know"] is False
    assert partial_res["sources"] == [{"doc": "circular_AC-07-2026_attendance.pdf", "page": 1}]
    assert "Supported part(s)" in partial_client.calls[0]["contents"]
    assert "Unsupported part(s)" in partial_client.calls[0]["contents"]


def test_fake_citation_from_gemini_is_blocked_in_pipeline(retriever: HybridRetriever):
    fake_client = _RecordingClient(
        lambda _c: SimpleNamespace(
            parsed=GeneratedAnswerModel(
                answer="You need 160 credits.",
                sources=[{"doc": "nonexistent.pdf", "page": 99}],
                dont_know=False,
            )
        )
    )
    res = ask("How many credits do I need to get my B.Tech degree?", client=fake_client, retriever=retriever)
    assert res == {"answer": "I don't know.", "sources": [], "dont_know": True}


def test_validate_circular_precedence_only_marks_replaced_clauses():
    sample = [
        {
            "document": "nfit_academic_regulations_r2024.pdf",
            "page": 2,
            "document_date": "2024-05-14",
            "clause": "7.4",
            "clauses": ["7.4"],
            "replaces_clauses": [],
            "text": "7.4 Re-evaluation is done by a different examiner.",
        },
        {
            "document": "circular_EX-03-2026_examinations.pdf",
            "page": 1,
            "document_date": "2026-11-10",
            "clause": "5",
            "clauses": ["5"],
            "replaces_clauses": ["7.2", "7.3"],
            "text": "5. Photocopy and re-evaluation (this replaces clauses 7.2 and 7.3 of R2024).",
        },
    ]
    annotated, notes = validate_circular_precedence(sample)
    assert annotated[0]["precedence_status"] == "active"
    assert notes == []
