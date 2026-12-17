import pytest

from helpdesk.chunker import create_chunks
from helpdesk.document_loader import load_documents
from helpdesk.retriever import HybridRetriever, extract_query_clauses


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    pages = load_documents()
    chunks = create_chunks(pages)
    return HybridRetriever(chunks)


def test_extract_query_clauses_distinguishes_clauses_from_metrics():
    clauses, explicit = extract_query_clauses("What does clause 4.3 of the regulations say?")
    assert clauses == ["4.3"]
    assert explicit is True

    bare_clauses, bare_explicit = extract_query_clauses("9.3")
    assert bare_clauses == ["9.3"]
    assert bare_explicit is True

    metric_clauses, _ = extract_query_clauses("My CGPA is 8.2. What is that as a percentage?")
    assert metric_clauses == []


def test_exact_clause_lookup_and_no_confusion_with_single_digits(retriever: HybridRetriever):
    for query, expected_clause, expected_page in [
        ("4.3", "4.3", 1),
        ("What does clause 4.3 of the regulations say?", "4.3", 1),
        ("9.3", "9.3", 3),
    ]:
        results = retriever.retrieve(query, top_k=4)
        assert results
        top = results[0]
        assert expected_clause in top["clauses"]
        assert top["document"] == "nfit_academic_regulations_r2024.pdf"
        assert top["page"] == expected_page
        assert top["clause_match"] is True


def test_hybrid_retrieval_deduplicates_and_preserves_metadata(retriever: HybridRetriever):
    results = retriever.retrieve("What is the minimum attendance I need in a course?", top_k=6)
    assert 1 <= len(results) <= 6
    ids = [r["chunk_id"] for r in results]
    assert len(ids) == len(set(ids))
    for r in results:
        assert {"document", "page", "document_date", "clause", "score", "semantic_score", "bm25_score", "match_reasons"}.issubset(r.keys())

    docs = {r["document"] for r in results}
    assert "circular_AC-07-2026_attendance.pdf" in docs
    assert "nfit_academic_regulations_r2024.pdf" in docs
    # Circular AC-07/2026 replaces R2024 clause 3.3, so it must not link to Fee Policy clause 3.3.
    assert not any(
        r["document"] == "nfit_fee_and_refund_policy_2026-27.pdf" and r["linked_via"]
        for r in results
    )


def test_paraphrase_and_table_retrieval(retriever: HybridRetriever):
    degree_results = retriever.retrieve("How many credits are required to graduate with a B.Tech?", top_k=4)
    assert any(
        r["document"] == "nfit_academic_regulations_r2024.pdf" and r["page"] == 3 and "11.1" in r["clauses"]
        for r in degree_results
    )

    refund_results = retriever.retrieve("If I leave in week 3 of classes how much tuition is refunded?", top_k=6)
    assert any(
        r["document"] == "nfit_fee_and_refund_policy_2026-27.pdf" and r["is_table"] and "50%" in r["text"]
        for r in refund_results
    )
    assert any(
        r["document"] == "nfit_fee_and_refund_policy_2026-27.pdf" and "1,25,000" in r["text"]
        for r in refund_results
    )

