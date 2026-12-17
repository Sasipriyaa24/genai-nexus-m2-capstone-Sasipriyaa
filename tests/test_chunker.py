from helpdesk.chunker import create_chunks
from helpdesk.document_loader import load_documents


def test_chunks_preserve_required_fields_and_sizes():
    pages = load_documents()
    chunks = create_chunks(pages)
    assert len(chunks) > 0

    required_keys = {"chunk_id", "document", "doc", "page", "document_date", "clause", "text"}
    chunk_ids = set()
    for chunk in chunks:
        assert required_keys.issubset(chunk.keys())
        assert chunk["chunk_id"] not in chunk_ids
        chunk_ids.add(chunk["chunk_id"])
        assert chunk["document"] == chunk["doc"]
        assert isinstance(chunk["page"], int) and chunk["page"] >= 1
        assert chunk["document_date"]
        assert 80 <= len(chunk["text"]) <= 1000


def test_zero_content_loss_across_all_pages():
    pages = load_documents()
    chunks = create_chunks(pages)

    for page_record in pages:
        doc = page_record["document"]
        page_num = page_record["page"]
        page_chunks_text = "\n".join(
            c["text"] for c in chunks if c["document"] == doc and c["page"] == page_num
        )
        for line in page_record["text"].splitlines():
            stripped = line.strip()
            if stripped:
                assert stripped in page_chunks_text, f"Lost line on {doc} p.{page_num}: {stripped}"


def test_tables_stay_intact_with_headings():
    pages = load_documents()
    chunks = create_chunks(pages)

    grades_chunks = [
        c for c in chunks
        if c["document"] == "nfit_academic_regulations_r2024.pdf" and "90 to 100" in c["text"]
    ]
    assert len(grades_chunks) == 1
    grades = grades_chunks[0]
    assert grades["page"] == 2
    assert grades["is_table"] is True
    assert "5. Grades" in grades["text"]
    assert "| Absent from the ESE | AB (Absent) | 0 |" in grades["text"]

    fees_chunks = [
        c for c in chunks
        if c["document"] == "nfit_fee_and_refund_policy_2026-27.pdf" and "Rs 1,25,000" in c["text"]
    ]
    assert len(fees_chunks) == 1
    assert "1. Fees for each semester (B.Tech)" in fees_chunks[0]["text"]
    assert "| Caution deposit (paid once, at admission) | Rs 10,000 | Yes, see section 5 |" in fees_chunks[0]["text"]

    refund_chunks = [
        c for c in chunks
        if c["document"] == "nfit_fee_and_refund_policy_2026-27.pdf" and "After week 6" in c["text"]
    ]
    assert len(refund_chunks) == 1
    refund = refund_chunks[0]
    assert refund["page"] == 1
    assert refund["is_table"] is True
    assert "3. Tuition fee refund if you withdraw from the institute" in refund["text"]
    assert "| Before the first day of classes | 100%, minus a processing fee of Rs 5,000 |" in refund["text"]
    assert "| In week 3 or week 4 of classes | 50% |" in refund["text"]


def test_circular_overrides_and_multipage_section_links():
    pages = load_documents()
    chunks = create_chunks(pages)

    ac_clauses = [c for c in chunks if c["document"] == "circular_AC-07-2026_attendance.pdf"]
    assert any("3.1" in c["replaces_clauses"] for c in ac_clauses)
    assert any("3.3" in c["replaces_clauses"] for c in ac_clauses)
    assert any("3.5" in c["replaces_clauses"] for c in ac_clauses)

    ex_clauses = [c for c in chunks if c["document"] == "circular_EX-03-2026_examinations.pdf"]
    assert any(set(["7.2", "7.3"]).issubset(set(c["replaces_clauses"])) for c in ex_clauses)

    assessment_p1 = next(
        c for c in chunks
        if c["document"] == "nfit_academic_regulations_r2024.pdf" and "4.3" in c["clauses"]
    )
    assessment_p2 = next(
        c for c in chunks
        if c["document"] == "nfit_academic_regulations_r2024.pdf" and "4.4" in c["clauses"]
    )
    assert assessment_p1["page"] == 1
    assert assessment_p2["page"] == 2
    assert assessment_p1["related_pages"] == [1, 2]
    assert assessment_p2["related_pages"] == [1, 2]
    assert "4. Assessment" in assessment_p2["text"]

