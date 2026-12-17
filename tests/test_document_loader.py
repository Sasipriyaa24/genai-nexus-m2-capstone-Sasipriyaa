from pathlib import Path

from helpdesk.config import DOCUMENTS_DIR
from helpdesk.document_loader import load_documents, load_pdf


def test_load_documents_extracts_all_four_pdfs():
    pages = load_documents(DOCUMENTS_DIR)
    assert len(pages) == 6

    docs = sorted({p["document"] for p in pages})
    assert docs == [
        "circular_AC-07-2026_attendance.pdf",
        "circular_EX-03-2026_examinations.pdf",
        "nfit_academic_regulations_r2024.pdf",
        "nfit_fee_and_refund_policy_2026-27.pdf",
    ]

    for record in pages:
        assert set(["document", "doc", "page", "document_date", "text"]).issubset(record.keys())
        assert record["document"] == record["doc"]
        assert isinstance(record["page"], int) and record["page"] >= 1
        assert record["document_date"]
        assert record["text"].strip()


def test_document_dates_and_pages_are_accurate():
    pages = load_documents(DOCUMENTS_DIR)
    by_doc = {}
    for p in pages:
        by_doc.setdefault(p["document"], []).append(p)

    assert [p["page"] for p in by_doc["nfit_academic_regulations_r2024.pdf"]] == [1, 2, 3]
    assert all(p["document_date"] == "2024-05-14" for p in by_doc["nfit_academic_regulations_r2024.pdf"])
    assert by_doc["nfit_fee_and_refund_policy_2026-27.pdf"][0]["document_date"] == "2026-04-01"
    assert by_doc["circular_AC-07-2026_attendance.pdf"][0]["document_date"] == "2026-06-02"
    assert by_doc["circular_EX-03-2026_examinations.pdf"][0]["document_date"] == "2026-11-10"


def test_tables_preserved_as_structured_rows():
    pages = load_documents(DOCUMENTS_DIR)
    reg_p2 = next(p for p in pages if p["document"] == "nfit_academic_regulations_r2024.pdf" and p["page"] == 2)
    fee_p1 = next(p for p in pages if p["document"] == "nfit_fee_and_refund_policy_2026-27.pdf" and p["page"] == 1)

    assert "| Total marks (out of 100) | Letter grade | Grade points |" in reg_p2["text"]
    assert "| 90 to 100 | O (Outstanding) | 10 |" in reg_p2["text"]
    assert "| Tuition fee | Rs 1,25,000 | In part, see section 3 |" in fee_p1["text"]
    assert "| In week 3 or week 4 of classes | 50% |" in fee_p1["text"]


def test_missing_or_unreadable_pdfs_handled_gracefully(tmp_path: Path):
    assert load_documents(tmp_path / "does_not_exist") == []
    assert load_pdf(tmp_path / "missing.pdf") == []

    corrupt = tmp_path / "broken.pdf"
    corrupt.write_bytes(b"not a valid pdf file")
    assert load_pdf(corrupt) == []
    assert load_documents(tmp_path) == []

