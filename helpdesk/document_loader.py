"""Load PDF pages and preserve source metadata using PyMuPDF.

Extracts text and tables from PDF documents in reading order, cleans layout
artifacts and excess whitespace without altering meaning, and preserves exact
filename, 1-based page number, and document date grounded in the PDF text.
"""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import re
from typing import Any

import pymupdf

from helpdesk.config import DOCUMENTS_DIR

logger = logging.getLogger(__name__)

_MONTH_DATE_PATTERNS = (
    re.compile(r"(?i)\bDate\s*:\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4})\b"),
    re.compile(
        r"(?i)\b(?:Issued|Approved|Dated)(?:\s+by\s+[^.\n]+?)?\s+on\s+"
        r"(\d{1,2}\s+[A-Za-z]+\s+\d{4})\b"
    ),
    re.compile(r"\b(\d{1,2}\s+[A-Za-z]+\s+\d{4})\b"),
)
_ISO_DATE_PATTERN = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_FOOTER_PAGE_PATTERN = re.compile(r"-\s*page\s+\d+\b", re.IGNORECASE)


def _normalize_cell(value: Any) -> str:
    """Collapse internal whitespace inside a table cell."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _format_table_markdown(rows: list[list[Any]]) -> str:
    """Format extracted table rows as a Markdown pipe table."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        normalized = [_normalize_cell(cell) for cell in row]
        if any(normalized):
            cleaned_rows.append(normalized)

    if not cleaned_rows:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]

    header = padded[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in range(col_count)) + " |",
    ]
    for data_row in padded[1:]:
        lines.append("| " + " | ".join(data_row) + " |")
    return "\n".join(lines)


def _clean_text_block(raw_text: str) -> str:
    """Clean wrapped lines and redundant horizontal spaces within a text block."""
    raw_lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in raw_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    ]
    raw_lines = [line for line in raw_lines if line]
    if not raw_lines:
        return ""

    merged: list[str] = [raw_lines[0]]
    for line in raw_lines[1:]:
        prev = merged[-1]
        # Join lines that wrap mid-paragraph; keep short header/signature lines separate.
        looks_like_wrapped_prose = len(prev) >= 58 and not prev.endswith(":")
        if looks_like_wrapped_prose:
            if prev.endswith("-") and len(prev) >= 2 and prev[-2].isalpha() and line[0].islower():
                merged[-1] = prev[:-1] + line
            else:
                merged[-1] = f"{prev} {line}"
        else:
            merged.append(line)

    return "\n".join(merged).strip()


def _is_running_footer(block_text: str, y0: float, page_height: float) -> bool:
    """Detect bottom-margin running page footers (e.g., '... - page 1')."""
    if y0 < page_height * 0.90:
        return False
    return bool(_FOOTER_PAGE_PATTERN.search(block_text))


def _block_overlaps_table(
    block_bbox: tuple[float, float, float, float],
    table_bboxes: list[tuple[float, float, float, float]],
    tolerance: float = 2.0,
) -> bool:
    """Return True if a text block's center falls inside any detected table bbox."""
    bx0, by0, bx1, by1 = block_bbox
    cx = (bx0 + bx1) / 2.0
    cy = (by0 + by1) / 2.0
    for tx0, ty0, tx1, ty1 in table_bboxes:
        if (tx0 - tolerance) <= cx <= (tx1 + tolerance) and (ty0 - tolerance) <= cy <= (ty1 + tolerance):
            return True
    return False


def _extract_page_text(page: pymupdf.Page) -> str:
    """Extract clean reading-order text from a PDF page with tables preserved."""
    page_height = float(page.rect.height)
    found_tables = page.find_tables()
    tables = list(found_tables.tables) if found_tables else []
    table_bboxes = [tuple(float(v) for v in table.bbox) for table in tables]

    elements: list[tuple[float, float, str]] = []

    for table, bbox in zip(tables, table_bboxes):
        md_table = _format_table_markdown(table.extract())
        if md_table:
            elements.append((bbox[1], bbox[0], md_table))

    for block in page.get_text("blocks"):
        bx0, by0, bx1, by1, text, _block_no, block_type = block
        if block_type != 0:  # Ignore non-text image blocks.
            continue
        if _is_running_footer(text, float(by0), page_height):
            continue
        if _block_overlaps_table((float(bx0), float(by0), float(bx1), float(by1)), table_bboxes):
            continue
        cleaned = _clean_text_block(text)
        if cleaned:
            elements.append((float(by0), float(bx0), cleaned))

    elements.sort(key=lambda item: (round(item[0], 1), round(item[1], 1)))
    combined = "\n\n".join(text for _, _, text in elements)
    return re.sub(r"\n{3,}", "\n\n", combined).strip()


def extract_document_date(pages_text: list[str]) -> str | None:
    """Extract and normalize the document issue/approval date as YYYY-MM-DD."""
    for text in pages_text:
        for pattern in _MONTH_DATE_PATTERNS:
            for match in pattern.finditer(text):
                candidate = re.sub(r"\s+", " ", match.group(1)).strip()
                for fmt in ("%d %B %Y", "%d %b %Y"):
                    try:
                        return datetime.strptime(candidate, fmt).date().isoformat()
                    except ValueError:
                        continue
        iso_match = _ISO_DATE_PATTERN.search(text)
        if iso_match:
            try:
                return datetime.strptime(iso_match.group(1), "%Y-%m-%d").date().isoformat()
            except ValueError:
                pass
    return None


def load_pdf(pdf_path: str | Path) -> list[dict[str, Any]]:
    """Load a single PDF into 1-based page records, handling errors gracefully."""
    path = Path(pdf_path)
    if not path.is_file():
        logger.warning("PDF file not found: %s", path)
        return []

    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        logger.warning("Unable to open PDF %s: %s", path, exc)
        return []

    try:
        if doc.page_count == 0:
            logger.warning("PDF has no pages: %s", path)
            return []

        raw_pages: list[tuple[int, str]] = []
        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            page_text = _extract_page_text(page)
            raw_pages.append((page_index + 1, page_text))
    except Exception as exc:
        logger.warning("Failed to extract pages from %s: %s", path, exc)
        return []
    finally:
        doc.close()

    doc_date = extract_document_date([text for _, text in raw_pages])
    records: list[dict[str, Any]] = []
    for page_num, text in raw_pages:
        records.append({
            "document": path.name,
            "doc": path.name,
            "page": page_num,
            "document_date": doc_date,
            "text": text,
        })
    return records


def load_documents(documents_dir: str | Path = DOCUMENTS_DIR) -> list[dict[str, Any]]:
    """Discover all PDFs in documents_dir and return page records."""
    directory = Path(documents_dir)
    if not directory.is_dir():
        logger.warning("Documents directory not found: %s", directory)
        return []

    pdf_files = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: p.name.lower(),
    )
    if not pdf_files:
        logger.warning("No PDF files found in: %s", directory)
        return []

    all_records: list[dict[str, Any]] = []
    for pdf_path in pdf_files:
        all_records.extend(load_pdf(pdf_path))
    return all_records
