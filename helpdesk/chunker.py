"""Clause- and table-aware document chunking.

Splits extracted PDF pages into self-contained retrieval chunks organized by
document headings, numbered clauses, circular items, and complete tables while
preserving filename, 1-based page number, document date, and clause metadata.
"""

from __future__ import annotations

import re
from typing import Any

DEFAULT_MAX_CHUNK_CHARS = 560
DEFAULT_PROSE_OVERLAP_CHARS = 120

_SUBCLAUSE_RE = re.compile(r"^(\d+\.\d+)\b")
_TOP_ITEM_RE = re.compile(r"^(\d+)\.\s+")
_SECTION_HEADING_RE = re.compile(r"^(\d+)\.\s+([^\n]+)$")
_CIRCULAR_SUBJECT_RE = re.compile(r"(?i)^Subject\s*:\s*(.+)$", re.MULTILINE)
_REGULATION_TARGET_RE = re.compile(r"(?i)\b(R\d{4})\b")
_REPLACES_CLAUSE_RE = re.compile(
    r"(?i)replaces?\s+(?:the\s+first\s+sentence\s+of\s+)?clauses?\s+"
    r"(\d+\.\d+(?:\s*(?:,|and)\s*\d+\.\d+)*)"
)


def _is_table_block(block: str) -> bool:
    """Return True if the block is a Markdown pipe table."""
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    return len(lines) >= 2 and lines[0].startswith("|") and lines[1].startswith("| ---")


def _is_section_heading(block: str) -> bool:
    """Detect numbered section headings (e.g. '3. Attendance') without sentence punctuation."""
    if "\n" in block.strip():
        return False
    match = _SECTION_HEADING_RE.match(block.strip())
    if not match:
        return False
    title = match.group(2).strip()
    if title.endswith(".") or ". " in title:
        return False
    return True


def _extract_block_clause_id(block: str) -> str | None:
    """Extract leading sub-clause (e.g. '4.3') or circular item number (e.g. '2')."""
    stripped = block.strip()
    sub = _SUBCLAUSE_RE.match(stripped)
    if sub:
        return sub.group(1)
    if not _is_section_heading(stripped):
        item = _TOP_ITEM_RE.match(stripped)
        if item:
            return item.group(1)
    return None


def _extract_replaced_clauses(text: str) -> list[str]:
    """Extract older clause numbers explicitly replaced by this text."""
    replaced: list[str] = []
    for match in _REPLACES_CLAUSE_RE.finditer(text):
        for num in re.findall(r"\d+\.\d+", match.group(1)):
            if num not in replaced:
                replaced.append(num)
    return replaced


def _split_long_prose(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Fallback sentence-boundary splitter with overlap for unusually long prose blocks."""
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars or not current:
            current = candidate
        else:
            chunks.append(current)
            tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
            # Snap overlap start to a word boundary so words are never cut in half.
            if " " in tail:
                tail = tail.split(" ", 1)[1]
            current = f"{tail} {sentence}".strip() if tail else sentence

    if current:
        chunks.append(current)
    return chunks


def _format_clause_label(clauses: list[str], fallback: str) -> str:
    """Build a concise clause label from the list of clause IDs in a chunk."""
    if not clauses:
        return fallback
    if len(clauses) == 1:
        return clauses[0]
    return f"{clauses[0]}-{clauses[-1]}"


def _finalize_chunk(
    doc: str,
    page: int,
    doc_date: str | None,
    chunk_index: int,
    section: str,
    clauses: list[str],
    text: str,
    is_table: bool,
    fallback_clause: str,
    related_pages: list[int] | None = None,
) -> dict[str, Any]:
    """Construct a normalized chunk dictionary with complete metadata."""
    cleaned_text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return {
        "chunk_id": f"{doc}_p{page}_c{chunk_index:02d}",
        "document": doc,
        "doc": doc,
        "page": page,
        "document_date": doc_date,
        "clause": _format_clause_label(clauses, fallback_clause),
        "clauses": list(clauses),
        "section": section,
        "is_table": is_table,
        "replaces_clauses": _extract_replaced_clauses(cleaned_text),
        "related_pages": related_pages or [page],
        "text": cleaned_text,
    }


def _chunk_page_blocks(
    page_record: dict[str, Any],
    active_section: str,
    section_pages: dict[str, list[int]],
    max_chunk_chars: int,
    overlap_chars: int,
) -> tuple[list[dict[str, Any]], str]:
    """Partition one page's blocks into structure-aware chunks."""
    doc = page_record.get("document") or page_record["doc"]
    page = int(page_record["page"])
    doc_date = page_record.get("document_date")
    raw_text = page_record.get("text", "").strip()
    if not raw_text:
        return [], active_section

    blocks = [b.strip() for b in raw_text.split("\n\n") if b.strip()]
    subject_match = _CIRCULAR_SUBJECT_RE.search(raw_text)
    circular_subject = subject_match.group(1).strip() if subject_match else ""

    chunks: list[dict[str, Any]] = []
    chunk_idx = 1

    # Buffer for document header / preamble blocks before the first numbered section or item.
    preamble_blocks: list[str] = []
    idx = 0
    while idx < len(blocks):
        blk = blocks[idx]
        if _is_section_heading(blk) or _extract_block_clause_id(blk) is not None or _is_table_block(blk):
            break
        preamble_blocks.append(blk)
        idx += 1

    if preamble_blocks:
        preamble_text = "\n\n".join(preamble_blocks)
        section_label = circular_subject or "Document Header"
        chunks.append(
            _finalize_chunk(
                doc=doc,
                page=page,
                doc_date=doc_date,
                chunk_index=chunk_idx,
                section=section_label,
                clauses=[],
                text=preamble_text,
                is_table=False,
                fallback_clause="preamble",
            )
        )
        chunk_idx += 1
        if circular_subject and not active_section:
            active_section = circular_subject

    current_section = active_section
    pending_heading: str | None = None
    pending_intro: list[str] = []
    group_texts: list[str] = []
    group_clauses: list[str] = []

    def flush_group() -> None:
        nonlocal chunk_idx, group_texts, group_clauses
        if not group_texts:
            return
        body = "\n\n".join(group_texts)
        if current_section and not body.startswith(current_section):
            body = f"{current_section}\n\n{body}"
        chunks.append(
            _finalize_chunk(
                doc=doc,
                page=page,
                doc_date=doc_date,
                chunk_index=chunk_idx,
                section=current_section or "General",
                clauses=group_clauses,
                text=body,
                is_table=False,
                fallback_clause=current_section or "section",
                related_pages=section_pages.get(current_section, [page]),
            )
        )
        chunk_idx += 1
        group_texts = []
        group_clauses = []

    while idx < len(blocks):
        blk = blocks[idx]

        if _is_section_heading(blk):
            flush_group()
            if pending_intro:
                # Attach any stray intro text before a new heading to its previous section.
                stray_body = "\n\n".join(pending_intro)
                if current_section:
                    stray_body = f"{current_section}\n\n{stray_body}"
                chunks.append(
                    _finalize_chunk(
                        doc=doc,
                        page=page,
                        doc_date=doc_date,
                        chunk_index=chunk_idx,
                        section=current_section or "General",
                        clauses=[],
                        text=stray_body,
                        is_table=False,
                        fallback_clause=current_section or "note",
                    )
                )
                chunk_idx += 1
                pending_intro = []

            current_section = blk
            section_pages.setdefault(current_section, [])
            if page not in section_pages[current_section]:
                section_pages[current_section].append(page)
            pending_heading = blk
            idx += 1
            continue

        if _is_table_block(blk):
            flush_group()
            table_parts: list[str] = []
            if pending_heading:
                table_parts.append(pending_heading)
                pending_heading = None
            elif current_section:
                table_parts.append(current_section)
            if pending_intro:
                table_parts.extend(pending_intro)
                pending_intro = []
            table_parts.append(blk)

            # Attach any immediate trailing non-clause note explaining the table (e.g. grade entries).
            if idx + 1 < len(blocks):
                nxt = blocks[idx + 1]
                if (
                    not _is_section_heading(nxt)
                    and not _is_table_block(nxt)
                    and _extract_block_clause_id(nxt) is None
                ):
                    table_parts.append(nxt)
                    idx += 1

            section_match = _TOP_ITEM_RE.match(current_section)
            table_clause = section_match.group(1) if section_match else "table"
            chunks.append(
                _finalize_chunk(
                    doc=doc,
                    page=page,
                    doc_date=doc_date,
                    chunk_index=chunk_idx,
                    section=current_section or "Table",
                    clauses=[table_clause] if table_clause != "table" else [],
                    text="\n\n".join(table_parts),
                    is_table=True,
                    fallback_clause=table_clause,
                    related_pages=section_pages.get(current_section, [page]),
                )
            )
            chunk_idx += 1
            idx += 1
            continue

        clause_id = _extract_block_clause_id(blk)
        if clause_id is not None:
            # Flush any intro prose preceding a numbered clause if no table consumed it.
            if pending_intro:
                group_texts.extend(pending_intro)
                pending_intro = []
            pending_heading = None

            if current_section:
                section_pages.setdefault(current_section, [])
                if page not in section_pages[current_section]:
                    section_pages[current_section].append(page)

            header_prefix_len = len(current_section) + 2 if current_section else 0
            proposed_len = (
                header_prefix_len
                + sum(len(t) for t in group_texts)
                + 2 * len(group_texts)
                + len(blk)
            )
            if group_texts and proposed_len > max_chunk_chars:
                flush_group()

            if len(blk) + header_prefix_len > max_chunk_chars * 1.6 and not group_texts:
                for piece in _split_long_prose(blk, max_chunk_chars, overlap_chars):
                    text_piece = f"{current_section}\n\n{piece}" if current_section else piece
                    chunks.append(
                        _finalize_chunk(
                            doc=doc,
                            page=page,
                            doc_date=doc_date,
                            chunk_index=chunk_idx,
                            section=current_section or "General",
                            clauses=[clause_id],
                            text=text_piece,
                            is_table=False,
                            fallback_clause=clause_id,
                            related_pages=section_pages.get(current_section, [page]),
                        )
                    )
                    chunk_idx += 1
            else:
                group_texts.append(blk)
                group_clauses.append(clause_id)

            idx += 1
            continue

        # Non-numbered prose block after a heading/clause (either table intro or closing note/signature).
        if pending_heading is not None and not group_texts:
            pending_intro.append(blk)
        elif group_texts:
            group_texts.append(blk)
        elif chunks:
            # Append trailing signature or closing applicability note if compact; else emit own chunk.
            prev_chunk = chunks[-1]
            if len(prev_chunk["text"]) + 2 + len(blk) <= max_chunk_chars:
                prev_chunk["text"] = f"{prev_chunk['text']}\n\n{blk}"
                prev_chunk["replaces_clauses"] = _extract_replaced_clauses(prev_chunk["text"])
            else:
                text_body = f"{current_section}\n\n{blk}" if current_section else blk
                chunks.append(
                    _finalize_chunk(
                        doc=doc,
                        page=page,
                        doc_date=doc_date,
                        chunk_index=chunk_idx,
                        section=current_section or "Note",
                        clauses=[],
                        text=text_body,
                        is_table=False,
                        fallback_clause="note",
                        related_pages=section_pages.get(current_section, [page]),
                    )
                )
                chunk_idx += 1
        else:
            pending_intro.append(blk)

        idx += 1

    flush_group()

    if pending_intro or pending_heading:
        leftover_parts = ([pending_heading] if pending_heading else []) + pending_intro
        chunks.append(
            _finalize_chunk(
                doc=doc,
                page=page,
                doc_date=doc_date,
                chunk_index=chunk_idx,
                section=current_section or "General",
                clauses=[],
                text="\n\n".join(leftover_parts),
                is_table=False,
                fallback_clause="section",
            )
        )

    return chunks, current_section


def create_chunks(
    pages: list[dict[str, Any]],
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_PROSE_OVERLAP_CHARS,
) -> list[dict[str, Any]]:
    """Convert extracted page records into clause- and table-aware chunks."""
    if not pages:
        return []

    # Group pages by document so section context carries cleanly across page boundaries.
    pages_by_doc: dict[str, list[dict[str, Any]]] = {}
    for page in pages:
        doc_name = page.get("document") or page["doc"]
        pages_by_doc.setdefault(doc_name, []).append(page)

    all_chunks: list[dict[str, Any]] = []
    for doc_name, doc_pages in pages_by_doc.items():
        ordered_pages = sorted(doc_pages, key=lambda p: int(p["page"]))
        active_section = ""
        section_pages: dict[str, list[int]] = {}
        doc_chunks: list[dict[str, Any]] = []

        for page_record in ordered_pages:
            page_chunks, active_section = _chunk_page_blocks(
                page_record=page_record,
                active_section=active_section,
                section_pages=section_pages,
                max_chunk_chars=max_chunk_chars,
                overlap_chars=overlap_chars,
            )
            doc_chunks.extend(page_chunks)

        # Backfill full multi-page span and document-level amendment targets onto chunks.
        full_doc_text = "\n".join(str(p.get("text", "")) for p in ordered_pages)
        doc_target_codes = sorted(
            {
                m.upper()
                for m in _REGULATION_TARGET_RE.findall(full_doc_text)
                if m.upper() not in doc_name.upper()
            }
        )
        for chunk in doc_chunks:
            sec = chunk["section"]
            if sec in section_pages:
                chunk["related_pages"] = list(section_pages[sec])
            chunk["amends_codes"] = list(doc_target_codes) if chunk["replaces_clauses"] else []

        all_chunks.extend(doc_chunks)

    return all_chunks
