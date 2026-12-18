"""Hybrid retrieval combining semantic FAISS search, BM25, and exact clause lookup.

Builds dense vector and lexical indexes from document chunks, performs rank
fusion with exact clause/circular matching, preserves original-to-amendment
links dynamically from extracted metadata, and returns deduplicated ranked
evidence with relevance scores and full source metadata.
"""

from __future__ import annotations

import os
import re
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "get", "have", "how", "i", "if", "in", "is", "it", "may",
    "me", "my", "of", "on", "or", "say", "says", "that", "the", "this", "to",
    "what", "when", "where", "which", "who", "will", "with", "you", "your",
})

_CLAUSE_CANDIDATE_RE = re.compile(r"(?<!\d)(\d+\.\d+)(?!\d)")
_PREFIXED_CLAUSE_RE = re.compile(
    r"(?i)\b(?:clause|clauses|rule|rules|section|sections)\s+"
    r"(\d+\.\d+(?:\s*(?:,|and)\s*\d+\.\d+)*)"
)
_METRIC_BEFORE_NUM_RE = re.compile(
    r"(?i)\b(?:cgpa|sgpa|gpa|grade\s*point|rs\.?|inr|%|percent|percentage)\s*(?:is|of|=|:)?\s*$"
)
_CIRCULAR_CODE_RE = re.compile(r"(?i)\b([A-Z]{2}-\d{2}[-/]\d{4}|R\d{4})\b")
_CROSS_REF_SECTION_RE = re.compile(r"(?i)\bsee\s+section\s+(\d+)\b")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving decimal clause IDs and compound word parts."""
    lowered = text.lower()
    raw_tokens = re.findall(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", lowered)
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
        # Expand hyphenated/slashed terms (e.g. 're-evaluation' -> 'reevaluation', 'evaluation').
        if "-" in tok or "/" in tok:
            parts = [p for p in re.split(r"[-/]", tok) if p and p not in _STOPWORDS]
            tokens.extend(parts)
            joined = re.sub(r"[-/]", "", tok)
            if joined and joined not in _STOPWORDS:
                tokens.append(joined)
    return tokens


def extract_query_clauses(question: str) -> tuple[list[str], bool]:
    """Extract likely clause numbers from a question and whether explicitly prefixed.

    Avoids misclassifying numeric metrics (e.g. 'CGPA is 8.2') as clause IDs.
    """
    explicit: list[str] = []
    for match in _PREFIXED_CLAUSE_RE.finditer(question):
        for num in re.findall(r"\d+\.\d+", match.group(1)):
            if num not in explicit:
                explicit.append(num)
    if explicit:
        return explicit, True

    candidates: list[str] = []
    for match in _CLAUSE_CANDIDATE_RE.finditer(question):
        num = match.group(1)
        prefix_window = question[max(0, match.start() - 24) : match.start()]
        suffix_window = question[match.end() : min(len(question), match.end() + 12)]
        if _METRIC_BEFORE_NUM_RE.search(prefix_window):
            continue
        if re.match(r"^\s*%", suffix_window):
            continue
        if num not in candidates:
            candidates.append(num)

    # A bare clause query (e.g. '9.3' or 'What is 9.3?') gets treated as explicit.
    is_bare = bool(candidates) and len(question.strip()) <= 25
    return candidates, is_bare


def extract_query_codes(question: str) -> list[str]:
    """Extract normalized circular or regulation identifiers (e.g. AC072026, R2024)."""
    codes: list[str] = []
    for match in _CIRCULAR_CODE_RE.finditer(question):
        normalized = re.sub(r"[^A-Za-z0-9]", "", match.group(1)).upper()
        if normalized not in codes:
            codes.append(normalized)
    return codes


def _build_search_text(chunk: dict[str, Any]) -> str:
    """Create text representation used for indexing without mutating chunk['text']."""
    doc = chunk.get("document") or chunk.get("doc", "")
    doc_date = chunk.get("document_date") or ""
    clauses = " ".join(chunk.get("clauses", []))
    return f"{doc} {doc_date} {clauses} {chunk['text']}".strip()


def build_semantic_index(
    chunks: list[dict[str, Any]],
    model: SentenceTransformer,
) -> tuple[faiss.IndexFlatIP, np.ndarray]:
    """Encode chunks into L2-normalized embeddings and build a FAISS cosine index."""
    texts = [_build_search_text(c) for c in chunks]
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index, embeddings


def build_bm25_index(chunks: list[dict[str, Any]]) -> BM25Okapi:
    """Build a BM25Okapi keyword index over tokenized chunk contents."""
    corpus = [tokenize_for_bm25(_build_search_text(c)) for c in chunks]
    return BM25Okapi(corpus)


class HybridRetriever:
    """Hybrid retriever combining FAISS semantic search, BM25, and exact clause lookup."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        embedding_model: SentenceTransformer | None = None,
    ):
        if not chunks:
            raise ValueError("Cannot initialize HybridRetriever with empty chunks list.")

        self.chunks = chunks
        self.model_name = model_name
        # Prefer local HuggingFace cache first so offline runs avoid network timeouts.
        if embedding_model is not None:
            self.model = embedding_model
        else:
            try:
                self.model = SentenceTransformer(model_name, local_files_only=True)
            except Exception:
                self.model = SentenceTransformer(model_name, local_files_only=False)

        self.faiss_index, self.embeddings = build_semantic_index(self.chunks, self.model)
        self.bm25 = build_bm25_index(self.chunks)
        self._chunk_norm_codes = [
            re.sub(r"[^A-Za-z0-9]", "", f"{c.get('document', '')} {c['text']}").upper()
            for c in self.chunks
        ]
        dates = sorted({c.get("document_date") or "" for c in self.chunks if c.get("document_date")})
        self._earliest_date = dates[0] if dates else ""
        self._latest_date = dates[-1] if dates else ""
        self._amendment_links = self._build_amendment_links()

    def _build_amendment_links(self) -> dict[int, set[int]]:
        """Link base-policy chunks and circular chunks via replaces_clauses and cross-refs."""
        links: dict[int, set[int]] = {i: set() for i in range(len(self.chunks))}

        # Gather document-level code tokens (e.g. 'R2024') so clause replacements
        # only link to the target regulation/policy document that defines them.
        doc_texts: dict[str, str] = {}
        doc_clause_to_indices: dict[tuple[str, str], list[int]] = {}
        doc_section_to_indices: dict[tuple[str, str], list[int]] = {}
        for idx, chunk in enumerate(self.chunks):
            doc_name = chunk.get("document") or chunk.get("doc", "")
            doc_texts[doc_name] = f"{doc_texts.get(doc_name, '')} {chunk['text']}"
            for cl in chunk.get("clauses", []):
                doc_clause_to_indices.setdefault((doc_name, cl), []).append(idx)
            sec = chunk.get("section", "")
            sec_num_match = re.match(r"^(\d+)\.", sec.strip())
            if sec_num_match:
                doc_section_to_indices.setdefault((doc_name, sec_num_match.group(1)), []).append(idx)

        all_docs = list(doc_texts.keys())
        for idx, chunk in enumerate(self.chunks):
            doc_name = chunk.get("document") or chunk.get("doc", "")
            replaces = chunk.get("replaces_clauses", [])
            if replaces:
                # Identify target documents referenced by this amending document (e.g. 'R2024').
                source_full_text = f"{doc_name} {doc_texts.get(doc_name, '')}".lower()
                target_docs: list[str] = []
                for candidate_doc in all_docs:
                    if candidate_doc == doc_name:
                        continue
                    codes = extract_query_codes(f"{candidate_doc} {doc_texts[candidate_doc]}")
                    if any(code.lower() in source_full_text for code in codes):
                        target_docs.append(candidate_doc)
                if not target_docs:
                    target_docs = [d for d in all_docs if d != doc_name]

                for target_clause in replaces:
                    for target_doc in target_docs:
                        for base_idx in doc_clause_to_indices.get((target_doc, target_clause), []):
                            if base_idx != idx:
                                links[idx].add(base_idx)
                                links[base_idx].add(idx)

            for sec_match in _CROSS_REF_SECTION_RE.finditer(chunk["text"]):
                sec_num = sec_match.group(1)
                for target_idx in doc_section_to_indices.get((doc_name, sec_num), []):
                    if target_idx != idx:
                        links[idx].add(target_idx)
                        links[target_idx].add(idx)

        return links

    def search_semantic(self, question: str, top_k: int | None = None) -> dict[int, float]:
        """Return chunk index -> cosine similarity from FAISS vector search."""
        k = min(top_k or len(self.chunks), len(self.chunks))
        query_vec = self.model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        scores, indices = self.faiss_index.search(query_vec, k)
        return {
            int(idx): max(0.0, float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0
        }

    def search_bm25(self, question: str, top_k: int | None = None) -> dict[int, float]:
        """Return chunk index -> positive BM25 keyword score."""
        query_tokens = tokenize_for_bm25(question)
        if not query_tokens:
            return {}
        raw_scores = self.bm25.get_scores(query_tokens)
        ranked = sorted(
            ((idx, float(score)) for idx, score in enumerate(raw_scores) if score > 0.0),
            key=lambda item: item[1],
            reverse=True,
        )
        if top_k is not None:
            ranked = ranked[:top_k]
        return dict(ranked)

    def search_exact_clauses(self, question: str) -> tuple[dict[int, list[str]], bool]:
        """Find chunks matching exact clause numbers or circular/regulation codes."""
        query_clauses, is_explicit = extract_query_clauses(question)
        query_codes = extract_query_codes(question)
        matches: dict[int, list[str]] = {}

        for idx, chunk in enumerate(self.chunks):
            reasons: list[str] = []
            chunk_clauses = set(chunk.get("clauses", []))
            chunk_replaces = set(chunk.get("replaces_clauses", []))

            for cl in query_clauses:
                if cl in chunk_clauses:
                    reasons.append(f"exact_clause:{cl}")
                elif cl in chunk_replaces:
                    reasons.append(f"amendment_for:{cl}")
                elif re.search(rf"(?<!\d){re.escape(cl)}(?!\d)", chunk["text"]):
                    reasons.append(f"clause_ref:{cl}")

            norm_blob = self._chunk_norm_codes[idx]
            for code in query_codes:
                if code in norm_blob:
                    reasons.append(f"code:{code}")

            if reasons:
                matches[idx] = reasons

        return matches, is_explicit

    def retrieve(
        self,
        question: str,
        top_k: int = 6,
        min_semantic_score: float = 0.25,
        mode: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve ranked, deduplicated chunks using hybrid fusion (or semantic baseline)."""
        if not question or not question.strip():
            return []

        active_mode = (mode or os.getenv("HELPDESK_RETRIEVAL_MODE", "hybrid")).strip().lower()
        sem_scores = self.search_semantic(question)

        if active_mode == "semantic":
            ranked_sem = sorted(
                ((idx, score) for idx, score in sem_scores.items() if score >= min_semantic_score),
                key=lambda item: item[1],
                reverse=True,
            )[:top_k]
            results: list[dict[str, Any]] = []
            for rank, (idx, score) in enumerate(ranked_sem, start=1):
                base = dict(self.chunks[idx])
                base["rank"] = rank
                base["score"] = round(float(score), 4)
                base["semantic_score"] = round(float(score), 4)
                base["bm25_score"] = 0.0
                base["clause_match"] = False
                base["linked_via"] = None
                base["match_reasons"] = [f"semantic:{score:.3f}"]
                results.append(base)
            return results

        bm25_scores = self.search_bm25(question)
        clause_matches, is_explicit_clause = self.search_exact_clauses(question)

        max_sem = max(sem_scores.values(), default=0.0) or 1.0
        max_bm25 = max(bm25_scores.values(), default=0.0) or 1.0

        sem_ranks = {
            idx: rank
            for rank, (idx, score) in enumerate(
                sorted(sem_scores.items(), key=lambda x: x[1], reverse=True), start=1
            )
            if score >= min_semantic_score
        }
        bm25_ranks = {
            idx: rank
            for rank, (idx, _score) in enumerate(
                sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True), start=1
            )
        }

        rrf_k = 20.0
        fused: dict[int, float] = {}
        reasons_map: dict[int, list[str]] = {}

        for idx in range(len(self.chunks)):
            sem_raw = sem_scores.get(idx, 0.0)
            bm25_raw = bm25_scores.get(idx, 0.0)
            exact_reasons = clause_matches.get(idx, [])

            if sem_raw < min_semantic_score and bm25_raw <= 0.0 and not exact_reasons:
                continue

            score = 0.0
            reasons: list[str] = []

            if idx in sem_ranks:
                score += 0.45 * (sem_raw / max_sem) + 1.0 / (rrf_k + sem_ranks[idx])
                reasons.append(f"semantic:{sem_raw:.3f}")

            if idx in bm25_ranks:
                score += 0.40 * (bm25_raw / max_bm25) + 1.0 / (rrf_k + bm25_ranks[idx])
                reasons.append(f"bm25:{bm25_raw:.2f}")

            if exact_reasons:
                has_direct = any(
                    r.startswith("exact_clause:") or r.startswith("amendment_for:")
                    for r in exact_reasons
                )
                if has_direct:
                    score += 1.50 if is_explicit_clause else 1.10
                else:
                    score += 0.40 if is_explicit_clause else 0.20
                reasons.extend(exact_reasons)

            # Gentle recency tie-breaker among relevant chunks derived from corpus dates.
            doc_date = self.chunks[idx].get("document_date") or ""
            if (
                self._latest_date
                and doc_date > self._earliest_date
                and (idx in sem_ranks or idx in bm25_ranks)
            ):
                score += 0.02

            if score > 0.0:
                fused[idx] = score
                reasons_map[idx] = reasons

        ranked_indices = sorted(fused, key=lambda i: fused[i], reverse=True)
        selected_indices = ranked_indices[:top_k]

        # Expand amendment/cross-reference counterparts for top hits so newer circulars
        # and referenced fee tables are never separated from the base rule.
        linked_via_map: dict[int, str] = {}
        anchor_limit = min(3, len(selected_indices))
        for anchor_idx in list(selected_indices[:anchor_limit]):
            for linked_idx in sorted(self._amendment_links.get(anchor_idx, set())):
                if linked_idx not in selected_indices:
                    anchor_doc = self.chunks[anchor_idx].get("document", "")
                    anchor_clause = self.chunks[anchor_idx].get("clause", "")
                    linked_via_map[linked_idx] = f"linked_to:{anchor_doc}#{anchor_clause}"
                    selected_indices.append(linked_idx)
                    if linked_idx not in fused:
                        fused[linked_idx] = fused[anchor_idx] * 0.5
                    reasons_map.setdefault(linked_idx, []).append("amendment_or_cross_ref")
                    if len(selected_indices) >= top_k + 2:
                        break
            if len(selected_indices) >= top_k + 2:
                break

        # Cap final output at top_k while keeping linked amendment/cross-ref chunks if needed.
        # Keep top_k slots by preserving top anchors + up to 2 linked counterparts.
        if len(selected_indices) > top_k:
            anchors = [i for i in selected_indices if i not in linked_via_map]
            linked = [i for i in selected_indices if i in linked_via_map]
            keep_anchors = max(1, top_k - len(linked))
            selected_indices = anchors[:keep_anchors] + linked
            selected_indices = selected_indices[:top_k]

        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for rank, idx in enumerate(selected_indices, start=1):
            base = dict(self.chunks[idx])
            cid = base["chunk_id"]
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            base["rank"] = rank
            base["score"] = round(float(fused[idx]), 4)
            base["semantic_score"] = round(float(sem_scores.get(idx, 0.0)), 4)
            base["bm25_score"] = round(float(bm25_scores.get(idx, 0.0)), 4)
            base["clause_match"] = idx in clause_matches
            base["linked_via"] = linked_via_map.get(idx)
            base["match_reasons"] = reasons_map.get(idx, [])
            results.append(base)

        return results
