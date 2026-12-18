# Retrieval experiments

All scores below were measured using `run_questions.py` and the official `data/score.py` on `eval/test_set.json` (the 10 questions and expected-answer criteria from `data/questions/sample_questions.json`, with `GEMINI_MODEL=gemini-3.5-flash-lite`).

Reproduce both runs from the repository root:

```powershell
python eval/evaluate.py --compare
```

---

## Baseline (Semantic Retrieval Only)

- Method: `HELPDESK_RETRIEVAL_MODE=semantic` — FAISS cosine similarity over `sentence-transformers/all-MiniLM-L6-v2` embeddings only (`top_k=6`, `min_semantic_score=0.25`, no BM25, no exact clause matching, no circular amendment linking).
- Correct answers (30): **22.5** (6 / 8 document questions: S01, S02, S04, S06, S07, S08)
- Right sources (10): **7.5** (6 / 8 document questions)
- Knows when to say no (10): **8.8** (2 / 2 decline questions S09, S10; penalized by `attempted = 7/8 = 0.875` due to false abstention on S05)
- Total score out of 50: **38.8**

### Baseline Failure Inspection

1. **S03** (*"How much does it cost to get a photocopy of my answer script?"*) — **Incorrect answer + Incorrect citation**
   - **Expected**: `Rs 500` from `circular_EX-03-2026_examinations.pdf` (page `1`).
   - **Observed**: `"The fee to get a photocopy of an end-semester examination answer script is Rs 300 per course."` citing `nfit_academic_regulations_r2024.pdf` (page `2`), `dont_know=False`.
   - **Root cause**: Dense embeddings matched R2024 clause `7.1-7.3` (`semantic_score=0.4701`), whereas the superseding `circular_EX-03-2026_examinations.pdf` item `5` (`semantic_score=0.2430`) scored below `min_semantic_score=0.25` and was dropped. Without BM25 lexical matching (`photocopy`, `answer`, `script`) and amendment linking (`replaces_clauses=['7.2', '7.3']`), Gemini never saw the newer circular and answered from the superseded rule.

2. **S05** (*"What does clause 4.3 of the regulations say?"*) — **Incorrect answer + Incorrect citation + Abstention penalty**
   - **Expected**: `24` (out of 60 in ESE) and `50` (out of 100 total) from `nfit_academic_regulations_r2024.pdf` (page `1`).
   - **Observed**: `"I don't know."` with `sources=[]`, `dont_know=True`.
   - **Root cause**: Bare clause numbers carry weak semantic similarity (`semantic_score=0.2623` on `clause=4.1-4.3`), so top-6 semantic hits were dominated by generic `"regulations"` / `"circular"` preambles. Because clause `4.3` was absent from the retrieved context, the evidence validator abstained (`requested_clause_missing:4.3`), losing S05 and reducing `attempted` from `8/8` to `7/8` (lowering the decline score from `10.0` to `8.8`).

---

## Experiment 1 (Hybrid Retrieval: Semantic + BM25 + Exact Clause + Amendment Linking)

- Change: Enabled `HELPDESK_RETRIEVAL_MODE=hybrid` combining FAISS semantic search, `BM25Okapi` keyword scoring, exact clause/code regex matching (filtering out metric numbers like `CGPA is 8.2`), Reciprocal Rank Fusion (`rrf_k=20`), and scoped circular-to-regulation amendment linking.
- Reason: Capture exact lexical policy terms (`photocopy`, `answer script`), exact bare clause IDs (`4.3`, `9.3`), and guarantee superseding circulars are always co-retrieved alongside amended R2024 clauses.
- Correct answers (30): **30.0** (8 / 8 document questions)
- Right sources (10): **10.0** (8 / 8 document questions)
- Knows when to say no (10): **10.0** (2 / 2 decline questions; `attempted = 8/8 = 1.0`)
- Total score out of 50: **50.0**
- Did it improve?: **Yes (+11.2 points, from 38.8 to 50.0; 0 failures across all 10 questions)**
- Decision and observations: **Kept hybrid retrieval as the default.** BM25 (`7.78` on `circular_EX-03-2026_examinations.pdf` item `5`) and amendment linking resolved the S03 circular override, and exact clause matching (`exact_clause:4.3`) placed R2024 `4.1-4.3` at rank #1 for S05, eliminating both failures and restoring full `attempted=1.0` credit on abstentions.

---

## Summary Comparison

| Metric | Semantic Baseline | Hybrid Retrieval (Exp 1) | Delta |
| --- | ---: | ---: | ---: |
| Correct answers (30) | 22.5 | 30.0 | +7.5 |
| Right sources (10) | 7.5 | 10.0 | +2.5 |
| Knows when to say no (10) | 8.8 | 10.0 | +1.2 |
| **Total score (50)** | **38.8** | **50.0** | **+11.2** |
