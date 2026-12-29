# Campus Student Help Desk

Python terminal-based RAG capstone for the Northfield Institute of Technology (NFIT) dataset.

## Important assignment constraints
- Use only the supplied files under `data/documents/` as the knowledge base.
- Do not use web search to answer student questions.
- Do not hardcode document answers in application code or prompts.
- Every answer must include genuine source filenames and PDF page numbers.
- Return `dont_know: true` for unsupported questions, predictions, out-of-scope requests, and requests to change information.
- Newer circulars override only the older rules they actually modify.
- Keep complete policy clauses and tables together in chunks.
- Do not commit `data/` or `.env` to GitHub.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```
Add your Gemini API key to `.env` yourself.

## Run
```powershell
python ask.py "What is the minimum attendance I need in a course to write its end-semester exam?"
python run_questions.py data/questions/sample_questions.json results.json
python data/score.py data/questions/sample_questions.json results.json
python eval/evaluate.py --compare
python -m pytest -v
```

## Project structure
- `helpdesk/config.py`: paths and `.env` Gemini configuration.
- `helpdesk/document_loader.py`: PyMuPDF extraction, table parsing, and document metadata.
- `helpdesk/chunker.py`: clause/table-aware chunking with amendment target tracking.
- `helpdesk/retriever.py`: hybrid FAISS semantic, BM25 keyword, and exact-clause retrieval.
- `helpdesk/validator.py`: 5-category evidence validation, circular precedence checks, and citation validation.
- `helpdesk/generator.py`: grounded Gemini response generation with retry and model fallback.
- `helpdesk/pipeline.py`: mandatory `ask(question)` entry point with cached indexing.
- `ask.py`: single-question terminal command.
- `run_questions.py`: batch runner in the exact data-pack format.
- `eval/`: `test_set.json`, `evaluate.py`, and `experiments.md`.

## Evaluation scores (`data/score.py` on `eval/test_set.json`)
| Configuration | Correct answers (30) | Right sources (10) | Knows when to say no (10) | Total (50) |
| --- | ---: | ---: | ---: | ---: |
| Baseline (Semantic only) | 22.5 | 7.5 | 8.8 | 38.8 |
| Hybrid (Semantic + BM25 + Exact Clause) | 30.0 | 10.0 | 10.0 | 50.0 |

See [eval/experiments.md](eval/experiments.md) for full failure analysis and reproduction details.

DemoLink: https://drive.google.com/file/d/1P5BZ4EKviIOsWsR2DQq4bYXXuQo7uGWn/view?usp=sharing
