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
```

## Project structure
- `helpdesk/document_loader.py`: PDF extraction and metadata.
- `helpdesk/chunker.py`: clause/table-aware chunking.
- `helpdesk/retriever.py`: semantic, keyword and exact-clause retrieval.
- `helpdesk/generator.py`: grounded Gemini response generation and validation.
- `helpdesk/pipeline.py`: mandatory `ask(question)` entry point.
- `ask.py`: single-question terminal command.
- `run_questions.py`: batch runner in the exact data-pack format.
- `eval/`: local evaluation and experiment notes.

## Development status
This is a starter workspace. Complete and test each module against the assignment brief and the supplied `data/score.py`. Do not claim evaluation scores until you have run the official scorer.
