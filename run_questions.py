"""Run a question JSON file and write results in the data-pack contract."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from helpdesk.pipeline import ask


def process_questions(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Process every question entry through helpdesk.pipeline.ask without crashing."""
    results: list[dict[str, Any]] = []
    for index, item in enumerate(questions):
        if not isinstance(item, dict):
            results.append({
                "id": f"Q{index + 1:02d}",
                "question": "",
                "answer": "I don't know.",
                "sources": [],
                "dont_know": True,
            })
            continue

        qid = item.get("id", f"Q{index + 1:02d}")
        question_text = item.get("question", "")
        try:
            response = ask(question_text)
        except Exception:
            response = {"answer": "I don't know.", "sources": [], "dont_know": True}

        results.append({
            "id": qid,
            "question": question_text,
            "answer": str(response.get("answer", "I don't know.")),
            "sources": list(response.get("sources") or []),
            "dont_know": bool(response.get("dont_know", True)),
        })
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch runner for NFIT Campus Student Help Desk")
    parser.add_argument("questions", help="Path to input questions JSON file")
    parser.add_argument("results", help="Path to output results JSON file")
    args = parser.parse_args()

    questions_path = Path(args.questions)
    results_path = Path(args.results)

    try:
        raw_text = questions_path.read_text(encoding="utf-8")
        questions = json.loads(raw_text)
        if not isinstance(questions, list):
            raise ValueError("Questions file must contain a JSON list.")
    except Exception as exc:
        print(f"Error reading questions file '{questions_path}': {exc}", file=sys.stderr)
        return 1

    results = process_questions(questions)

    try:
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception as exc:
        print(f"Error writing results file '{results_path}': {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
