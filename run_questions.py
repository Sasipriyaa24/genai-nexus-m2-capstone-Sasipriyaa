"""Run a question JSON file and write results in the data-pack contract."""

import argparse
import json
from pathlib import Path
from helpdesk.pipeline import ask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("questions")
    parser.add_argument("results")
    args = parser.parse_args()

    questions_path = Path(args.questions)
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    results = []
    for item in questions:
        response = ask(item["question"])
        results.append({
            "id": item["id"],
            "question": item["question"],
            "answer": response["answer"],
            "sources": response["sources"],
            "dont_know": response["dont_know"],
        })

    Path(args.results).write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
