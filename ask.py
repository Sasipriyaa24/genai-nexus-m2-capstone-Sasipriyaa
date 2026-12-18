"""Ask one question from the terminal."""

import argparse
import json
import sys

from helpdesk.pipeline import ask


def main() -> int:
    parser = argparse.ArgumentParser(description="NFIT Campus Student Help Desk")
    parser.add_argument("question", help="Student question")
    args = parser.parse_args()

    try:
        result = ask(args.question)
    except Exception:
        result = {"answer": "I don't know.", "sources": [], "dont_know": True}

    payload = {
        "answer": str(result.get("answer", "I don't know.")),
        "sources": list(result.get("sources") or []),
        "dont_know": bool(result.get("dont_know", False)),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
