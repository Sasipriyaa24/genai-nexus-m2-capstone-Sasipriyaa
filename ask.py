"""Ask one question from the terminal."""

import argparse
import json
from helpdesk.pipeline import ask


def main() -> None:
    parser = argparse.ArgumentParser(description="NFIT Campus Student Help Desk")
    parser.add_argument("question", help="Student question")
    args = parser.parse_args()
    result = ask(args.question)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
