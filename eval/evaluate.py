"""Run the official sample set and invoke the supplied scorer.

Run from the repository root: python eval/evaluate.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    results = ROOT / "results.json"
    subprocess.run(
        [sys.executable, str(ROOT / "run_questions.py"),
         str(ROOT / "data/questions/sample_questions.json"), str(results)],
        cwd=ROOT, check=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "data/score.py"),
         str(ROOT / "data/questions/sample_questions.json"), str(results)],
        cwd=ROOT, check=True,
    )


if __name__ == "__main__":
    main()
