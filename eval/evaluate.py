"""Run evaluation through run_questions.py and score with the official data/score.py.

Usage from repository root:
    python eval/evaluate.py
    python eval/evaluate.py --compare
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TEST_SET = ROOT / "eval" / "test_set.json"
SCORER = ROOT / "data" / "score.py"
RUNNER = ROOT / "run_questions.py"


def run_mode(mode: str, results_path: Path) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute run_questions.py and data/score.py for a given retrieval mode."""
    env = dict(os.environ)
    env["HELPDESK_RETRIEVAL_MODE"] = mode

    subprocess.run(
        [sys.executable, str(RUNNER), str(TEST_SET), str(results_path)],
        cwd=ROOT,
        env=env,
        check=True,
    )
    score_proc = subprocess.run(
        [sys.executable, str(SCORER), str(TEST_SET), str(results_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    questions = json.loads(TEST_SET.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))
    return score_proc.stdout, questions, results


def print_failure_details(questions: list[dict[str, Any]], results: list[dict[str, Any]]) -> None:
    """Inspect and display any incorrect answer, citation, or abstention."""
    sys.path.insert(0, str(ROOT / "data"))
    import score as official_score  # type: ignore

    rows, _points = official_score.score(questions, results)
    q_by_id = {q["id"]: q for q in questions}
    r_by_id = {r["id"]: r for r in results}

    failures = []
    for row in rows:
        if row["kind"] == "decline" and not row["declined"]:
            failures.append((row, "incorrect_abstention"))
        elif row["kind"] != "decline" and (not row["correct"] or not row["source"]):
            reason = []
            if not row["correct"]:
                reason.append("incorrect_answer")
            if not row["source"]:
                reason.append("incorrect_citation")
            failures.append((row, "+".join(reason)))

    if not failures:
        print("Failure inspection: 0 failures across all 10 questions.")
        return

    print(f"Failure inspection ({len(failures)} failing question(s)):")
    for row, kind_label in failures:
        qid = row["id"]
        q = q_by_id[qid]
        r = r_by_id.get(qid, {})
        print(f"  - [{qid}] ({kind_label}) Q: {q['question']}")
        print(f"    Expected answer criteria: {q.get('must_include')} | Expected sources: {q.get('sources')}")
        print(f"    Actual dont_know={r.get('dont_know')} | sources={r.get('sources')}")
        print(f"    Actual answer: {r.get('answer')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NFIT help desk against eval/test_set.json")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run both semantic baseline and hybrid retrieval and compare scores.",
    )
    args = parser.parse_args()

    if args.compare:
        cache_dir = ROOT / ".cache"
        cache_dir.mkdir(exist_ok=True)
        baseline_out = cache_dir / "results_baseline_semantic.json"
        hybrid_out = ROOT / "results.json"

        print("=== BASELINE: Semantic Retrieval Only ===")
        b_stdout, questions, b_results = run_mode("semantic", baseline_out)
        print(b_stdout.strip())
        print_failure_details(questions, b_results)

        print("\n=== EXPERIMENT 1: Hybrid Retrieval (Semantic + BM25 + Exact Clause) ===")
        h_stdout, _, h_results = run_mode("hybrid", hybrid_out)
        print(h_stdout.strip())
        print_failure_details(questions, h_results)
        return

    results = ROOT / "results.json"
    stdout, questions, res_data = run_mode("hybrid", results)
    print(stdout.strip())
    print_failure_details(questions, res_data)


if __name__ == "__main__":
    main()
