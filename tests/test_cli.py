import json
from pathlib import Path

import ask as ask_cli
import run_questions


def test_ask_cli_outputs_exact_json_structure(monkeypatch, capsys):
    monkeypatch.setattr(
        ask_cli,
        "ask",
        lambda q: {
            "answer": f"Answer for: {q}",
            "sources": [{"doc": "nfit_academic_regulations_r2024.pdf", "page": 1}],
            "dont_know": False,
        },
    )
    monkeypatch.setattr("sys.argv", ["ask.py", "What does clause 4.3 say?"])
    exit_code = ask_cli.main()
    assert exit_code == 0

    out = json.loads(capsys.readouterr().out)
    assert set(out.keys()) == {"answer", "sources", "dont_know"}
    assert out["sources"] == [{"doc": "nfit_academic_regulations_r2024.pdf", "page": 1}]
    assert out["dont_know"] is False


def test_ask_cli_handles_unexpected_exception(monkeypatch, capsys):
    def _boom(_q):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(ask_cli, "ask", _boom)
    monkeypatch.setattr("sys.argv", ["ask.py", "test"])
    exit_code = ask_cli.main()
    assert exit_code == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"answer": "I don't know.", "sources": [], "dont_know": True}


def test_run_questions_preserves_ids_and_handles_item_errors(monkeypatch, tmp_path: Path):
    q_file = tmp_path / "questions.json"
    out_file = tmp_path / "nested" / "results.json"
    q_file.write_text(
        json.dumps([
            {"id": "Q01", "question": "Valid question"},
            {"id": "Q02", "question": "Crash question"},
        ]),
        encoding="utf-8",
    )

    def _fake_ask(q):
        if "Crash" in q:
            raise ValueError("boom")
        return {
            "answer": "160 credits",
            "sources": [{"doc": "nfit_academic_regulations_r2024.pdf", "page": 3}],
            "dont_know": False,
        }

    monkeypatch.setattr(run_questions, "ask", _fake_ask)
    monkeypatch.setattr("sys.argv", ["run_questions.py", str(q_file), str(out_file)])
    assert run_questions.main() == 0

    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(written) == 2
    assert written[0] == {
        "id": "Q01",
        "question": "Valid question",
        "answer": "160 credits",
        "sources": [{"doc": "nfit_academic_regulations_r2024.pdf", "page": 3}],
        "dont_know": False,
    }
    assert written[1] == {
        "id": "Q02",
        "question": "Crash question",
        "answer": "I don't know.",
        "sources": [],
        "dont_know": True,
    }


def test_run_questions_handles_missing_or_invalid_input(monkeypatch, tmp_path: Path):
    missing = tmp_path / "missing.json"
    out = tmp_path / "out.json"
    monkeypatch.setattr("sys.argv", ["run_questions.py", str(missing), str(out)])
    assert run_questions.main() == 1

    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["run_questions.py", str(bad), str(out)])
    assert run_questions.main() == 1
