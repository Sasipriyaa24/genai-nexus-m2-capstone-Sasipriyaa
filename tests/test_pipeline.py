from types import SimpleNamespace

from google.genai import errors

from helpdesk import pipeline
from helpdesk.generator import GeneratedAnswerModel


class _FakeRetriever:
    def __init__(self, hits=None, error=None):
        self._hits = hits if hits is not None else []
        self._error = error
        self.calls = []

    def retrieve(self, question: str, top_k: int = 6):
        self.calls.append((question, top_k))
        if self._error is not None:
            raise self._error
        return list(self._hits)


def _stub_client(answer: str, sources: list[dict], dont_know: bool = False):
    def _generate_content(**_kwargs):
        return SimpleNamespace(
            parsed=GeneratedAnswerModel(answer=answer, sources=sources, dont_know=dont_know)
        )

    return SimpleNamespace(models=SimpleNamespace(generate_content=_generate_content))


def test_index_is_reused_across_multiple_ask_calls(monkeypatch):
    pipeline.reset_pipeline_cache()
    build_calls = []

    fake_hits = [
        {
            "chunk_id": "c1",
            "document": "nfit_academic_regulations_r2024.pdf",
            "doc": "nfit_academic_regulations_r2024.pdf",
            "page": 3,
            "document_date": "2024-05-14",
            "clause": "11.1-11.2",
            "clauses": ["11.1", "11.2"],
            "replaces_clauses": [],
            "semantic_score": 0.72,
            "bm25_score": 9.0,
            "text": "11.1 To be awarded the B.Tech degree, a student must earn at least 160 credits.",
        }
    ]
    fake_retriever = _FakeRetriever(hits=fake_hits)

    def _fake_build(documents_dir):
        build_calls.append(documents_dir)
        return fake_retriever

    monkeypatch.setattr(pipeline, "build_index", _fake_build)
    client = _stub_client(
        "At least 160 credits.",
        [{"doc": "nfit_academic_regulations_r2024.pdf", "page": 3}],
    )

    first = pipeline.ask("How many credits do I need for my B.Tech degree?", client=client)
    second = pipeline.ask("How many credits are required for the B.Tech degree?", client=client)

    assert len(build_calls) == 1
    assert first["dont_know"] is False
    assert second["dont_know"] is False
    assert first["sources"] == [{"doc": "nfit_academic_regulations_r2024.pdf", "page": 3}]
    pipeline.reset_pipeline_cache()


def test_empty_and_invalid_inputs_abstain_cleanly():
    for bad in ("", "   ", "???", None, 42):
        res = pipeline.ask(bad)  # type: ignore[arg-type]
        assert set(res.keys()) == {"answer", "sources", "dont_know"}
        assert res == {"answer": "I don't know.", "sources": [], "dont_know": True}


def test_retrieval_failures_and_empty_hits_handled_without_crashing():
    broken = _FakeRetriever(error=RuntimeError("FAISS failure"))
    res_err = pipeline.ask("What is the minimum attendance?", retriever=broken)
    assert res_err == {"answer": "I don't know.", "sources": [], "dont_know": True}

    empty = _FakeRetriever(hits=[])
    res_empty = pipeline.ask("What is the minimum attendance?", retriever=empty)
    assert res_empty == {"answer": "I don't know.", "sources": [], "dont_know": True}


def test_api_errors_inside_ask_abstain_gracefully():
    hits = [
        {
            "chunk_id": "c1",
            "document": "nfit_academic_regulations_r2024.pdf",
            "doc": "nfit_academic_regulations_r2024.pdf",
            "page": 1,
            "document_date": "2024-05-14",
            "clause": "4.3",
            "clauses": ["4.3"],
            "replaces_clauses": [],
            "semantic_score": 0.70,
            "bm25_score": 8.0,
            "text": "4.3 To pass a theory course, a student needs at least 24 out of 60 in ESE.",
        }
    ]
    retriever = _FakeRetriever(hits=hits)

    def _raise_api_error(**_kwargs):
        raise errors.APIError(500, {"error": {"message": "Internal error"}})

    failing_client = SimpleNamespace(models=SimpleNamespace(generate_content=_raise_api_error))
    res = pipeline.ask("What does clause 4.3 say?", client=failing_client, retriever=retriever)
    assert set(res.keys()) == {"answer", "sources", "dont_know"}
    assert res["dont_know"] is True
    assert res["sources"] == []
