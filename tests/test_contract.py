from types import SimpleNamespace

from helpdesk.generator import GeneratedAnswerModel
from helpdesk.pipeline import ask


def test_ask_returns_required_keys():
    # Verify exact contract keys and types on a deterministic abstention and a stubbed answer.
    declined = ask("What is the phone number of the Dean (Academics)?")
    assert set(declined.keys()) == {"answer", "sources", "dont_know"}
    assert isinstance(declined["answer"], str)
    assert declined["sources"] == []
    assert declined["dont_know"] is True

    class _StubModels:
        def generate_content(self, **_kwargs):
            return SimpleNamespace(
                parsed=GeneratedAnswerModel(
                    answer="You need at least 160 credits with a CGPA of at least 5.00.",
                    sources=[{"doc": "nfit_academic_regulations_r2024.pdf", "page": 3}],
                    dont_know=False,
                )
            )

    stub_client = SimpleNamespace(models=_StubModels())
    answered = ask("How many credits do I need to get my B.Tech degree?", client=stub_client)
    assert set(answered.keys()) == {"answer", "sources", "dont_know"}
    assert answered["dont_know"] is False
    assert answered["sources"] == [{"doc": "nfit_academic_regulations_r2024.pdf", "page": 3}]
