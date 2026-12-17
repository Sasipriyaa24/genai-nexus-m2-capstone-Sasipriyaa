"""Main application pipeline. All questions must pass through ask()."""

from typing import Any

# TODO: Load/index documents efficiently (avoid rebuilding embeddings for
# every question), retrieve evidence, validate sufficiency, and generate.
def ask(question: str) -> dict[str, Any]:
    """Return exactly answer, sources, dont_know."""
    raise NotImplementedError("Implement the end-to-end RAG pipeline.")
