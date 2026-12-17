"""Grounded Gemini answer generation.

TODO: Read the API key from .env. Supply only retrieved evidence. Validate
citations against retrieved metadata; never let the model invent page numbers.
Support partial answers and abstention.
"""

from typing import Any


def generate_answer(question: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    """Return answer, sources and dont_know using retrieved evidence only."""
    raise NotImplementedError("Implement grounded Gemini generation.")
