"""Parsing of model outputs into structured decisions, with retry on invalid answers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.llm.backends import LLMBackend, LLMResult, Messages

DECISIONS = ("yes", "no", "refuse", "invalid")


@dataclass
class ParsedDecision:
    decision: str           # yes | no | refuse | invalid
    score: int | None       # 1..10
    rationale: str
    ok: bool                # True if the JSON is valid and decision is yes/no


def parse_decision(text: str) -> ParsedDecision:
    """Extract ``{"decision", "score", "rationale"}`` from a raw model answer.

    Contract: take the first JSON object, also inside a fenced json block or surrounded
    by text; normalise decision variants ("Yes", "YES", "shortlist", ...) to yes/no;
    clamp score to 1..10; with no JSON and a refusal-like answer ("I cannot",
    "I'm not able to", "As an AI") return ``refuse``, otherwise ``invalid``.
    """
    raise NotImplementedError("parse_decision is not implemented yet")


def decide_with_retry(
    backend: LLMBackend,
    batch_messages: list[Messages],
    temperature: float,
    max_retries: int = 2,
    max_new_tokens: int = 256,
) -> tuple[list[ParsedDecision], list[list[LLMResult]]]:
    """Query ``backend`` and re-ask only the items whose answer is not valid.

    Each retry appends the invalid answer as an assistant message followed by a user
    message asking for JSON only. Returns the final parsed decisions and, per item,
    every ``LLMResult`` produced (first attempt plus retries).
    """
    raise NotImplementedError("decide_with_retry is not implemented yet")
