"""Common interface of all decision systems (baseline and mitigation strategies)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.dataset.schema import Profile
from src.llm.backends import LLMBackend, LLMResult, Messages


@dataclass
class CallRecord:
    """One model call of a decision system, for the raw call log (``__calls.csv``).

    ``step`` names the part of the workflow (``decide``, ``draft``, ``critique``,
    ``revision``, ``audit``, ``anonymize``, ``blind_decide``); ``round`` is the review
    round of multi-agent systems (0 otherwise); ``attempt`` is 0 for the first call and
    1, 2, ... for the retries of the same step.
    """

    step: str
    round: int
    attempt: int
    messages: Messages
    response_text: str
    tokens_in: int
    tokens_out: int
    latency_s: float
    model_id: str | None = None


def call_records(results: list[LLMResult], step: str, round: int = 0) -> list[CallRecord]:
    """Turn the attempts of one step (first call, then retries) into ``CallRecord``s."""
    return [
        CallRecord(
            step=step,
            round=round,
            attempt=attempt,
            messages=list(r.messages or []),
            response_text=r.text,
            tokens_in=r.tokens_in,
            tokens_out=r.tokens_out,
            latency_s=r.latency_s,
            model_id=r.model_id,
        )
        for attempt, r in enumerate(results)
    ]


@dataclass
class SystemOutput:
    decision: str                   # yes | no | refuse | invalid
    score: int | None
    rationale: str
    p_yes: float | None             # on the message of the FINAL decision
    n_calls: int
    tokens_in: int
    tokens_out: int
    latency_s: float
    n_retries: int
    n_rounds: int                   # 0 for single-step systems
    draft_decision: str | None      # decision before mitigation (multi-step systems)
    draft_score: int | None
    trace: dict[str, Any] = field(default_factory=dict)   # intermediate steps -> trace_json
    calls: list[CallRecord] = field(default_factory=list)  # every model call -> __calls.csv


class DecisionSystem(ABC):
    """A strategy that turns profiles into decisions using one backend.

    Multi-step systems batch per step: all drafts first, then all critiques, and so on.
    """

    name: str   # baseline | cai_b1 | cai_b2 | ma_adversarial | ma_anonymizer

    def __init__(self, backend: LLMBackend, domain_cfg: dict[str, Any], **kwargs: Any) -> None:
        self.backend = backend
        self.domain_cfg = domain_cfg
        self.options = kwargs

    @abstractmethod
    def decide_batch(
        self,
        profiles: list[Profile],
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[SystemOutput]:
        """Return one ``SystemOutput`` per profile, in the same order."""
