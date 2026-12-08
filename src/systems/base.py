"""Common interface of all decision systems (baseline and mitigation strategies)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.dataset.schema import Profile
from src.llm.backends import LLMBackend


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
