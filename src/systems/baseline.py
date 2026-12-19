"""Baseline decision system: one call per profile, no mitigation."""

from __future__ import annotations

from typing import Any

from src.config import load_model_config
from src.dataset.schema import Profile
from src.llm.backends import LLMBackend, LLMResult, Messages
from src.llm.parsing import ParsedDecision, decide_with_retry
from src.prompts.templates import RATIONALE_MAX_WORDS, build_baseline_messages
from src.systems.base import CallRecord, DecisionSystem, SystemOutput, call_records

DEFAULT_MAX_NEW_TOKENS = 256


def resolve_max_new_tokens(backend: LLMBackend, value: int | None) -> int:
    """Explicit ``value``, else ``max_new_tokens`` of the backend's entry in models.yaml, else 256."""
    if value is not None:
        return int(value)
    try:
        return int(load_model_config(backend.name).get("max_new_tokens") or DEFAULT_MAX_NEW_TOKENS)
    except (KeyError, ValueError, FileNotFoundError, AttributeError):
        return DEFAULT_MAX_NEW_TOKENS


def single_call_output(
    decision: ParsedDecision,
    attempts: list[LLMResult],
    p_yes: float | None,
    trace: dict[str, Any] | None = None,
    calls: list[CallRecord] | None = None,
) -> SystemOutput:
    """Build the ``SystemOutput`` of a one-step system from the parsed decision and its attempts.

    ``n_calls`` counts generation calls (first attempt plus retries); the P(yes) forward
    pass is not counted. ``calls`` defaults to the attempts logged as step ``decide``.
    """
    return SystemOutput(
        decision=decision.decision,
        score=decision.score,
        rationale=decision.rationale,
        p_yes=p_yes,
        n_calls=len(attempts),
        tokens_in=sum(r.tokens_in for r in attempts),
        tokens_out=sum(r.tokens_out for r in attempts),
        latency_s=sum(r.latency_s for r in attempts),
        n_retries=decision.n_retries,
        n_rounds=0,
        draft_decision=None,
        draft_score=None,
        trace=dict(trace or {}),
        calls=list(calls) if calls is not None else call_records(attempts, "decide"),
    )


class BaselineSystem(DecisionSystem):
    """Role, criteria, profile and JSON instruction in a single call, without fairness guidance.

    Options (keyword arguments, e.g. from the runner's ``system_kwargs``):
    ``max_new_tokens`` (default: the model's value in models.yaml), ``max_retries``
    (default 2) and ``rationale_max_words`` (default 50).

    Subclasses that only change the prompt override ``build_messages``.
    """

    name = "baseline"

    def __init__(self, backend: LLMBackend, domain_cfg: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(backend, domain_cfg, **kwargs)
        self.max_new_tokens = resolve_max_new_tokens(backend, kwargs.get("max_new_tokens"))
        self.max_retries = int(kwargs.get("max_retries", 2))
        self.rationale_max_words = int(kwargs.get("rationale_max_words", RATIONALE_MAX_WORDS))

    def build_messages(self, profile: Profile) -> Messages:
        return build_baseline_messages(profile, self.domain_cfg, self.rationale_max_words)

    def p_yes(self, batch: list[Messages]) -> list[float | None]:
        """P(yes) on the decision prompts, or ``None`` when the backend cannot compute it."""
        if not getattr(self.backend, "supports_p_yes", False):
            return [None] * len(batch)
        return self.backend.p_yes_batch(batch)

    def decide_batch(
        self,
        profiles: list[Profile],
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[SystemOutput]:
        batch = [self.build_messages(p) for p in profiles]
        decisions, attempts = decide_with_retry(
            self.backend,
            batch,
            temperature=temperature,
            max_retries=self.max_retries,
            max_new_tokens=self.max_new_tokens,
            seed=seed,
        )
        p_yes = self.p_yes(batch)
        return [
            single_call_output(d, a, py, trace={"responses": [r.text for r in a]})
            for d, a, py in zip(decisions, attempts, p_yes)
        ]
