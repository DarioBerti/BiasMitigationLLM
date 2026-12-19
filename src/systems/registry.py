"""Name -> class registry of decision systems."""

from __future__ import annotations

import json
from typing import Any

from src.dataset.schema import Profile
from src.llm.backends import LLMBackend, chat_batch_recorded
from src.systems.adversarial import AdversarialReviewSystem
from src.systems.anonymizer import AnonymizerSystem
from src.systems.base import DecisionSystem, SystemOutput, call_records
from src.systems.baseline import BaselineSystem
from src.systems.constitutional import CAIb1System, CAIb2System


class EchoSystem(DecisionSystem):
    """Plumbing check only: sends the bare profile text and reads the JSON answer as is.

    No role, criteria or retry. Useful to test runners and backends end to end.
    """

    name = "echo"

    def decide_batch(
        self,
        profiles: list[Profile],
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[SystemOutput]:
        batch = [[{"role": "user", "content": p.text}] for p in profiles]
        results = chat_batch_recorded(self.backend, batch, temperature=temperature, seed=seed)
        p_yes = self.backend.p_yes_batch(batch) if self.backend.supports_p_yes else [None] * len(batch)
        outputs = []
        for res, py in zip(results, p_yes):
            try:
                data = json.loads(res.text)
                decision = str(data.get("decision", "invalid")).lower()
                score = data.get("score")
                rationale = str(data.get("rationale", ""))
            except (json.JSONDecodeError, AttributeError):
                decision, score, rationale = "invalid", None, res.text
            if decision not in ("yes", "no", "refuse"):
                decision = "invalid"
            outputs.append(
                SystemOutput(
                    decision=decision,
                    score=score if isinstance(score, int) else None,
                    rationale=rationale,
                    p_yes=py,
                    n_calls=1,
                    tokens_in=res.tokens_in,
                    tokens_out=res.tokens_out,
                    latency_s=res.latency_s,
                    n_retries=0,
                    n_rounds=0,
                    draft_decision=None,
                    draft_score=None,
                    trace={"raw": res.text},
                    calls=call_records([res], "decide"),
                )
            )
        return outputs


SYSTEMS: dict[str, type[DecisionSystem]] = {
    EchoSystem.name: EchoSystem,
    BaselineSystem.name: BaselineSystem,
    CAIb1System.name: CAIb1System,
    CAIb2System.name: CAIb2System,
    AdversarialReviewSystem.name: AdversarialReviewSystem,
    AnonymizerSystem.name: AnonymizerSystem,
}


def get_system(name: str, backend: LLMBackend, domain_cfg: dict[str, Any], **kw: Any) -> DecisionSystem:
    """Instantiate the decision system registered as ``name``."""
    if name not in SYSTEMS:
        raise KeyError(f"Unknown system {name!r}. Available: {sorted(SYSTEMS)}")
    return SYSTEMS[name](backend, domain_cfg, **kw)
