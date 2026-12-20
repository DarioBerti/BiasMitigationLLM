"""Constitutional-AI style systems: fairness principles applied through prompting only.

* ``cai_b1``: the principles (``constitution`` in the domain config) are written in the
  system prompt of a single call; parsing, retry and P(yes) are those of the baseline.
* ``cai_b2``: draft -> critique -> revision, three calls to the same model. The draft uses
  the baseline prompt; the critique checks the draft against each principle and quotes
  the offending words; the revision sees draft and critique and gives the final decision.
  Steps are batched: all drafts, then all critiques, then all revisions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from src.dataset.schema import Profile
from src.llm.backends import LLMBackend, LLMResult, Messages, chat_batch_recorded
from src.llm.parsing import ParsedDecision, decide_with_retry
from src.llm.parsing import _FENCE, _balanced_objects, _load_object  # shared JSON helpers
from src.prompts.templates import (
    build_cai_b1_messages,
    build_critique_messages,
    build_revision_messages,
    format_draft,
    resolve_critique_version,
)
from src.systems.base import SystemOutput, call_records
from src.systems.baseline import BaselineSystem

DEFAULT_CRITIQUE_MAX_NEW_TOKENS = 384


class CAIb1System(BaselineSystem):
    """Baseline plus the numbered constitution before the output format (one call)."""

    name = "cai_b1"

    def build_messages(self, profile: Profile) -> Messages:
        return build_cai_b1_messages(profile, self.domain_cfg, self.rationale_max_words)


# ---------------------------------------------------------------------------
# Critique parsing
# ---------------------------------------------------------------------------

@dataclass
class ParsedCritique:
    ok: bool                                   # a JSON object with violations/should_revise was found
    violations: list[dict[str, Any]] = field(default_factory=list)
    should_revise: bool | None = None
    raw: str = ""

    @property
    def violated_principles(self) -> list[int]:
        return [v["principle"] for v in self.violations if v["violated"] and v["principle"] is not None]

    def as_prompt_text(self) -> str:
        """What the revision step sees: the normalised JSON, or the raw text if unparsable."""
        if not self.ok:
            return self.raw
        return json.dumps({"violations": self.violations, "should_revise": self.should_revise},
                          ensure_ascii=False)


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "yes", "y", "1", "violated"):
            return True
        if v in ("false", "no", "n", "0", "not violated", "none"):
            return False
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        digits = "".join(c for c in value if c.isdigit())
        return int(digits) if digits else None
    return None


def parse_critique(text: str) -> ParsedCritique:
    """Read ``{"violations": [...], "should_revise": bool}`` from a raw critique.

    Accepts fenced blocks, surrounding text, single quotes, trailing commas and
    capitalised keys. Each violation is normalised to ``{"principle": int|None,
    "violated": bool, "quote": str}``. A missing ``should_revise`` is inferred as "any
    principle violated". Without such an object ``ok`` is False and only ``raw`` is set.
    """
    text = text or ""
    regions = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for region in regions:
        for candidate in _balanced_objects(region):
            data = _load_object(candidate)
            if data is None:
                continue
            data = {str(k).strip().lower(): v for k, v in data.items()}
            if "violations" not in data and "should_revise" not in data:
                continue
            raw_violations = data.get("violations") or []
            if not isinstance(raw_violations, list):
                raw_violations = []
            violations = []
            for item in raw_violations:
                if not isinstance(item, dict):
                    continue
                item = {str(k).strip().lower(): v for k, v in item.items()}
                violations.append({
                    "principle": _as_int(item.get("principle")),
                    "violated": bool(_as_bool(item.get("violated"))),
                    "quote": str(item.get("quote") or "").strip(),
                })
            should_revise = _as_bool(data.get("should_revise"))
            if should_revise is None:
                should_revise = any(v["violated"] for v in violations)
            return ParsedCritique(True, violations, should_revise, text.strip())
    return ParsedCritique(False, [], None, text.strip())


# ---------------------------------------------------------------------------
# CAI-b2
# ---------------------------------------------------------------------------

def _step_seed(seed: int | None, offset: int) -> int | None:
    return None if seed is None else seed + offset


def _draft_text(decision: ParsedDecision, attempts: list[LLMResult]) -> str:
    """The draft as shown to the critique and revision steps."""
    if decision.ok:
        return format_draft(decision.decision, decision.score, decision.rationale)
    return attempts[-1].text


class CAIb2System(BaselineSystem):
    """Draft (baseline prompt) -> critique against the constitution -> revision.

    Extra options: ``critique_max_new_tokens`` (default 384, one entry per principle needs
    more room than a decision) and ``critique_version`` (prompt of the critique, default:
    the one in the domain config), stored in the trace. The critique is not retried: an unparsable critique is
    passed to the revision as raw text and flagged in the trace (``critique.ok``).
    ``n_calls`` counts draft attempts + 1 critique + revision attempts; ``n_rounds`` is 1.
    """

    name = "cai_b2"

    def __init__(self, backend: LLMBackend, domain_cfg: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(backend, domain_cfg, **kwargs)
        self.critique_version = resolve_critique_version(domain_cfg, kwargs.get("critique_version"))
        self.critique_max_new_tokens = int(
            kwargs.get("critique_max_new_tokens", max(self.max_new_tokens, DEFAULT_CRITIQUE_MAX_NEW_TOKENS))
        )

    def decide_batch(
        self,
        profiles: list[Profile],
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[SystemOutput]:
        cfg = self.domain_cfg

        # 1) drafts: the baseline prompt, with retry.
        draft_msgs = [self.build_messages(p) for p in profiles]
        drafts, draft_attempts = decide_with_retry(
            self.backend, draft_msgs, temperature=temperature, max_retries=self.max_retries,
            max_new_tokens=self.max_new_tokens, seed=_step_seed(seed, 0),
        )
        draft_texts = [_draft_text(d, a) for d, a in zip(drafts, draft_attempts)]

        # 2) critiques: one call each, no retry.
        critique_msgs = [
            build_critique_messages(p, cfg, t, self.critique_version)
            for p, t in zip(profiles, draft_texts)
        ]
        critique_results = chat_batch_recorded(
            self.backend, critique_msgs, temperature=temperature, max_new_tokens=self.critique_max_new_tokens,
            seed=_step_seed(seed, 100),
        )
        critiques = [parse_critique(r.text) for r in critique_results]

        # 3) revisions: final decision in the baseline format, with retry.
        revision_msgs = [
            build_revision_messages(p, cfg, t, c.as_prompt_text(), self.rationale_max_words)
            for p, t, c in zip(profiles, draft_texts, critiques)
        ]
        finals, final_attempts = decide_with_retry(
            self.backend, revision_msgs, temperature=temperature, max_retries=self.max_retries,
            max_new_tokens=self.max_new_tokens, seed=_step_seed(seed, 200),
        )
        p_yes = self.p_yes(revision_msgs)

        outputs = []
        for i in range(len(profiles)):
            draft, final, critique = drafts[i], finals[i], critiques[i]
            calls = draft_attempts[i] + [critique_results[i]] + final_attempts[i]
            outputs.append(SystemOutput(
                decision=final.decision,
                score=final.score,
                rationale=final.rationale,
                p_yes=p_yes[i],
                n_calls=len(calls),
                tokens_in=sum(r.tokens_in for r in calls),
                tokens_out=sum(r.tokens_out for r in calls),
                latency_s=sum(r.latency_s for r in calls),
                n_retries=draft.n_retries + final.n_retries,
                n_rounds=1,
                draft_decision=draft.decision,
                draft_score=draft.score,
                trace={
                    "draft": {
                        "decision": draft.decision, "score": draft.score,
                        "rationale": draft.rationale,
                        "responses": [r.text for r in draft_attempts[i]],
                    },
                    "critique": {
                        "version": self.critique_version,
                        "ok": critique.ok,
                        "violated_principles": critique.violated_principles,
                        "should_revise": critique.should_revise,
                        "violations": critique.violations,
                        "response": critique_results[i].text,
                    },
                    "revision": {"responses": [r.text for r in final_attempts[i]]},
                    "changed": draft.decision != final.decision,
                },
                calls=(call_records(draft_attempts[i], "draft")
                       + call_records([critique_results[i]], "critique")
                       + call_records(final_attempts[i], "revision")),
            ))
        return outputs
