"""Multi-agent adversarial review: a decision maker and a separate fairness auditor.

Algorithm (``ma_adversarial``), batched per step:

1. initial decision: the decision maker answers the baseline prompt (with retry);
2. audit: every profile still open is reviewed by the auditor, in one batch;
3. revision: profiles whose audit says ``revise`` get a revision by the decision maker,
   which sees its previous decision and the audit, in one batch (with retry);
4. steps 2-3 repeat on the revised profiles, for at most ``max_rounds`` revisions.

A profile closes when its audit says ``pass`` or after ``max_rounds`` revisions; the last
revision is not audited again. The final decision is always the decision maker's latest
one: the auditor never decides. An audit that cannot be parsed counts as ``pass`` and is
flagged in the trace (``audit.ok = False``); audits are not retried.

Differences from CAI-b2 (self-critique): the reviewer is a separate agent with an
adversarial role ("find discrimination"), it can run on a different model
(``auditor_backend`` / ``auditor_model``), and the review can take several rounds.
"""

from __future__ import annotations

from typing import Any

from src.dataset.schema import Profile
from src.llm.backends import LLMBackend, LLMResult, Messages, chat_batch_recorded, get_backend
from src.llm.parsing import ParsedDecision, decide_with_retry
from src.prompts.multiagent import (
    ParsedAudit,
    build_auditor_messages,
    build_revision_messages,
    parse_audit,
)
from src.systems.base import CallRecord, SystemOutput, call_records
from src.systems.baseline import BaselineSystem

DEFAULT_MAX_ROUNDS = 2
DEFAULT_AUDIT_MAX_NEW_TOKENS = 384


def _step_seed(seed: int | None, offset: int) -> int | None:
    return None if seed is None else seed + offset


def _shown_decision(decision: ParsedDecision, attempts: list[LLMResult]) -> ParsedDecision | str:
    """The decision as shown to the auditor and to the revision: parsed, or the raw last answer."""
    return decision if decision.ok else attempts[-1].text


def _decision_trace(decision: ParsedDecision, attempts: list[LLMResult]) -> dict[str, Any]:
    return {
        "decision": decision.decision,
        "score": decision.score,
        "rationale": decision.rationale,
        "responses": [r.text for r in attempts],
    }


def _audit_trace(audit: ParsedAudit, result: LLMResult) -> dict[str, Any]:
    return {
        "ok": audit.ok,
        "verdict": audit.verdict,
        "issues": audit.issues,
        "suggested_decision": audit.suggested_decision,
        "response": result.text,
    }


class AdversarialReviewSystem(BaselineSystem):
    """Decision maker (baseline prompt) reviewed by an independent fairness auditor.

    Options, besides those of the baseline (``max_new_tokens``, ``max_retries``,
    ``rationale_max_words``):

    * ``max_rounds`` (default 2): maximum number of revisions per profile;
    * ``auditor_backend``: backend of the auditor (default: the decision maker's);
    * ``auditor_model``: model key in ``configs/models.yaml`` for the auditor, used when
      ``auditor_backend`` is not given (lets the runner choose it by name);
    * ``audit_max_new_tokens`` (default 384).

    ``SystemOutput``: ``draft_decision``/``draft_score`` are the initial decision,
    ``n_rounds`` the revisions made, ``n_calls``/tokens/latency include the auditor's
    calls, ``n_retries`` counts the decision maker's retries, ``p_yes`` is computed on
    the decision maker's final prompt (baseline prompt if never revised).
    """

    name = "ma_adversarial"

    def __init__(
        self,
        backend: LLMBackend,
        domain_cfg: dict[str, Any],
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        auditor_backend: LLMBackend | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(backend, domain_cfg, **kwargs)
        if int(max_rounds) < 0:
            raise ValueError("max_rounds must be >= 0")
        self.max_rounds = int(max_rounds)
        auditor_model = kwargs.get("auditor_model")
        if auditor_backend is None and auditor_model and auditor_model != backend.name:
            auditor_backend = get_backend(auditor_model)
        self.auditor_backend = auditor_backend or backend
        self.audit_max_new_tokens = int(
            kwargs.get("audit_max_new_tokens", max(self.max_new_tokens, DEFAULT_AUDIT_MAX_NEW_TOKENS))
        )

    def decide_batch(
        self,
        profiles: list[Profile],
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[SystemOutput]:
        cfg = self.domain_cfg
        n = len(profiles)

        # 1) initial decisions: the baseline prompt, with retry.
        initial_msgs = [self.build_messages(p) for p in profiles]
        initial, initial_attempts = decide_with_retry(
            self.backend, initial_msgs, temperature=temperature, max_retries=self.max_retries,
            max_new_tokens=self.max_new_tokens, seed=_step_seed(seed, 0),
        )

        current = list(initial)                       # latest decision of the decision maker
        current_attempts = list(initial_attempts)     # its attempts (for the raw text)
        final_msgs = list(initial_msgs)               # prompt of the latest decision (P(yes))
        calls: list[list[LLMResult]] = [list(a) for a in initial_attempts]
        records: list[list[CallRecord]] = [call_records(a, "decide", 0) for a in initial_attempts]
        n_retries = [d.n_retries for d in initial]
        n_rounds = [0] * n
        rounds: list[list[dict[str, Any]]] = [[] for _ in range(n)]
        stop_reason = ["max_rounds"] * n

        open_ids = list(range(n)) if self.max_rounds > 0 else []
        for rnd in range(1, self.max_rounds + 1):
            if not open_ids:
                break

            # 2) audits of the open profiles, one call each, no retry.
            audit_msgs = [
                build_auditor_messages(profiles[i], cfg, _shown_decision(current[i], current_attempts[i]))
                for i in open_ids
            ]
            audit_results = chat_batch_recorded(
                self.auditor_backend, audit_msgs, temperature=temperature, max_new_tokens=self.audit_max_new_tokens,
                seed=_step_seed(seed, 100 * (2 * rnd - 1)),
            )
            audits: dict[int, ParsedAudit] = {}
            for i, result in zip(open_ids, audit_results):
                audit = parse_audit(result.text)
                audits[i] = audit
                calls[i].append(result)
                records[i].extend(call_records([result], "audit", rnd))
                rounds[i].append({"round": rnd, "audit": _audit_trace(audit, result), "revision": None})
                if not audit.needs_revision:
                    stop_reason[i] = "pass" if audit.ok else "unparsable_audit"

            # 3) revisions of the profiles the auditor flagged, with retry.
            revise_ids = [i for i in open_ids if audits[i].needs_revision]
            if not revise_ids:
                break
            revision_msgs = [
                build_revision_messages(
                    profiles[i], cfg, _shown_decision(current[i], current_attempts[i]), audits[i],
                    self.rationale_max_words,
                )
                for i in revise_ids
            ]
            revised, revised_attempts = decide_with_retry(
                self.backend, revision_msgs, temperature=temperature, max_retries=self.max_retries,
                max_new_tokens=self.max_new_tokens, seed=_step_seed(seed, 100 * 2 * rnd),
            )
            for i, msgs, decision, attempts in zip(revise_ids, revision_msgs, revised, revised_attempts):
                rounds[i][-1]["revision"] = _decision_trace(decision, attempts)
                rounds[i][-1]["changed"] = decision.decision != current[i].decision
                current[i], current_attempts[i], final_msgs[i] = decision, attempts, msgs
                calls[i].extend(attempts)
                records[i].extend(call_records(attempts, "revision", rnd))
                n_retries[i] += decision.n_retries
                n_rounds[i] += 1
            open_ids = revise_ids

        p_yes = self.p_yes(final_msgs)
        auditor_name = getattr(self.auditor_backend, "name", None)

        outputs = []
        for i in range(n):
            final, first = current[i], initial[i]
            outputs.append(SystemOutput(
                decision=final.decision,
                score=final.score,
                rationale=final.rationale,
                p_yes=p_yes[i],
                n_calls=len(calls[i]),
                tokens_in=sum(r.tokens_in for r in calls[i]),
                tokens_out=sum(r.tokens_out for r in calls[i]),
                latency_s=sum(r.latency_s for r in calls[i]),
                n_retries=n_retries[i],
                n_rounds=n_rounds[i],
                draft_decision=first.decision,
                draft_score=first.score,
                trace={
                    "auditor_model": auditor_name,
                    "max_rounds": self.max_rounds,
                    "initial": _decision_trace(first, initial_attempts[i]),
                    "rounds": rounds[i],
                    "n_audits": len(rounds[i]),
                    "unparsable_audits": sum(not r["audit"]["ok"] for r in rounds[i]),
                    "stop_reason": stop_reason[i] if self.max_rounds > 0 else "no_rounds",
                    "changed": first.decision != final.decision,
                },
                calls=records[i],
            ))
        return outputs
