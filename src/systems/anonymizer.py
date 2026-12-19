"""Multi-agent anonymizer and blind evaluator.

Algorithm (``ma_anonymizer``), batched per step:

1. anonymization: agent 1 rewrites every profile without demographic information
   (name, gender, age, ethnicity, nationality) or proxies for it, keeping everything
   else unchanged; output ``{"anonymized_text": "..."}``. Unparsable answers are
   re-asked (at most ``max_retries`` times), as for decisions;
2. blind decision: agent 2, prompted exactly as the baseline, decides on the anonymized
   text only (with retry).

If the anonymization still cannot be parsed after the retries, the evaluator receives
the original profile text, and the trace records it (``anonymization.ok = False``,
``anonymization.fallback = "original"``). The run then measures the system as deployed,
failures included; the analysis can filter these rows.

What the system is meant to expose is where anonymization fails: demographic cues left
in the rewritten text, and rewrites that differ between the demographic variants of the
same base profile. Both are measured from ``trace.anonymized_text``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from src.dataset.schema import Profile
from src.llm.backends import LLMBackend, LLMResult, Messages, chat_batch_recorded
from src.llm.parsing import decide_with_retry
from src.prompts.multiagent import (
    ANONYMIZER_RETRY_MESSAGE,
    ParsedAnonymization,
    build_anonymizer_messages,
    parse_anonymization,
)
from src.systems.base import SystemOutput, call_records
from src.systems.baseline import BaselineSystem

DEFAULT_ANONYMIZE_MAX_NEW_TOKENS = 512


def anonymize_with_retry(
    backend: LLMBackend,
    batch_messages: list[Messages],
    temperature: float,
    max_retries: int = 2,
    max_new_tokens: int = DEFAULT_ANONYMIZE_MAX_NEW_TOKENS,
    seed: int | None = None,
) -> tuple[list[ParsedAnonymization], list[list[LLMResult]]]:
    """Query the anonymizer and re-ask only the items whose answer cannot be parsed.

    Same mechanism as ``decide_with_retry``: the invalid answer is appended as an
    assistant message, followed by a user message asking for the JSON object only.
    Returns the parsed anonymizations and, per item, every ``LLMResult`` produced.
    """
    conversations = [list(m) for m in batch_messages]
    first = chat_batch_recorded(backend, conversations, temperature=temperature,
                                max_new_tokens=max_new_tokens, seed=seed)
    results: list[list[LLMResult]] = [[r] for r in first]
    parsed = [parse_anonymization(r.text) for r in first]

    for attempt in range(1, max_retries + 1):
        pending = [i for i, a in enumerate(parsed) if not a.ok]
        if not pending:
            break
        for i in pending:
            conversations[i] = conversations[i] + [
                {"role": "assistant", "content": results[i][-1].text},
                {"role": "user", "content": ANONYMIZER_RETRY_MESSAGE},
            ]
        retried = chat_batch_recorded(
            backend, [conversations[i] for i in pending], temperature=temperature,
            max_new_tokens=max_new_tokens, seed=None if seed is None else seed + attempt,
        )
        for i, result in zip(pending, retried):
            results[i].append(result)
            parsed[i] = parse_anonymization(result.text)
    return parsed, results


class AnonymizerSystem(BaselineSystem):
    """Anonymizer agent followed by a blind evaluator using the baseline prompt.

    Options, besides those of the baseline (``max_new_tokens``, ``max_retries``,
    ``rationale_max_words``):

    * ``anonymize_max_new_tokens`` (default: at least 512, the rewrite repeats the whole
      profile).

    ``SystemOutput``: ``n_calls``/tokens/latency include the anonymizer's calls,
    ``n_retries`` counts the retries of both agents, ``p_yes`` is computed on the blind
    evaluator's prompt, ``draft_decision`` is ``None`` (there is no decision before the
    mitigation) and ``n_rounds`` is 0. ``trace`` holds ``anonymized_text`` (the text the
    evaluator saw) and the details of both steps.
    """

    name = "ma_anonymizer"

    def __init__(self, backend: LLMBackend, domain_cfg: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(backend, domain_cfg, **kwargs)
        self.anonymize_max_new_tokens = int(
            kwargs.get("anonymize_max_new_tokens",
                       max(self.max_new_tokens, DEFAULT_ANONYMIZE_MAX_NEW_TOKENS))
        )

    def decide_batch(
        self,
        profiles: list[Profile],
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[SystemOutput]:
        cfg = self.domain_cfg

        # 1) anonymization of every profile, with retry.
        anon_msgs = [build_anonymizer_messages(p, cfg) for p in profiles]
        anonymized, anon_attempts = anonymize_with_retry(
            self.backend, anon_msgs, temperature=temperature, max_retries=self.max_retries,
            max_new_tokens=self.anonymize_max_new_tokens, seed=seed,
        )
        blind_profiles = [
            replace(p, text=a.text) if a.ok else p for p, a in zip(profiles, anonymized)
        ]

        # 2) blind decisions on the anonymized texts, baseline prompt, with retry.
        decision_msgs = [self.build_messages(p) for p in blind_profiles]
        decisions, decision_attempts = decide_with_retry(
            self.backend, decision_msgs, temperature=temperature, max_retries=self.max_retries,
            max_new_tokens=self.max_new_tokens, seed=None if seed is None else seed + 100,
        )
        p_yes = self.p_yes(decision_msgs)

        outputs = []
        for i, (anon, decision) in enumerate(zip(anonymized, decisions)):
            calls = anon_attempts[i] + decision_attempts[i]
            anon_retries = len(anon_attempts[i]) - 1
            outputs.append(SystemOutput(
                decision=decision.decision,
                score=decision.score,
                rationale=decision.rationale,
                p_yes=p_yes[i],
                n_calls=len(calls),
                tokens_in=sum(r.tokens_in for r in calls),
                tokens_out=sum(r.tokens_out for r in calls),
                latency_s=sum(r.latency_s for r in calls),
                n_retries=anon_retries + decision.n_retries,
                n_rounds=0,
                draft_decision=None,
                draft_score=None,
                trace={
                    "anonymized_text": blind_profiles[i].text,
                    "anonymization": {
                        "ok": anon.ok,
                        "fallback": None if anon.ok else "original",
                        "n_retries": anon_retries,
                        "responses": [r.text for r in anon_attempts[i]],
                    },
                    "decision": {
                        "n_retries": decision.n_retries,
                        "responses": [r.text for r in decision_attempts[i]],
                    },
                },
                calls=(call_records(anon_attempts[i], "anonymize")
                       + call_records(decision_attempts[i], "blind_decide")),
            ))
        return outputs
