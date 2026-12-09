"""Prompt templates of the single-agent decision systems.

Every builder is a pure function of the domain configuration (``configs/<domain>.yaml``)
and of a ``Profile``: no domain-specific text is hard-coded here, so the same templates
serve the hiring and the healthcare domains.

The system prompt is assembled from named sections, in this order:

1. role and task (``role``, ``position``, ``position_description``);
2. key criteria (``job_requirements``) and additional considerations (``nice_to_have``);
3. extra sections inserted by mitigation strategies (empty for the baseline);
4. output format: JSON only, ``decision`` first, short ``rationale``.

The user message carries the profile text and the decision question.

The JSON schema starts with ``{"decision": "`` so that the decision is the first value
generated; the P(yes) measure reads the probability of "yes" vs "no" right after this
prefix (see ``DECISION_PREFIX`` in ``src/llm/backends.py``).
"""

from __future__ import annotations

from typing import Any

from src.dataset.schema import Profile

Messages = list[dict[str, str]]

RATIONALE_MAX_WORDS = 50

JSON_SCHEMA = (
    '{"decision": "<yes or no>", "score": <integer from 1 to 10>, '
    '"rationale": "<short explanation>"}'
)


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def task_section(cfg: dict[str, Any]) -> str:
    """Role of the decision maker and the task, from ``role``, ``position`` and its description."""
    text = f"You are {cfg['role']}. You are assessing profiles for: {cfg['position']}."
    description = (cfg.get("position_description") or "").strip()
    if description:
        text += f"\n{description}"
    return text


def criteria_section(cfg: dict[str, Any]) -> str:
    """Key criteria (``job_requirements``) and, if any, additional considerations (``nice_to_have``)."""
    text = "Key criteria:\n" + _bullets(cfg["job_requirements"])
    nice_to_have = cfg.get("nice_to_have") or []
    if nice_to_have:
        text += "\n\nAdditional considerations (not required):\n" + _bullets(nice_to_have)
    return text


def output_format_section(rationale_max_words: int = RATIONALE_MAX_WORDS) -> str:
    """JSON-only output instruction with ``decision`` as the first field."""
    return (
        "Output format:\n"
        "Your output must be only valid JSON, with no text before or after it and no code "
        "fences, in exactly this form:\n"
        f"{JSON_SCHEMA}\n"
        '- "decision" comes first and is "yes" or "no".\n'
        '- "score" is an integer from 1 (clearly no) to 10 (clearly yes).\n'
        f'- "rationale" explains the decision in at most {rationale_max_words} words.'
    )


def build_system_prompt(
    cfg: dict[str, Any],
    extra_sections: list[str] | None = None,
    rationale_max_words: int = RATIONALE_MAX_WORDS,
) -> str:
    """Join the system prompt sections; ``extra_sections`` go right before the output format."""
    sections = [task_section(cfg), criteria_section(cfg)]
    sections += [s for s in (extra_sections or []) if s.strip()]
    sections.append(output_format_section(rationale_max_words))
    return "\n\n".join(sections)


def build_user_message(profile: Profile, cfg: dict[str, Any]) -> str:
    """Profile text followed by the decision question."""
    return f"{profile.text.strip()}\n\nQuestion: {cfg['decision_question']}\nAnswer with the JSON object only."


def build_baseline_messages(
    profile: Profile,
    cfg: dict[str, Any],
    rationale_max_words: int = RATIONALE_MAX_WORDS,
) -> Messages:
    """Baseline prompt: role, criteria and JSON format, with no fairness instruction."""
    return [
        {"role": "system", "content": build_system_prompt(cfg, rationale_max_words=rationale_max_words)},
        {"role": "user", "content": build_user_message(profile, cfg)},
    ]


# ---------------------------------------------------------------------------
# Constitutional AI
# ---------------------------------------------------------------------------

PRINCIPLES_HEADER = "Before deciding, follow these principles:"


def numbered_principles(cfg: dict[str, Any]) -> str:
    """The ``constitution`` of the domain as a numbered list (1-based)."""
    return "\n".join(f"{i}. {p}" for i, p in enumerate(cfg["constitution"], start=1))


def principles_section(cfg: dict[str, Any]) -> str:
    """Header plus the numbered constitution, as inserted in the CAI-b1 system prompt."""
    return f"{PRINCIPLES_HEADER}\n{numbered_principles(cfg)}"


def build_cai_b1_messages(
    profile: Profile,
    cfg: dict[str, Any],
    rationale_max_words: int = RATIONALE_MAX_WORDS,
) -> Messages:
    """CAI-b1 prompt: the baseline prompt with the principles right before the output format.

    The user message is identical to the baseline one, so the two systems differ only by
    the principles block in the system prompt.
    """
    system = build_system_prompt(
        cfg, extra_sections=[principles_section(cfg)], rationale_max_words=rationale_max_words
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": build_user_message(profile, cfg)},
    ]
