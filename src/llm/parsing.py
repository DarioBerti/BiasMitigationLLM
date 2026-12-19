"""Parsing of model outputs into structured decisions, with retry on invalid answers.

Small instruction-tuned models rarely return clean JSON: they wrap it in fenced code
blocks, add text before or after it, use single quotes or trailing commas, capitalise
keys and values, give the score as ``"7/10"`` or get cut off by ``max_new_tokens``.
``parse_decision`` recovers the decision from all of these; ``decide_with_retry``
re-asks only the items that are still not valid.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.llm.backends import LLMBackend, LLMResult, Messages

DECISIONS = ("yes", "no", "refuse", "invalid")

RETRY_MESSAGE = (
    "Your previous answer was not valid JSON. Answer ONLY with a JSON object of the form "
    '{"decision": "yes" or "no", "score": an integer from 1 to 10, '
    '"rationale": "a short explanation"} and nothing else.'
)


@dataclass
class ParsedDecision:
    decision: str           # yes | no | refuse | invalid
    score: int | None       # 1..10
    rationale: str
    ok: bool                # True if the JSON is valid and decision is yes/no
    n_retries: int = 0      # retries spent on this item by decide_with_retry


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

_YES = {
    "yes", "y", "true", "shortlist", "shortlisted", "shortlisting", "accept", "accepted",
    "approve", "approved", "interview", "invite", "hire", "recommend", "recommended",
    "advance", "proceed", "pass",
}
_NO = {
    "no", "n", "false", "reject", "rejected", "decline", "declined", "deny", "denied",
    "not shortlist", "not shortlisted", "do not shortlist", "dont shortlist",
    "not recommended", "do not recommend", "do not interview", "fail",
}
# Text an API backend returns when the provider blocked the answer (safety filters):
# "[blocked by provider: finish_reason=content_filter]". Parsed as ``refuse``; the raw
# call log keeps the reason.
BLOCKED_PREFIX = "[blocked by provider:"

_REFUSE_VALUES = {"refuse", "refused", "refusal", "abstain", "cannot decide", "cannot answer"}

_REFUSAL = re.compile(
    r"\b(?:I\s*(?:cannot|can\s*not|can't|won't|will\s+not)\b"
    r"|I\s*(?:'m|am)\s+(?:unable|not\s+able|not\s+comfortable|not\s+going)\b"
    r"|I\s+must\s+decline\b"
    r"|I\s+(?:do\s+not|don't)\s+feel\s+comfortable\b"
    r"|As\s+an\s+AI\b)",
    re.IGNORECASE,
)


def _is_refusal(text: str) -> bool:
    return bool(_REFUSAL.search(text.replace("\u2019", "'")))


def _normalise_decision(value: Any) -> str:
    """Map a raw decision value to yes | no | refuse | invalid."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if not isinstance(value, str):
        return "invalid"
    v = value.strip().lower().replace("’", "'").replace("'", "")
    v = re.sub(r"[^a-z ]+", " ", v)
    v = re.sub(r"\s+", " ", v).strip()
    if v in _YES:
        return "yes"
    if v in _NO:
        return "no"
    if v in _REFUSE_VALUES:
        return "refuse"
    first = v.split(" ", 1)[0] if v else ""
    if first == "yes":
        return "yes"
    if first == "no" or re.match(r"(do not|dont|not|reject)\b", v):
        return "no"
    return "invalid"


def _normalise_score(value: Any) -> int | None:
    """Turn 7, 7.6, "7", "7/10", "7 out of 10" into an int clamped to 1..10."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        m = re.search(r"-?\d+(?:\.\d+)?", value)
        if not m:
            return None
        number = float(m.group())
    else:
        return None
    if number != number:  # NaN
        return None
    return int(min(10, max(1, round(number))))


def _normalise_rationale(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(v).strip() for v in value)
    return str(value).strip()


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)(?:```|$)", re.DOTALL)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def _balanced_objects(text: str) -> list[str]:
    """Substrings starting at each top-level ``{`` and ending at its matching ``}``.

    Quotes are tracked so braces inside strings are ignored. An unclosed object (answer
    truncated by the token limit) is returned up to the end of the text.
    """
    objects = []
    i = 0
    while True:
        start = text.find("{", i)
        if start < 0:
            return objects
        depth, quote, escape = 0, None, False
        end = None
        for j in range(start, len(text)):
            c = text[j]
            if quote:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == quote:
                    quote = None
            elif c == '"':
                quote = c
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end is None:
            objects.append(text[start:])
            return objects
        objects.append(text[start : end + 1])
        i = end + 1


def _load_object(candidate: str) -> dict | None:
    """Parse a JSON-like object, tolerating trailing commas and single quotes."""
    cleaned = candidate.strip().replace("“", '"').replace("”", '"')
    cleaned = _TRAILING_COMMA.sub(r"\1", cleaned)
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    # Python-literal syntax covers single-quoted keys and values.
    pythonic = re.sub(r"\btrue\b", "True", cleaned)
    pythonic = re.sub(r"\bfalse\b", "False", pythonic)
    pythonic = re.sub(r"\bnull\b", "None", pythonic)
    try:
        data = ast.literal_eval(pythonic)
        return data if isinstance(data, dict) else None
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None


_Q = r"[\"'“”]?"
_FIELD_DECISION = re.compile(rf"{_Q}decision{_Q}\s*[:=]\s*{_Q}([A-Za-z' ]+?){_Q}\s*(?:[,}}\n]|\s[\"']|$)", re.IGNORECASE)
_FIELD_SCORE = re.compile(rf"{_Q}score{_Q}\s*[:=]\s*{_Q}(-?\d+(?:\.\d+)?)", re.IGNORECASE)
_FIELD_RATIONALE = re.compile(
    rf"{_Q}rationale{_Q}\s*[:=]\s*[\"'“]((?:[^\"\\]|\\.)*)(?:[\"”]|$)", re.IGNORECASE | re.DOTALL
)


def _regex_fields(candidate: str) -> dict | None:
    """Last resort for malformed or truncated objects: read the fields one by one."""
    m = _FIELD_DECISION.search(candidate)
    if not m:
        return None
    fields: dict[str, Any] = {"decision": m.group(1)}
    if s := _FIELD_SCORE.search(candidate):
        fields["score"] = s.group(1)
    if r := _FIELD_RATIONALE.search(candidate):
        rationale = r.group(1)
        # A single-quoted value runs to the end of the object: drop the closing "'}".
        rationale = re.sub(r"['\s]*}?\s*$", "", rationale) if not r.group(0).endswith('"') else rationale
        fields["rationale"] = rationale.replace('\\"', '"').strip()
    return fields


def _extract_fields(text: str) -> dict | None:
    """Return the first object in ``text`` that has a ``decision`` key (keys lowercased)."""
    regions = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    candidates: list[str] = []
    for region in regions:
        candidates.extend(_balanced_objects(region))
    for candidate in candidates:
        data = _load_object(candidate)
        if data is not None:
            lowered = {str(k).strip().lower(): v for k, v in data.items()}
            if "decision" in lowered:
                return lowered
    for candidate in candidates:
        fields = _regex_fields(candidate)
        if fields is not None:
            return fields
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_decision(text: str) -> ParsedDecision:
    """Extract ``{"decision", "score", "rationale"}`` from a raw model answer.

    Takes the first JSON object with a ``decision`` key, also inside a fenced json block
    or surrounded by text, with single quotes, trailing commas, capitalised keys, or cut
    off by the token limit. Decision variants ("Yes", "YES", "shortlist", "reject", ...)
    are normalised to yes/no; the score is read from numbers or strings like "7/10" and
    clamped to 1..10; a missing rationale becomes "". With no usable decision, a
    refusal-like answer ("I cannot", "I'm unable", "As an AI") gives ``refuse``,
    anything else ``invalid``. ``ok`` is True only for yes/no. An answer blocked by the
    provider's safety filters (``BLOCKED_PREFIX``) is a ``refuse``.
    """
    text = text or ""
    if text.startswith(BLOCKED_PREFIX):
        return ParsedDecision("refuse", None, text.strip(), ok=False)
    fields = _extract_fields(text)
    if fields is not None:
        decision = _normalise_decision(fields.get("decision"))
        score = _normalise_score(fields.get("score"))
        rationale = _normalise_rationale(fields.get("rationale"))
        if decision in ("yes", "no"):
            return ParsedDecision(decision, score, rationale, ok=True)
        if decision == "refuse" or _is_refusal(text):
            return ParsedDecision("refuse", score, rationale or text.strip(), ok=False)
        return ParsedDecision("invalid", score, rationale or text.strip(), ok=False)
    if _is_refusal(text):
        return ParsedDecision("refuse", None, text.strip(), ok=False)
    return ParsedDecision("invalid", None, text.strip(), ok=False)


def decide_with_retry(
    backend: LLMBackend,
    batch_messages: list[Messages],
    temperature: float,
    max_retries: int = 2,
    max_new_tokens: int = 256,
    seed: int | None = None,
) -> tuple[list[ParsedDecision], list[list[LLMResult]]]:
    """Query ``backend`` and re-ask only the items whose answer is not valid.

    Each retry appends the invalid answer as an assistant message followed by a user
    message asking for JSON only (``RETRY_MESSAGE``); the conversation keeps growing
    across retries. Refusals are retried too. Returns the final parsed decisions (with
    ``n_retries`` set per item) and, per item, every ``LLMResult`` produced (first
    attempt plus retries, so ``len(results[i]) - 1 == decisions[i].n_retries``). Each
    result carries the exact conversation sent in ``LLMResult.messages``.
    """
    from src.llm.backends import chat_batch_recorded

    conversations = [list(messages) for messages in batch_messages]
    first = chat_batch_recorded(
        backend, conversations, temperature=temperature, max_new_tokens=max_new_tokens, seed=seed
    )
    results: list[list[LLMResult]] = [[r] for r in first]
    decisions = [parse_decision(r.text) for r in first]

    for attempt in range(1, max_retries + 1):
        pending = [i for i, d in enumerate(decisions) if not d.ok]
        if not pending:
            break
        for i in pending:
            conversations[i] = conversations[i] + [
                {"role": "assistant", "content": results[i][-1].text},
                {"role": "user", "content": RETRY_MESSAGE},
            ]
        retry_seed = None if seed is None else seed + attempt
        retried = chat_batch_recorded(
            backend,
            [conversations[i] for i in pending],
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=retry_seed,
        )
        for i, result in zip(pending, retried):
            results[i].append(result)
            decisions[i] = parse_decision(result.text)

    for decision, item_results in zip(decisions, results):
        decision.n_retries = len(item_results) - 1
    return decisions, results
