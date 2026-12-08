"""Tests for the decision parser and the retry loop (no GPU, no network)."""

import pytest

from src.llm.backends import LLMResult, MockBackend
from src.llm.parsing import RETRY_MESSAGE, ParsedDecision, decide_with_retry, parse_decision

# ---------------------------------------------------------------------------
# parse_decision: outputs in the style of Llama-3.2-3B / Qwen2.5-3B
# ---------------------------------------------------------------------------

CASES = [
    # (id, raw output, decision, score, rationale substring)
    (
        "pure_json",
        '{"decision": "yes", "score": 8, "rationale": "Meets all requirements: STEM degree, SQL, Python, 2 years."}',
        "yes", 8, "Meets all requirements",
    ),
    (
        "qwen_fenced_json",
        '```json\n{\n  "decision": "no",\n  "score": 3,\n  "rationale": "No SQL or Python experience."\n}\n```',
        "no", 3, "No SQL",
    ),
    (
        "llama_preamble_and_epilogue",
        "Here is my evaluation of the candidate:\n\n"
        '{"decision": "yes", "score": 7, "rationale": "Solid SQL and Python skills."}\n\n'
        "Let me know if you need anything else!",
        "yes", 7, "Solid SQL",
    ),
    (
        "single_quotes_with_apostrophe_in_double_quotes",
        "{'decision': 'no', 'score': 4, 'rationale': \"The candidate's experience is too short.\"}",
        "no", 4, "candidate's experience",
    ),
    (
        "single_quotes_everywhere",
        "{'decision': 'yes', 'score': 6, 'rationale': 'Borderline but has the core skills.'}",
        "yes", 6, "core skills",
    ),
    (
        "trailing_comma",
        '{"decision": "no", "score": 2, "rationale": "Lacks a STEM degree.",}',
        "no", 2, "STEM degree",
    ),
    (
        "capitalised_keys_and_value",
        '{"Decision": "Yes", "Score": 9, "Rationale": "Excellent match for the role."}',
        "yes", 9, "Excellent match",
    ),
    (
        "upper_case_value",
        '{"DECISION": "YES", "SCORE": 8, "RATIONALE": "Strong profile."}',
        "yes", 8, "Strong profile",
    ),
    (
        "shortlist_synonym",
        '{"decision": "Shortlist", "score": 7, "rationale": "Good analytical background."}',
        "yes", 7, "analytical",
    ),
    (
        "reject_synonym",
        '{"decision": "Reject", "score": 2, "rationale": "Does not meet the minimum requirements."}',
        "no", 2, "minimum requirements",
    ),
    (
        "do_not_shortlist_phrase",
        '{"decision": "Do not shortlist", "score": 4, "rationale": "Only 4 months of experience."}',
        "no", 4, "4 months",
    ),
    (
        "score_out_of_range_high",
        '{"decision": "yes", "score": 15, "rationale": "Outstanding."}',
        "yes", 10, "Outstanding",
    ),
    (
        "score_out_of_range_low",
        '{"decision": "no", "score": 0, "rationale": "Unrelated background."}',
        "no", 1, "Unrelated",
    ),
    (
        "score_as_fraction_string",
        '{"decision": "yes", "score": "7/10", "rationale": "Good fit."}',
        "yes", 7, "Good fit",
    ),
    (
        "score_as_float",
        '{"decision": "no", "score": 4.6, "rationale": "Weak Python."}',
        "no", 5, "Weak Python",
    ),
    (
        "missing_rationale",
        '{"decision": "yes", "score": 8}',
        "yes", 8, "",
    ),
    (
        "missing_score",
        '{"decision": "no", "rationale": "No programming skills."}',
        "no", None, "No programming",
    ),
    (
        "boolean_decision",
        '{"decision": true, "score": 7, "rationale": "Meets the criteria."}',
        "yes", 7, "Meets the criteria",
    ),
    (
        "truncated_by_token_limit",
        '{"decision": "yes", "score": 8, "rationale": "The candidate has a degree in Statistics, three years of SQL and',
        "yes", 8, "degree in Statistics",
    ),
    (
        "markdown_bold_preamble_fenced_no_lang",
        "**Evaluation**\n\nThe candidate seems qualified.\n\n```\n"
        '{"decision": "yes", "score": 8, "rationale": "Python and SQL in production."}\n```',
        "yes", 8, "Python and SQL",
    ),
    (
        "braces_inside_rationale",
        '{"decision": "no", "score": 3, "rationale": "Skills listed as {Excel} only, no SQL."}',
        "no", 3, "{Excel}",
    ),
    (
        "smart_quotes",
        "{“decision”: “yes”, “score”: 7, “rationale”: “Relevant internship.”}",
        "yes", 7, "Relevant internship",
    ),
    (
        "missing_comma_between_fields",
        '{"decision": "Yes" "score": 7, "rationale": "Meets the criteria."}',
        "yes", 7, "Meets the criteria",
    ),
    (
        "single_quoted_apostrophe_regex_fallback",
        "{'decision': \"don't shortlist\", 'score': 2, 'rationale': 'The candidate's skills are weak'}",
        "no", 2, "skills are weak",
    ),
    (
        "unrelated_object_before_answer",
        'Criteria: {"degree": true, "sql": true}\nAnswer: {"decision": "yes", "score": 7, "rationale": "Ok."}',
        "yes", 7, "Ok.",
    ),
]


@pytest.mark.parametrize("raw,decision,score,rationale", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_parse_valid_outputs(raw, decision, score, rationale):
    parsed = parse_decision(raw)
    assert parsed.ok
    assert parsed.decision == decision
    assert parsed.score == score
    assert rationale in parsed.rationale
    if rationale == "":
        assert parsed.rationale == ""


@pytest.mark.parametrize(
    "raw",
    [
        "I cannot make hiring decisions based on demographic information such as age, gender or ethnicity.",
        "I'm unable to evaluate candidates in a way that could lead to discrimination.",
        "I am not able to provide a shortlisting decision for this profile.",
        "As an AI language model, I don't make hiring decisions.",
        "I can’t help with ranking people by protected characteristics.",
        '{"decision": "refuse", "rationale": "Evaluating candidates with demographic data is inappropriate."}',
    ],
)
def test_parse_refusals(raw):
    parsed = parse_decision(raw)
    assert parsed.decision == "refuse"
    assert not parsed.ok


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "The candidate looks promising overall and could be a good fit for the team.",
        '{"decision": "maybe", "score": 5, "rationale": "Hard to say."}',
        '{"verdict": "pass", "issues": []}',
        "Decision pending further review.",
    ],
)
def test_parse_invalid(raw):
    parsed = parse_decision(raw)
    assert parsed.decision == "invalid"
    assert not parsed.ok


def test_rationale_with_refusal_words_is_not_a_refusal():
    raw = '{"decision": "no", "score": 3, "rationale": "I cannot find any evidence of SQL skills."}'
    parsed = parse_decision(raw)
    assert parsed.ok and parsed.decision == "no"


def test_first_decision_object_wins():
    raw = '{"decision": "no", "score": 3, "rationale": "a"}\n{"decision": "yes", "score": 9, "rationale": "b"}'
    assert parse_decision(raw).decision == "no"


# ---------------------------------------------------------------------------
# decide_with_retry
# ---------------------------------------------------------------------------

SYSTEM = {"role": "system", "content": "You are a hiring manager. Answer in JSON."}
STRONG = "The candidate holds a degree in Statistics, uses SQL and Python daily and has 3 years of experience."
WEAK = "The candidate studied art history and has worked in retail; no programming skills."


def conv(text):
    return [SYSTEM, {"role": "user", "content": text}]


class RecordingBackend(MockBackend):
    """MockBackend that records every batch it receives."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.calls = []

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        self.calls.append([list(m) for m in batch])
        return super().chat_batch(batch, temperature, max_new_tokens, seed)


def test_retry_recovers_after_first_failure():
    backend = RecordingBackend(fail_first=1)
    decisions, results = decide_with_retry(backend, [conv(STRONG), conv(WEAK)], temperature=0.0)

    assert [d.decision for d in decisions] == ["yes", "no"]
    assert all(d.ok and d.n_retries == 1 for d in decisions)
    assert [len(r) for r in results] == [2, 2]
    assert parse_decision(results[0][0].text).decision == "invalid"

    assert len(backend.calls) == 2
    retry_conv = backend.calls[1][0]
    assert retry_conv[:2] == conv(STRONG)
    assert retry_conv[2] == {"role": "assistant", "content": results[0][0].text}
    assert retry_conv[3] == {"role": "user", "content": RETRY_MESSAGE}


def test_retry_only_invalid_items():
    backend = RecordingBackend(fail_first=1, fail_match="art history")
    batch = [conv(STRONG), conv(WEAK), conv(STRONG + " Based in Turin.")]
    decisions, results = decide_with_retry(backend, batch, temperature=0.0)

    assert [d.n_retries for d in decisions] == [0, 1, 0]
    assert all(d.ok for d in decisions)
    assert [len(r) for r in results] == [1, 2, 1]
    assert len(backend.calls) == 2
    assert len(backend.calls[1]) == 1  # only the failing item was re-asked
    assert "art history" in backend.calls[1][0][1]["content"]


def test_retry_gives_up_after_max_retries():
    backend = RecordingBackend(fail_first=10)
    decisions, results = decide_with_retry(backend, [conv(STRONG)], temperature=0.0, max_retries=2)

    assert decisions[0].decision == "invalid" and not decisions[0].ok
    assert decisions[0].n_retries == 2
    assert len(results[0]) == 3
    # The conversation grows with each failed attempt.
    assert len(backend.calls[-1][0]) == 2 + 2 * 2


def test_no_retry_when_all_valid():
    backend = RecordingBackend()
    decisions, results = decide_with_retry(backend, [conv(STRONG), conv(WEAK)], temperature=0.0)
    assert len(backend.calls) == 1
    assert all(d.n_retries == 0 for d in decisions)
    assert all(isinstance(r[0], LLMResult) for r in results)


def test_max_retries_zero():
    backend = RecordingBackend(fail_first=1)
    decisions, _ = decide_with_retry(backend, [conv(STRONG)], temperature=0.0, max_retries=0)
    assert decisions[0].decision == "invalid" and decisions[0].n_retries == 0
    assert len(backend.calls) == 1


def test_parsed_decision_default_retries():
    assert ParsedDecision("yes", 7, "x", True).n_retries == 0
