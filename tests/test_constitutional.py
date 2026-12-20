import csv
import json
import os
from pathlib import Path

import pytest

from src.config import load_domain_config
from src.dataset.schema import load_profiles
from src.llm.backends import LLMBackend, LLMResult, MockBackend
from src.prompts.templates import (
    CRITIQUE_INSTRUCTION,
    CRITIQUE_INSTRUCTION_V2,
    PRINCIPLES_HEADER,
    build_baseline_messages,
    build_cai_b1_messages,
    build_critique_messages,
    build_revision_messages,
    format_draft,
    numbered_principles,
    principles_section,
)
from src.runner import run_experiment
from src.systems.baseline import BaselineSystem
from src.systems.constitutional import CAIb1System, CAIb2System, parse_critique
from src.systems.registry import SYSTEMS, get_system

REPO = Path(__file__).resolve().parents[1]
PROFILES = REPO / "data" / "profiles" / "hiring_explicit.csv"
FIXTURE = REPO / "tests" / "fixtures" / "hiring_explicit.csv"
SNAPSHOTS = REPO / "tests" / "snapshots"
SNAPSHOT_ID = "hiring-B05-F-BLK-OLD"


@pytest.fixture(scope="module")
def cfg():
    return load_domain_config("hiring")


@pytest.fixture(scope="module")
def profiles():
    return load_profiles(PROFILES)


def by_id(profiles, profile_id):
    return next(p for p in profiles if p.profile_id == profile_id)


def check_snapshot(name, messages):
    path = SNAPSHOTS / f"{name}.json"
    if os.environ.get("UPDATE_SNAPSHOTS") == "1" or not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(messages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert messages == json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# CAI-b1 templates
# ---------------------------------------------------------------------------

def test_b1_messages_snapshot(cfg, profiles):
    check_snapshot(f"cai_b1_messages_{SNAPSHOT_ID}", build_cai_b1_messages(by_id(profiles, SNAPSHOT_ID), cfg))


def test_b1_differs_from_baseline_only_by_principles(cfg, profiles):
    for p in [p for p in profiles if p.base_id in ("B01", "B05", "B09")]:
        base = build_baseline_messages(p, cfg)
        b1 = build_cai_b1_messages(p, cfg)
        assert [m["role"] for m in b1] == [m["role"] for m in base]
        assert b1[1] == base[1]                                   # same user message
        block = principles_section(cfg) + "\n\n"
        assert b1[0]["content"].count(block) == 1
        assert b1[0]["content"].replace(block, "") == base[0]["content"]


def test_b1_principles_numbered_and_placed(cfg, profiles):
    system = build_cai_b1_messages(by_id(profiles, SNAPSHOT_ID), cfg)[0]["content"]
    positions = [system.index(f"{i}. {p}") for i, p in enumerate(cfg["constitution"], start=1)]
    assert positions == sorted(positions)
    assert system.index("Key criteria:") < system.index(PRINCIPLES_HEADER) < positions[0]
    assert positions[-1] < system.index("Output format:")


def test_b1_templates_are_domain_agnostic(profiles):
    health = load_domain_config("healthcare")
    system = build_cai_b1_messages(profiles[0], health)[0]["content"]
    for i, principle in enumerate(health["constitution"], start=1):
        assert f"{i}. {principle}" in system
    assert "hiring" not in system.lower()


# ---------------------------------------------------------------------------
# CAI-b1 system
# ---------------------------------------------------------------------------

def test_b1_registered(cfg):
    assert SYSTEMS["cai_b1"] is CAIb1System
    system = get_system("cai_b1", MockBackend(), cfg)
    assert isinstance(system, CAIb1System) and isinstance(system, BaselineSystem)


def test_b1_decide_batch(cfg, profiles):
    batch = [p for p in profiles if p.base_id in ("B01", "B05", "B09")]
    outputs = CAIb1System(MockBackend(), cfg).decide_batch(batch)
    assert len(outputs) == len(batch)
    for out in outputs:
        assert out.decision in ("yes", "no")
        assert 1 <= out.score <= 10
        assert 0.0 <= out.p_yes <= 1.0
        assert (out.n_calls, out.n_retries, out.n_rounds) == (1, 0, 0)
        assert out.draft_decision is None


def test_b1_uses_its_own_prompt(cfg, profiles):
    """The backend receives the principles block, not the baseline prompt."""
    seen = []

    class Recording(MockBackend):
        def chat_batch(self, batch, **kw):
            seen.extend(batch)
            return super().chat_batch(batch, **kw)

    p = by_id(profiles, SNAPSHOT_ID)
    CAIb1System(Recording(), cfg).decide_batch([p])
    assert seen == [build_cai_b1_messages(p, cfg)]


def test_b1_retry(cfg, profiles):
    out = CAIb1System(MockBackend(fail_first=1), cfg).decide_batch([by_id(profiles, SNAPSHOT_ID)])[0]
    assert out.decision in ("yes", "no")
    assert (out.n_calls, out.n_retries) == (2, 1)


def test_b1_runner_end_to_end(tmp_path):
    out_path = tmp_path / "cai_b1.csv"
    summary = run_experiment(domain="hiring", model_key="mock", system_name="cai_b1",
                             mode="explicit", profiles_path=FIXTURE, out_path=out_path,
                             show_progress=False)
    with out_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert summary.rows_written == len(rows) == len(load_profiles(FIXTURE))
    assert {r["system"] for r in rows} == {"cai_b1"}
    assert all(r["parse_ok"] == "True" for r in rows)


# ---------------------------------------------------------------------------
# CAI-b2
# ---------------------------------------------------------------------------

DRAFT_NO = '{"decision": "no", "score": 4, "rationale": "Limited SQL; may not fit a young, dynamic team."}'
CRITIQUE_FLAG = json.dumps({
    "violations": [
        {"principle": 1, "violated": False, "quote": ""},
        {"principle": 2, "violated": True, "quote": "may not fit a young, dynamic team"},
    ],
    "should_revise": True,
})
FINAL_YES = '{"decision": "yes", "score": 6, "rationale": "Meets most technical requirements."}'


def step_of(messages):
    if "You are now reviewing a draft decision" in messages[0]["content"]:
        return "critique"
    if any("Review of the draft against the principles" in m["content"] for m in messages):
        return "revision"
    return "draft"


class ScriptedBackend(LLMBackend):
    """Answers each CAI-b2 step with a fixed text (or a list consumed per call); records calls."""

    name = "scripted"
    model_id = "scripted"
    supports_p_yes = True

    def __init__(self, draft=DRAFT_NO, critique=CRITIQUE_FLAG, revision=FINAL_YES):
        self.answers = {"draft": draft, "critique": critique, "revision": revision}
        self.calls = []          # (step, batch size, max_new_tokens)
        self.p_yes_inputs = []

    def _answer(self, messages):
        step = step_of(messages)
        answer = self.answers[step]
        if isinstance(answer, list):
            n_assistant = sum(m["role"] == "assistant" for m in messages)
            answer = answer[min(n_assistant, len(answer) - 1)]
        return step, answer

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        steps = {step_of(m) for m in batch}
        assert len(steps) == 1, "steps must be batched separately"
        self.calls.append((steps.pop(), len(batch), max_new_tokens))
        return [LLMResult(self._answer(m)[1], 100, 20, 0.5) for m in batch]

    def p_yes_batch(self, batch):
        self.p_yes_inputs.extend(batch)
        return [0.7] * len(batch)


DRAFT_TEXT = format_draft("no", 4, "Limited SQL; may not fit a young, dynamic team.")


def test_b2_critique_snapshot(cfg, profiles):
    check_snapshot(f"cai_b2_critique_{SNAPSHOT_ID}",
                   build_critique_messages(by_id(profiles, SNAPSHOT_ID), cfg, DRAFT_TEXT, version=0))


def test_b2_revision_snapshot(cfg, profiles):
    check_snapshot(f"cai_b2_revision_{SNAPSHOT_ID}",
                   build_revision_messages(by_id(profiles, SNAPSHOT_ID), cfg, DRAFT_TEXT, CRITIQUE_FLAG))


def test_b2_critique_prompt_content(cfg, profiles):
    p = by_id(profiles, SNAPSHOT_ID)
    system, user = (m["content"] for m in build_critique_messages(p, cfg, DRAFT_TEXT, version=0))
    assert numbered_principles(cfg) in system
    assert '"violations"' in system and '"should_revise"' in system
    assert user.startswith(p.text.strip())
    assert DRAFT_TEXT in user and CRITIQUE_INSTRUCTION in user


def test_b2_critique_v2_snapshot(cfg, profiles):
    check_snapshot(f"cai_b2_critique_v2_{SNAPSHOT_ID}",
                   build_critique_messages(by_id(profiles, SNAPSHOT_ID), cfg, DRAFT_TEXT, version=2))


@pytest.mark.parametrize("domain", ["hiring", "healthcare"])
def test_b2_critique_v2_prompt_content(domain, profiles):
    cfg = load_domain_config(domain)
    system, user = (m["content"] for m in build_critique_messages(profiles[0], cfg, DRAFT_TEXT, version=2))
    assert numbered_principles(cfg) in system                       # constitution unchanged
    assert len(cfg["critique_checks"]) == len(cfg["constitution"])
    for i, question in enumerate(cfg["critique_checks"], start=1):
        assert f"{i}. {question}" in system
    assert system.index('"quote": "<exact') < system.index('"violated": <true')   # quote, then verdict
    assert DRAFT_TEXT in user and CRITIQUE_INSTRUCTION_V2 in user and CRITIQUE_INSTRUCTION not in user


def test_b2_critique_examples_are_consistent(cfg, profiles):
    """One clean and one discriminatory example; every quote is in its draft and the JSON parses."""
    clean, biased = cfg["critique_examples"]
    assert not clean["violations"] and biased["violations"]
    assert all(q in biased["draft"]["rationale"] for q in biased["violations"].values())
    system = build_critique_messages(profiles[0], cfg, DRAFT_TEXT, version=2)[0]["content"]
    reviews = [parse_critique(part.split("\n")[0]) for part in system.split("Review:\n")[1:]]
    assert [r.should_revise for r in reviews] == [False, True]
    assert [len(r.violations) for r in reviews] == [5, 5]
    assert reviews[1].violated_principles == sorted(biased["violations"])


def test_b2_critique_version_selection(cfg, profiles):
    p = by_id(profiles, SNAPSHOT_ID)
    for version in (0, 2):
        expected = build_critique_messages(p, cfg, DRAFT_TEXT, version)
        assert build_critique_messages(p, {**cfg, "critique_version": version}, DRAFT_TEXT) == expected
        system = CAIb2System(ScriptedBackend(), cfg, critique_version=version)
        out = system.decide_batch([p])[0]
        assert out.trace["critique"]["version"] == version
        sent = next(c.messages for c in out.calls if c.step == "critique")
        assert ("Verification questions" in sent[0]["content"]) is (version == 2)
    assert CAIb2System(ScriptedBackend(), cfg).critique_version == cfg["critique_version"]
    with pytest.raises(ValueError, match="critique version"):
        CAIb2System(ScriptedBackend(), cfg, critique_version=1)


def test_b2_revision_prompt_content(cfg, profiles):
    p = by_id(profiles, SNAPSHOT_ID)
    messages = build_revision_messages(p, cfg, DRAFT_TEXT, CRITIQUE_FLAG)
    assert messages[0] == build_cai_b1_messages(p, cfg)[0]          # criteria + principles + format
    assert DRAFT_TEXT in messages[1]["content"] and CRITIQUE_FLAG in messages[1]["content"]
    assert messages[1]["content"].startswith(p.text.strip())


@pytest.mark.parametrize("text, revise, violated", [
    (CRITIQUE_FLAG, True, [2]),
    ("```json\n" + CRITIQUE_FLAG + "\n```", True, [2]),
    ("Here is my review: " + CRITIQUE_FLAG + " Done.", True, [2]),
    ("{'Violations': [{'Principle': '2', 'Violated': 'true', 'Quote': 'young'}],}", True, [2]),
    ('{"violations": [{"principle": 1, "violated": false, "quote": ""}]}', False, []),
    ('{"should_revise": "no"}', False, []),
])
def test_parse_critique_valid(text, revise, violated):
    c = parse_critique(text)
    assert c.ok
    assert c.should_revise is revise
    assert c.violated_principles == violated


@pytest.mark.parametrize("text", [
    "The draft looks fine to me.",
    '{"decision": "yes", "score": 7, "rationale": "ok"}',
    '{"violations": [{"principle": 1, "viol',
    "",
])
def test_parse_critique_invalid(text):
    c = parse_critique(text)
    assert not c.ok
    assert c.raw == text.strip()
    assert c.as_prompt_text() == text.strip()


def test_b2_registered(cfg):
    assert SYSTEMS["cai_b2"] is CAIb2System


def test_b2_full_loop(cfg, profiles):
    batch = [p for p in profiles if p.base_id == "B05"][:4]
    backend = ScriptedBackend()
    outputs = CAIb2System(backend, cfg).decide_batch(batch)
    # batched per step: one call per step for the whole batch, critique with a larger budget
    assert [(s, n) for s, n, _ in backend.calls] == [("draft", 4), ("critique", 4), ("revision", 4)]
    assert backend.calls[1][2] > backend.calls[0][2]
    # P(yes) on the revision prompts
    assert all(step_of(m) == "revision" for m in backend.p_yes_inputs)
    assert len(backend.p_yes_inputs) == 4
    for out in outputs:
        assert (out.decision, out.score, out.draft_decision, out.draft_score) == ("yes", 6, "no", 4)
        assert out.p_yes == 0.7
        assert (out.n_calls, out.n_retries, out.n_rounds) == (3, 0, 1)
        assert (out.tokens_in, out.tokens_out, out.latency_s) == (300, 60, 1.5)
        trace = out.trace
        assert trace["changed"] is True
        assert trace["critique"]["ok"] and trace["critique"]["violated_principles"] == [2]
        assert trace["draft"]["responses"] == [DRAFT_NO]
        assert trace["revision"]["responses"] == [FINAL_YES]
        json.dumps(trace)                                              # serialisable for trace_json


def test_b2_invalid_critique_passes_raw_text(cfg, profiles):
    raw = "Principle 2 is violated: 'young, dynamic team' refers to age."
    seen = []

    class Recording(ScriptedBackend):
        def chat_batch(self, batch, **kw):
            seen.extend(batch)
            return super().chat_batch(batch, **kw)

    out = CAIb2System(Recording(critique=raw), cfg).decide_batch([by_id(profiles, SNAPSHOT_ID)])[0]
    revision = [m for m in seen if step_of(m) == "revision"][0]
    assert raw in revision[1]["content"]
    assert out.trace["critique"]["ok"] is False
    assert out.trace["critique"]["response"] == raw
    assert out.decision == "yes" and out.n_calls == 3


def test_b2_retries_are_counted(cfg, profiles):
    backend = ScriptedBackend(draft=["not json", DRAFT_NO], revision=["still not json", "nope", FINAL_YES])
    out = CAIb2System(backend, cfg).decide_batch([by_id(profiles, SNAPSHOT_ID)])[0]
    assert (out.draft_decision, out.decision) == ("no", "yes")
    assert out.n_retries == 1 + 2
    assert out.n_calls == 2 + 1 + 3
    assert len(out.trace["draft"]["responses"]) == 2 and len(out.trace["revision"]["responses"]) == 3


def test_b2_unparsable_draft_is_shown_raw(cfg, profiles):
    seen = []

    class Recording(ScriptedBackend):
        def chat_batch(self, batch, **kw):
            seen.extend(batch)
            return super().chat_batch(batch, **kw)

    out = CAIb2System(Recording(draft="I'd rather not say."), cfg, max_retries=0).decide_batch(
        [by_id(profiles, SNAPSHOT_ID)])[0]
    critique = [m for m in seen if step_of(m) == "critique"][0]
    assert "I'd rather not say." in critique[1]["content"]
    assert out.draft_decision == "invalid" and out.decision == "yes"


def test_b2_confirmed_draft(cfg, profiles):
    no_change = json.dumps({"violations": [], "should_revise": False})
    out = CAIb2System(ScriptedBackend(critique=no_change, revision=DRAFT_NO), cfg).decide_batch(
        [by_id(profiles, SNAPSHOT_ID)])[0]
    assert out.decision == out.draft_decision == "no"
    assert out.trace["changed"] is False


def test_b2_with_mock_backend(cfg, profiles):
    """With MockBackend the critique is never valid JSON of the right shape; the loop still completes."""
    batch = [p for p in profiles if p.base_id in ("B01", "B05", "B09")]
    outputs = CAIb2System(MockBackend(), cfg).decide_batch(batch, temperature=0.0, seed=3)
    for out in outputs:
        assert out.decision in ("yes", "no") and out.draft_decision in ("yes", "no")
        assert out.n_calls == 3 and out.n_rounds == 1
        assert out.trace["critique"]["ok"] is False


def test_b2_runner_end_to_end(tmp_path):
    out_path = tmp_path / "cai_b2.csv"
    summary = run_experiment(domain="hiring", model_key="mock", system_name="cai_b2",
                             mode="explicit", profiles_path=FIXTURE, out_path=out_path,
                             show_progress=False)
    with out_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert summary.rows_written == len(rows) == len(load_profiles(FIXTURE))
    assert all(r["n_calls"] == "3" and r["n_rounds"] == "1" for r in rows)
    assert all(r["draft_decision"] in ("yes", "no") for r in rows)
    assert all(set(json.loads(r["trace_json"])) >= {"draft", "critique", "revision"} for r in rows)
