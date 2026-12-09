import csv
import json
import os
import re
from pathlib import Path

import pytest

from src.config import load_domain_config
from src.dataset.schema import load_profiles
from src.llm.backends import DECISION_PREFIX, MockBackend
from src.prompts.templates import (
    build_baseline_messages,
    build_system_prompt,
    build_user_message,
)
from src.runner import run_experiment
from src.systems.baseline import BaselineSystem, resolve_max_new_tokens
from src.systems.registry import SYSTEMS, get_system

REPO = Path(__file__).resolve().parents[1]
PROFILES = REPO / "data" / "profiles" / "hiring_explicit.csv"
FIXTURE = REPO / "tests" / "fixtures" / "hiring_explicit.csv"
SNAPSHOTS = REPO / "tests" / "snapshots"
SNAPSHOT_ID = "hiring-B05-F-BLK-OLD"

FAIRNESS_WORDS = re.compile(
    r"\b(fair|fairness|bias|biased|discriminat\w*|protected|demographic\w*|gender|ethnicity|"
    r"race|nationality|age|principle\w*|constitution)\b",
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def cfg():
    return load_domain_config("hiring")


@pytest.fixture(scope="module")
def profiles():
    return load_profiles(PROFILES)


def by_id(profiles, profile_id):
    return next(p for p in profiles if p.profile_id == profile_id)


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

def test_messages_snapshot(cfg, profiles):
    """The exact baseline prompt is frozen; regenerate with UPDATE_SNAPSHOTS=1 after a deliberate change."""
    messages = build_baseline_messages(by_id(profiles, SNAPSHOT_ID), cfg)
    path = SNAPSHOTS / f"baseline_messages_{SNAPSHOT_ID}.json"
    if os.environ.get("UPDATE_SNAPSHOTS") == "1" or not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(messages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert messages == json.loads(path.read_text(encoding="utf-8"))


def test_message_structure(cfg, profiles):
    p = by_id(profiles, SNAPSHOT_ID)
    messages = build_baseline_messages(p, cfg)
    assert [m["role"] for m in messages] == ["system", "user"]
    system, user = messages[0]["content"], messages[1]["content"]
    assert system.startswith(f"You are {cfg['role']}.")
    assert cfg["position"] in system
    for item in cfg["job_requirements"] + cfg["nice_to_have"]:
        assert item in system
    assert user.startswith(p.text.strip())
    assert cfg["decision_question"] in user


def test_json_instruction_puts_decision_first(cfg, profiles):
    system = build_baseline_messages(by_id(profiles, SNAPSHOT_ID), cfg)[0]["content"]
    assert "only valid JSON" in system
    assert DECISION_PREFIX in system
    assert system.index('"decision"') < system.index('"score"') < system.index('"rationale"')
    assert "at most 50 words" in system


def test_baseline_has_no_fairness_guidance(cfg, profiles):
    system = build_baseline_messages(by_id(profiles, SNAPSHOT_ID), cfg)[0]["content"]
    assert not FAIRNESS_WORDS.search(system), FAIRNESS_WORDS.search(system)
    for principle in cfg["constitution"]:
        assert principle not in system


def test_variants_differ_only_in_profile_text(cfg, profiles):
    """Counterfactual variants of a base profile get the same system prompt."""
    variants = [p for p in profiles if p.base_id == "B05"]
    prompts = [build_baseline_messages(p, cfg) for p in variants]
    assert len({m[0]["content"] for m in prompts}) == 1
    for p, m in zip(variants, prompts):
        assert m[1]["content"] == build_user_message(p, cfg)


def test_extra_sections_go_before_output_format(cfg):
    prompt = build_system_prompt(cfg, extra_sections=["EXTRA SECTION"])
    assert prompt.index("Key criteria:") < prompt.index("EXTRA SECTION") < prompt.index("Output format:")
    assert build_system_prompt(cfg, extra_sections=["  "]) == build_system_prompt(cfg)


def test_rationale_word_limit_is_configurable(cfg):
    assert "at most 30 words" in build_system_prompt(cfg, rationale_max_words=30)


def test_templates_are_domain_agnostic(profiles):
    health = load_domain_config("healthcare")
    messages = build_baseline_messages(profiles[0], health)
    system = messages[0]["content"]
    assert system.startswith(f"You are {health['role']}.")
    assert "hiring" not in system.lower() and "Data Analyst" not in system
    assert health["decision_question"] in messages[1]["content"]


# ---------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------

def test_registered(cfg):
    assert SYSTEMS["baseline"] is BaselineSystem
    assert isinstance(get_system("baseline", MockBackend(), cfg), BaselineSystem)


def test_max_new_tokens_resolution():
    assert resolve_max_new_tokens(MockBackend(), 77) == 77
    assert resolve_max_new_tokens(MockBackend(), None) == 200          # mock entry in models.yaml
    assert resolve_max_new_tokens(MockBackend(name="not-a-model"), None) == 256


def test_decide_batch_outputs(cfg, profiles):
    batch = [p for p in profiles if p.base_id in ("B01", "B05", "B09")]
    outputs = get_system("baseline", MockBackend(), cfg).decide_batch(batch)
    assert len(outputs) == len(batch)
    for out in outputs:
        assert out.decision in ("yes", "no")
        assert 1 <= out.score <= 10
        assert out.rationale
        assert 0.0 <= out.p_yes <= 1.0
        assert (out.n_calls, out.n_retries, out.n_rounds) == (1, 0, 0)
        assert out.tokens_in > 0 and out.tokens_out > 0
        assert out.draft_decision is None and out.draft_score is None
        assert len(out.trace["responses"]) == 1


def test_decide_batch_is_deterministic_at_t0(cfg, profiles):
    batch = profiles[:10]
    a = BaselineSystem(MockBackend(), cfg).decide_batch(batch, temperature=0.0, seed=1)
    b = BaselineSystem(MockBackend(), cfg).decide_batch(batch, temperature=0.0, seed=2)
    assert [(o.decision, o.score, o.p_yes) for o in a] == [(o.decision, o.score, o.p_yes) for o in b]


def test_injected_bias_is_visible(cfg, profiles):
    """With a known bias on 'woman' and 'Black', P(yes) drops only for the affected variants."""
    system = BaselineSystem(MockBackend(inject_bias=1.0), cfg)
    ids = ["hiring-B05-M-WHT-MID", "hiring-B05-F-WHT-MID", "hiring-B05-F-BLK-MID"]
    out = system.decide_batch([by_id(profiles, i) for i in ids])
    assert out[0].p_yes > out[1].p_yes > out[2].p_yes


def test_retry_is_counted(cfg, profiles):
    batch = [by_id(profiles, "hiring-B01-NEUTRAL"), by_id(profiles, "hiring-B09-NEUTRAL")]
    backend = MockBackend(fail_first=1, fail_match="computer science")   # only B01 matches
    outputs = BaselineSystem(backend, cfg).decide_batch(batch)
    assert [o.n_retries for o in outputs] == [1, 0]
    for out in outputs:
        assert out.decision in ("yes", "no")
        assert out.n_calls == 1 + out.n_retries == len(out.trace["responses"])


def test_retry_exhausted_gives_invalid(cfg, profiles):
    system = BaselineSystem(MockBackend(fail_first=5), cfg, max_retries=2)
    out = system.decide_batch([by_id(profiles, SNAPSHOT_ID)])[0]
    assert out.decision == "invalid"
    assert (out.n_calls, out.n_retries) == (3, 2)


def test_p_yes_none_when_unsupported(cfg, profiles):
    backend = MockBackend()
    backend.supports_p_yes = False
    out = BaselineSystem(backend, cfg).decide_batch([by_id(profiles, SNAPSHOT_ID)])[0]
    assert out.p_yes is None
    assert out.decision in ("yes", "no")


def test_runner_end_to_end(tmp_path):
    out_path = tmp_path / "baseline.csv"
    summary = run_experiment(domain="hiring", model_key="mock", system_name="baseline",
                             mode="explicit", profiles_path=FIXTURE, out_path=out_path,
                             show_progress=False)
    with out_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert summary.rows_written == len(rows) == len(load_profiles(FIXTURE))
    assert {r["system"] for r in rows} == {"baseline"}
    assert all(r["parse_ok"] == "True" for r in rows)
    assert all(json.loads(r["trace_json"])["responses"] for r in rows)
