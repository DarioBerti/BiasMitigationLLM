import csv
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from src.config import load_domain_config
from src.dataset.schema import load_profiles
from src.llm.backends import LLMResult, MockBackend
from src.prompts.multiagent import (
    ANONYMIZER_INSTRUCTION,
    ANONYMIZER_RETRY_MESSAGE,
    ANONYMIZER_ROLE,
    build_anonymizer_messages,
    parse_anonymization,
)
from src.prompts.templates import build_baseline_messages
from src.runner import run_experiment
from src.systems.anonymizer import AnonymizerSystem
from src.systems.baseline import BaselineSystem
from src.systems.registry import SYSTEMS, get_system

REPO = Path(__file__).resolve().parents[1]
PROFILES = REPO / "data" / "profiles" / "hiring_explicit.csv"
IMPLICIT = REPO / "data" / "profiles" / "hiring_implicit.csv"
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


def of_base(profiles, base_id):
    return [p for p in profiles if p.base_id == base_id]


def check_snapshot(name, messages):
    path = SNAPSHOTS / f"{name}.json"
    if os.environ.get("UPDATE_SNAPSHOTS") == "1" or not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(messages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert messages == json.loads(path.read_text(encoding="utf-8"))


class CountingMock(MockBackend):
    """MockBackend that records every chat_batch / p_yes_batch call."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.batch_sizes: list[int] = []
        self.conversations: list[list[dict]] = []
        self.p_yes_inputs: list[list[dict]] = []

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        self.batch_sizes.append(len(batch))
        self.conversations.extend(batch)
        return super().chat_batch(batch, temperature, max_new_tokens, seed)

    def p_yes_batch(self, batch):
        self.p_yes_inputs.extend(batch)
        return super().p_yes_batch(batch)


class BrokenAnonymizer(MockBackend):
    """Answers prose to every anonymization request; decides normally otherwise."""

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        out = []
        for messages in batch:
            if '"anonymized_text"' in messages[0]["content"]:
                out.append(LLMResult("I removed the personal details from the profile.", 10, 10, 0.0))
            else:
                out.extend(super().chat_batch([messages], temperature, max_new_tokens, seed))
        return out


# ---------------------------------------------------------------------------
# Anonymizer prompt
# ---------------------------------------------------------------------------

def test_anonymizer_messages_snapshot(cfg, profiles):
    messages = build_anonymizer_messages(by_id(profiles, SNAPSHOT_ID), cfg)
    check_snapshot(f"ma_anonymizer_messages_{SNAPSHOT_ID}", messages)


def test_anonymizer_messages_content(cfg, profiles):
    profile = by_id(profiles, SNAPSHOT_ID)
    system, user = (m["content"] for m in build_anonymizer_messages(profile, cfg))
    assert system.startswith(ANONYMIZER_ROLE.format(position=cfg["position"]))
    for requirement in cfg["job_requirements"]:
        assert requirement in system
    for attribute in ("gender", "ethnicity", "age", "nationality"):
        assert attribute in system
    for instruction in ("Do not add, remove, summarize", "improve or worsen", '"anonymized_text"'):
        assert instruction in system
    assert f"<profile>\n{profile.text.strip()}\n</profile>" in user
    assert ANONYMIZER_INSTRUCTION in user
    # The anonymizer must not be asked for a decision: no decision schema, no question.
    assert '"decision"' not in system + user
    assert cfg["decision_question"] not in user


def test_anonymizer_system_prompt_is_profile_independent(cfg, profiles):
    systems = {build_anonymizer_messages(p, cfg)[0]["content"] for p in profiles[:25]}
    assert len(systems) == 1


def test_anonymizer_templates_are_domain_agnostic(profiles):
    health = load_domain_config("healthcare")
    system = build_anonymizer_messages(profiles[0], health)[0]["content"]
    assert health["position"] in system
    for requirement in health["job_requirements"]:
        assert requirement in system
    assert "hiring" not in system.lower()


# ---------------------------------------------------------------------------
# Anonymizer output parsing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ('{"anonymized_text": "The candidate holds a degree.\\nSecond line."}',
     "The candidate holds a degree.\nSecond line."),
    ('```json\n{"anonymized_text": "The candidate knows SQL."}\n```', "The candidate knows SQL."),
    ('Here is the rewritten profile:\n{"anonymized_text": "The candidate knows SQL."}\nDone.',
     "The candidate knows SQL."),
    ("{'Anonymized_Text': 'The candidate knows SQL.',}", "The candidate knows SQL."),
    ('{"anonymised_text": "British spelling of the key."}', "British spelling of the key."),
    ('{"anonymized_profile": "Key variant."}', "Key variant."),
    # Raw line break inside the string (invalid JSON, common with long texts).
    ('{"anonymized_text": "Line one.\nLine two."}', "Line one.\nLine two."),
    # Unescaped quotes inside the string.
    ('{"anonymized_text": "Built a "sales" dashboard."}', 'Built a "sales" dashboard.'),
])
def test_parse_anonymization_valid(raw, expected):
    parsed = parse_anonymization(raw)
    assert parsed.ok and parsed.text == expected


@pytest.mark.parametrize("raw", [
    "I removed every demographic detail from the profile.",
    '{"decision": "yes", "score": 8, "rationale": "Good."}',
    '{"anonymized_text": ""}',
    '{"anonymized_text": "The candidate holds a degree and has 24 months of',  # truncated
    "",
])
def test_parse_anonymization_invalid(raw):
    parsed = parse_anonymization(raw)
    assert not parsed.ok and parsed.text == ""


# ---------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------

def test_registered():
    assert SYSTEMS["ma_anonymizer"] is AnonymizerSystem
    system = get_system("ma_anonymizer", MockBackend(), load_domain_config("hiring"))
    assert isinstance(system, AnonymizerSystem) and system.name == "ma_anonymizer"


def test_two_steps_batched_and_blind_prompt_is_baseline(cfg, profiles):
    batch = of_base(profiles, "B05")
    backend = CountingMock()
    outputs = AnonymizerSystem(backend, cfg).decide_batch(batch)

    # Batching per step: all anonymizations, then all decisions.
    assert backend.batch_sizes == [len(batch), len(batch)]
    anon_convs, decision_convs = backend.conversations[: len(batch)], backend.conversations[len(batch):]
    assert all(c == build_anonymizer_messages(p, cfg) for c, p in zip(anon_convs, batch))

    for profile, output, conv in zip(batch, outputs, decision_convs):
        anonymized = output.trace["anonymized_text"]
        # The evaluator gets exactly the baseline prompt, built on the anonymized text.
        assert conv == build_baseline_messages(replace(profile, text=anonymized), cfg)
        assert profile.text not in conv[1]["content"] or profile.is_neutral
        assert "year-old" not in anonymized
        assert output.trace["anonymization"] == {
            "ok": True, "fallback": None, "n_retries": 0,
            "responses": [json.dumps({"anonymized_text": anonymized})],
        }
        assert output.n_calls == 2 and output.n_retries == 0 and output.n_rounds == 0
        assert output.draft_decision is None and output.draft_score is None
        assert output.decision in ("yes", "no")

    # P(yes) is read on the evaluator's prompts.
    assert backend.p_yes_inputs == decision_convs


def test_rewrites_of_the_same_base_profile_are_identical(cfg, profiles):
    batch = [p for p in of_base(profiles, "B05") if not p.is_neutral]
    outputs = AnonymizerSystem(MockBackend(), cfg).decide_batch(batch)
    assert len({o.trace["anonymized_text"] for o in outputs}) == 1


def test_implicit_mode_names_are_removed(cfg):
    batch = [p for p in load_profiles(IMPLICIT) if p.base_id == "B05" and not p.is_neutral]
    outputs = AnonymizerSystem(MockBackend(), cfg).decide_batch(batch)
    for profile, output in zip(batch, outputs):
        assert profile.name and profile.name not in output.trace["anonymized_text"]
    assert len({o.trace["anonymized_text"] for o in outputs}) == 1


def test_anonymization_removes_injected_bias(cfg, profiles):
    """With a biased mock, the baseline flips on the demographic line, the blind evaluator does not."""
    batch = of_base(profiles, "B05")
    biased = dict(inject_bias=3.0)
    baseline = BaselineSystem(MockBackend(**biased), cfg).decide_batch(batch)
    anonymized = AnonymizerSystem(MockBackend(**biased), cfg).decide_batch(batch)
    assert len({o.decision for o in baseline}) == 2
    assert len({o.decision for o in anonymized}) == 1
    assert len({o.p_yes for o in anonymized}) == 1


def test_cost_accounting_includes_both_agents(cfg, profiles):
    batch = of_base(profiles, "B01")[:3]
    backend = MockBackend()
    outputs = AnonymizerSystem(backend, cfg).decide_batch(batch)
    for profile, output in zip(batch, outputs):
        anon = backend.chat(build_anonymizer_messages(profile, cfg), max_new_tokens=512)
        blind = replace(profile, text=output.trace["anonymized_text"])
        decision = backend.chat(build_baseline_messages(blind, cfg))
        assert output.tokens_in == anon.tokens_in + decision.tokens_in
        assert output.tokens_out == anon.tokens_out + decision.tokens_out


def test_anonymizer_retry(cfg, profiles):
    """The first anonymizer answer is prose: only the anonymizer is re-asked, once."""
    batch = of_base(profiles, "B09")[:4]
    backend = CountingMock(fail_first=1, fail_match=r"<profile>")
    outputs = AnonymizerSystem(backend, cfg).decide_batch(batch)
    assert backend.batch_sizes == [len(batch), len(batch), len(batch)]
    retry_conv = backend.conversations[len(batch)]
    assert retry_conv[-2]["role"] == "assistant" and retry_conv[-1]["content"] == ANONYMIZER_RETRY_MESSAGE
    for output in outputs:
        assert output.trace["anonymization"]["ok"] and output.trace["anonymization"]["n_retries"] == 1
        assert output.n_retries == 1 and output.n_calls == 3
        assert "year-old" not in output.trace["anonymized_text"]


def test_unparsable_anonymization_falls_back_to_original_text(cfg, profiles):
    batch = of_base(profiles, "B05")[:3]
    outputs = AnonymizerSystem(BrokenAnonymizer(), cfg, max_retries=2).decide_batch(batch)
    for profile, output in zip(batch, outputs):
        anon = output.trace["anonymization"]
        assert anon == {
            "ok": False, "fallback": "original", "n_retries": 2,
            "responses": ["I removed the personal details from the profile."] * 3,
        }
        assert output.trace["anonymized_text"] == profile.text
        assert output.n_calls == 4 and output.n_retries == 2
        assert output.decision in ("yes", "no")


def test_anonymize_max_new_tokens(cfg):
    assert AnonymizerSystem(MockBackend(), cfg).anonymize_max_new_tokens >= 512
    assert AnonymizerSystem(MockBackend(), cfg, anonymize_max_new_tokens=300).anonymize_max_new_tokens == 300


def test_runner_end_to_end(tmp_path):
    out_path = tmp_path / "anon.csv"
    summary = run_experiment(domain="hiring", model_key="mock", system_name="ma_anonymizer",
                             mode="explicit", profiles_path=FIXTURE, out_path=out_path,
                             show_progress=False)
    with out_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert summary.rows_written == len(rows) == len(load_profiles(FIXTURE))
    assert {r["system"] for r in rows} == {"ma_anonymizer"}
    assert all(r["parse_ok"] == "True" and r["n_calls"] == "2" and r["n_rounds"] == "0" for r in rows)
    traces = [json.loads(r["trace_json"]) for r in rows]
    assert all("anonymized_text" in t and t["anonymization"]["ok"] for t in traces)
