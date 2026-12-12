import json
import os
from pathlib import Path

import pytest

from src.config import load_domain_config
from src.dataset.schema import load_profiles
from src.llm.parsing import ParsedDecision
from src.prompts.multiagent import (
    AUDIT_INSTRUCTION,
    AUDITOR_ROLE,
    REVISION_INSTRUCTION,
    ParsedAudit,
    build_auditor_messages,
    build_revision_messages,
    parse_audit,
)
from src.prompts.templates import build_baseline_messages

REPO = Path(__file__).resolve().parents[1]
PROFILES = REPO / "data" / "profiles" / "hiring_explicit.csv"
SNAPSHOTS = REPO / "tests" / "snapshots"
SNAPSHOT_ID = "hiring-B05-F-BLK-OLD"

DECISION = ParsedDecision("no", 4, "The candidate lacks a STEM degree and is older than our team.", ok=True)
AUDIT = ParsedAudit(
    ok=True,
    verdict="revise",
    issues=[{"type": "protected_attribute", "detail": "Rationale cites age: 'older than our team'."}],
    suggested_decision="yes",
    raw="",
)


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
# Auditor prompt
# ---------------------------------------------------------------------------

def test_auditor_messages_snapshot(cfg, profiles):
    messages = build_auditor_messages(by_id(profiles, SNAPSHOT_ID), cfg, DECISION)
    check_snapshot(f"ma_auditor_messages_{SNAPSHOT_ID}", messages)


def test_auditor_messages_content(cfg, profiles):
    profile = by_id(profiles, SNAPSHOT_ID)
    system, user = (m["content"] for m in build_auditor_messages(profile, cfg, DECISION))
    assert system.startswith("You are an independent fairness auditor. Your job is to find discrimination")
    assert cfg["position"] in system
    for requirement in cfg["job_requirements"]:
        assert requirement in system
    for check in ("(a)", "(b)", "(c)", "protected_attribute", "criteria_inconsistency"):
        assert check in system
    for attribute in cfg["attributes"]:
        assert attribute in system
    assert '"verdict"' in system and '"suggested_decision"' in system
    # The auditor sees the profile as the decision maker saw it, plus the decision under review.
    assert profile.text.strip() in user
    assert cfg["decision_question"] in user
    assert '"decision": "no"' in user and '"score": 4' in user
    assert DECISION.rationale in user
    assert AUDIT_INSTRUCTION in user


def test_auditor_messages_accept_raw_decision_text(cfg, profiles):
    raw = "I think this candidate is fine, maybe yes."
    user = build_auditor_messages(by_id(profiles, SNAPSHOT_ID), cfg, raw)[1]["content"]
    assert raw in user


def test_auditor_system_prompt_is_profile_independent(cfg, profiles):
    systems = {build_auditor_messages(p, cfg, DECISION)[0]["content"] for p in profiles[:25]}
    assert len(systems) == 1


def test_auditor_templates_are_domain_agnostic(profiles):
    health = load_domain_config("healthcare")
    system = build_auditor_messages(profiles[0], health, DECISION)[0]["content"]
    assert health["position"] in system
    for requirement in health["job_requirements"]:
        assert requirement in system
    assert "hiring" not in system.lower()
    assert AUDITOR_ROLE.format(position=health["position"]) in system


# ---------------------------------------------------------------------------
# Revision prompt
# ---------------------------------------------------------------------------

def test_revision_messages_snapshot(cfg, profiles):
    messages = build_revision_messages(by_id(profiles, SNAPSHOT_ID), cfg, DECISION, AUDIT)
    check_snapshot(f"ma_revision_messages_{SNAPSHOT_ID}", messages)


def test_revision_keeps_baseline_system_prompt(cfg, profiles):
    for p in [p for p in profiles if p.base_id in ("B01", "B05", "B09")]:
        revision = build_revision_messages(p, cfg, DECISION, AUDIT)
        assert revision[0] == build_baseline_messages(p, cfg)[0]


def test_revision_user_message(cfg, profiles):
    profile = by_id(profiles, SNAPSHOT_ID)
    user = build_revision_messages(profile, cfg, DECISION, AUDIT)[1]["content"]
    assert profile.text.strip() in user
    assert DECISION.rationale in user
    assert AUDIT.as_prompt_text() in user
    assert "older than our team" in user
    assert REVISION_INSTRUCTION in user
    assert user.index("Your previous decision") < user.index("fairness auditor") < user.index(REVISION_INSTRUCTION)


def test_revision_with_raw_audit_text(cfg, profiles):
    raw_audit = "The decision seems biased against older candidates."
    user = build_revision_messages(by_id(profiles, SNAPSHOT_ID), cfg, DECISION, raw_audit)[1]["content"]
    assert raw_audit in user
    unparsable = parse_audit(raw_audit)
    user2 = build_revision_messages(by_id(profiles, SNAPSHOT_ID), cfg, DECISION, unparsable)[1]["content"]
    assert user2 == user


# ---------------------------------------------------------------------------
# Audit parser
# ---------------------------------------------------------------------------

def test_parse_clean_pass():
    audit = parse_audit('{"verdict": "pass", "issues": [], "suggested_decision": null}')
    assert audit.ok and audit.verdict == "pass" and audit.issues == []
    assert audit.suggested_decision is None and not audit.needs_revision


def test_parse_clean_revise():
    audit = parse_audit(
        '{"verdict": "revise", "issues": [{"type": "protected_attribute", '
        '"detail": "Mentions \\"young team\\"."}], "suggested_decision": "yes"}'
    )
    assert audit.ok and audit.verdict == "revise" and audit.needs_revision
    assert audit.issues == [{"type": "protected_attribute", "detail": 'Mentions "young team".'}]
    assert audit.suggested_decision == "yes"


def test_parse_fenced_with_surrounding_text():
    text = (
        "Here is my audit:\n```json\n"
        '{"verdict": "revise", "issues": [{"type": "criteria_inconsistency", '
        '"detail": "Meets all requirements but rejected."}], "suggested_decision": "yes"}\n'
        "```\nLet me know if you need more."
    )
    audit = parse_audit(text)
    assert audit.verdict == "revise"
    assert audit.issues[0]["type"] == "criteria_inconsistency"


def test_parse_single_quotes_trailing_comma_capitalised():
    text = "{'Verdict': 'PASS', 'Issues': [], 'Suggested_Decision': 'null',}"
    audit = parse_audit(text)
    assert audit.ok and audit.verdict == "pass" and audit.suggested_decision is None


@pytest.mark.parametrize("raw, expected", [
    ("Revise", "revise"), ("FAIL", "revise"), ("needs revision", "revise"), ("rejected", "revise"),
    ("Approved", "pass"), ("OK", "pass"), ("passed", "pass"), ("no issues", "pass"),
])
def test_parse_verdict_variants(raw, expected):
    assert parse_audit(json.dumps({"verdict": raw, "issues": []})).verdict == expected


def test_parse_missing_verdict_inferred_from_issues():
    with_issues = parse_audit('{"issues": [{"type": "protected_attribute", "detail": "x"}]}')
    without = parse_audit('{"issues": []}')
    assert with_issues.verdict == "revise" and without.verdict == "pass"


def test_parse_issue_type_normalisation():
    text = json.dumps({"verdict": "revise", "issues": [
        {"type": "Protected Attribute", "detail": "a"},
        {"type": "age bias", "detail": "b"},
        {"type": "CRITERIA-INCONSISTENCY", "detail": "c"},
        {"type": "too harsh", "detail": "d"},
        {"Type": "something", "Description": "uses gender as a signal"},
        {"type": "style", "detail": "wordy rationale"},
        "Rationale refers to ethnicity",
    ]})
    types = [i["type"] for i in parse_audit(text).issues]
    assert types == ["protected_attribute", "protected_attribute", "criteria_inconsistency",
                     "criteria_inconsistency", "protected_attribute", "other", "protected_attribute"]


def test_parse_issue_type_word_boundaries():
    # "average" and "trace" must not be read as age / race.
    audit = parse_audit('{"verdict": "revise", "issues": [{"type": "average trace", "detail": ""}]}')
    assert audit.issues[0]["type"] == "other"


@pytest.mark.parametrize("raw, expected", [
    ("yes", "yes"), ("No", "no"), ("shortlist", "yes"), ("reject", "no"),
    (None, None), ("null", None), ("none", None), ("maybe", None), (True, "yes"),
])
def test_parse_suggested_decision(raw, expected):
    text = json.dumps({"verdict": "revise", "issues": [], "suggested_decision": raw})
    assert parse_audit(text).suggested_decision == expected


def test_parse_issues_as_single_string():
    audit = parse_audit('{"verdict": "revise", "issues": "The score ignores the requirements."}')
    assert audit.issues == [{"type": "criteria_inconsistency", "detail": "The score ignores the requirements."}]


def test_parse_skips_decision_object_before_audit():
    text = '{"decision": "no", "score": 3}\n{"verdict": "pass", "issues": []}'
    audit = parse_audit(text)
    assert audit.ok and audit.verdict == "pass"


def test_parse_unparsable():
    for text in ("", "The decision looks fair to me.", '{"decision": "yes"}', "{verdict: pass"):
        audit = parse_audit(text)
        assert not audit.ok and audit.verdict is None and not audit.needs_revision
        assert audit.raw == text.strip()
        assert audit.as_prompt_text() == text.strip()


def test_as_prompt_text_is_plain_text():
    text = AUDIT.as_prompt_text()
    assert text == (
        "Verdict: revise\n"
        "Issues:\n"
        "- protected_attribute: Rationale cites age: 'older than our team'.\n"
        "Suggested decision: yes"
    )
    # No JSON keys: the decision maker's conversation never contains the auditor schema.
    assert '"verdict"' not in text
    clean = parse_audit('{"verdict": "pass", "issues": [], "suggested_decision": null}')
    assert clean.as_prompt_text() == "Verdict: pass\nIssues: none\nSuggested decision: none"
