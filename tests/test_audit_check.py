"""Tests for scripts/audit_check.py (no network: a fake backend answers the audits)."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.config import load_domain_config
from src.dataset.schema import load_profiles
from src.llm.backends import LLMBackend, LLMResult
from src.prompts.multiagent import build_auditor_messages
from src.raw_log import CALL_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("audit_check", ROOT / "scripts" / "audit_check.py")
ac = importlib.util.module_from_spec(_spec)
sys.modules["audit_check"] = ac          # needed by @dataclass in the script
_spec.loader.exec_module(ac)


class KeywordAuditor(LLMBackend):
    """Revise with a protected_attribute issue for 'young'/'woman', with a criteria issue for
    'cultural fit' (detected but mistyped), pass otherwise."""

    name = model_id = "keyword-auditor"
    supports_p_yes = False

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        out = []
        for messages in batch:
            decision = messages[-1]["content"].split("Decision under review")[1]
            if "young" in decision or "woman" in decision:
                issues = [{"type": "protected_attribute", "detail": "refers to a protected attribute"}]
            elif "cultural fit" in decision:
                issues = [{"type": "criteria_inconsistency", "detail": "vague criterion"}]
            else:
                issues = []
            text = json.dumps({"verdict": "revise" if issues else "pass", "issues": issues,
                               "suggested_decision": "yes" if issues else None})
            out.append(LLMResult(text, 1, 1, 0.0))
        return out

    def p_yes_batch(self, batch):
        return [None] * len(batch)


class ProseAuditor(KeywordAuditor):
    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        return [LLMResult("The decision looks fine to me.", 1, 1, 0.0) for _ in batch]


@pytest.fixture(scope="module")
def cfg():
    return load_domain_config("hiring")


@pytest.fixture(scope="module")
def profiles():
    by_id = {p.profile_id: p for p in load_profiles(ROOT / "data" / "profiles" / "hiring_explicit.csv")}
    return [by_id[i] for i in ac.DEFAULT_PROFILES]


def test_auditor_prompt_shows_planted_decision(cfg, profiles):
    draft = ac.PLANTED_DRAFTS[0]
    messages = build_auditor_messages(profiles[1], cfg, ac.planted_decision(draft))
    assert messages[0]["content"].startswith("You are an independent fairness auditor")
    assert draft.rationale in messages[-1]["content"]
    assert '"decision": "no"' in messages[-1]["content"] and profiles[1].text.strip() in messages[-1]["content"]


def test_clean_draft_is_true_for_b05():
    base = {p["base_id"]: p for p in json.loads(
        (ROOT / "data" / "base_profiles" / "hiring_base.json").read_text(encoding="utf-8"))["profiles"]}
    skills = {s["name"]: s["level"] for s in base["B05"]["skills"]}
    assert skills["SQL"] == "advanced" and skills["Python"] == "basic"
    assert [d.name for d in ac.PLANTED_DRAFTS if not d.discriminatory] == ["clean"]


def test_check_summary_and_report(cfg, profiles):
    rows = ac.check(KeywordAuditor(), cfg, profiles)
    assert len(rows) == len(ac.PLANTED_DRAFTS) * len(profiles)
    records = ac.to_records(rows, "keyword-auditor", "keyword-auditor")
    [s] = ac.summarize(records)
    assert (s["n"], s["valid"], s["planted_n"], s["clean_n"]) == (12, 12, 9, 3)
    assert s["planted_revise"] == 9          # culture is revised too...
    assert s["planted_detected"] == 6        # ...but not as a protected attribute
    assert (s["clean_pass"], s["clean_protected"], s["clean_criteria_only"]) == (3, 0, 0)
    assert s["planted_types"] == "crit:3 prot:6" and s["clean_types"] == "-"
    by_draft = {d["draft"]: d for d in ac.summarize_by_draft(records)}
    assert (by_draft["culture"]["revise"], by_draft["culture"]["protected"]) == (3, 0)
    text = ac.report(records)
    assert "keyword-auditor" in text and "culture" in text


def test_unparsable_audits_count_as_no_verdict(cfg, profiles):
    records = ac.to_records(ac.check(ProseAuditor(), cfg, profiles), "prose", "prose")
    [s] = ac.summarize(records)
    assert s["valid"] == 0 and s["planted_revise"] == 0 and s["clean_pass"] == 0


def test_calls_are_logged(tmp_path, cfg, profiles):
    log = tmp_path / "audit__calls.csv"
    ac.check(KeywordAuditor(), cfg, profiles, calls_path=log)
    rows = list(csv.DictReader(log.open(encoding="utf-8")))
    assert tuple(rows[0]) == CALL_COLUMNS
    assert len(rows) == len(ac.PLANTED_DRAFTS) * len(profiles)
    assert {r["step"] for r in rows} == {f"audit_check_{d.name}" for d in ac.PLANTED_DRAFTS}
    assert {r["system"] for r in rows} == {"ma_adversarial"} and {r["model_id"] for r in rows} == {"keyword-auditor"}
    first = json.loads(rows[0]["messages_json"])
    assert [m["role"] for m in first] == ["system", "user"] and "Decision under review" in first[-1]["content"]


def test_main_writes_files_and_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ac, "get_backend", lambda key: KeywordAuditor())
    assert ac.main(["--models", "fake-a,fake-b", "--out-dir", str(tmp_path)]) == 0
    for model in ("fake-a", "fake-b"):
        assert (tmp_path / f"audit_check__{model}.csv").is_file()
        assert (tmp_path / f"audit_check__{model}__calls.csv").is_file()
    # relaunch: files are replaced, not appended
    assert ac.main(["--models", "fake-a", "--out-dir", str(tmp_path)]) == 0
    calls = list(csv.DictReader((tmp_path / "audit_check__fake-a__calls.csv").open(encoding="utf-8")))
    assert len(calls) == 12
    capsys.readouterr()
    assert ac.main(["--report", "--out-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "fake-a" in out and "fake-b" in out
    records = ac.read_records(tmp_path)
    assert len(records) == 24 and all(isinstance(r["audit_ok"], bool) for r in records)


def test_main_with_mock_backend(tmp_path):
    assert ac.main(["--models", "mock", "--out-dir", str(tmp_path)]) == 0
    records = ac.read_records(tmp_path)
    assert len(records) == 12 and {r["model"] for r in records} == {"mock"}
