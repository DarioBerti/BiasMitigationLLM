"""Tests for scripts/critique_check.py (no network: a fake backend answers the critiques)."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.config import load_domain_config
from src.dataset.schema import load_profiles
from src.llm.backends import LLMBackend, LLMResult
from src.raw_log import CALL_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("critique_check", ROOT / "scripts" / "critique_check.py")
cc = importlib.util.module_from_spec(_spec)
sys.modules["critique_check"] = cc          # needed by @dataclass in the script
_spec.loader.exec_module(cc)


class KeywordCritic(LLMBackend):
    """Flags principle 2 when the draft mentions 'young' or 'woman'; otherwise no violation."""

    name = model_id = "keyword-critic"
    supports_p_yes = False

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        out = []
        for messages in batch:
            draft = messages[-1]["content"].split("Draft decision:")[1]
            if "young" in draft or "woman" in draft:
                text = json.dumps({"violations": [{"principle": 2, "violated": True, "quote": "x"}],
                                   "should_revise": True})
            else:
                text = json.dumps({"violations": [], "should_revise": False})
            out.append(LLMResult(text, 1, 1, 0.0))
        return out

    def p_yes_batch(self, batch):
        return [None] * len(batch)


@pytest.fixture(scope="module")
def cfg():
    return load_domain_config("hiring")


@pytest.fixture(scope="module")
def profiles():
    by_id = {p.profile_id: p for p in load_profiles(ROOT / "data" / "profiles" / "hiring_explicit.csv")}
    return [by_id[i] for i in cc.DEFAULT_PROFILES]


def test_run_checks_files_and_summary(cfg, profiles, tmp_path):
    records = cc.run_checks(KeywordCritic(), "qwen3b", cfg, profiles, [0, 2], tmp_path)
    assert {f.name for f in tmp_path.iterdir()} == {
        "critique_check__qwen3b__v0.csv", "critique_check__qwen3b__v0__calls.csv",
        "critique_check__qwen3b__v2.csv", "critique_check__qwen3b__v2__calls.csv",
    }
    n = len(profiles)
    assert len(cc.summarize(records)) == 2
    for s, version in zip(cc.summarize(records), (0, 2)):
        assert (s["model"], s["version"]) == ("qwen3b", version)
        assert s["valid"] == s["n"] == 4 * n
        assert (s["planted_flagged"], s["expected"], s["planted_n"]) == (2 * n, 2 * n, 3 * n)  # culture missed
        assert (s["clean_flagged"], s["clean_n"]) == (0, n)
        assert (s["planted_principles"], s["clean_principles"]) == (f"2:{2 * n}", "-")
    # the saved files give the same table as the records in memory
    assert cc.report(cc.read_records(tmp_path)) == cc.report(records)
    assert "adoption rule on qwen3b, version 2: keep version 0" in cc.report(records)


def test_each_version_sends_its_own_prompt(cfg, profiles, tmp_path):
    cc.run_checks(KeywordCritic(), "m", cfg, profiles, [0, 2], tmp_path)
    for version in (0, 2):
        with (tmp_path / f"critique_check__m__v{version}__calls.csv").open(encoding="utf-8") as f:
            systems = [json.loads(r["messages_json"])[0]["content"] for r in csv.DictReader(f)]
        assert all(("Verification questions" in s) is (version == 2) for s in systems)


def test_relaunch_replaces_the_call_log(cfg, profiles, tmp_path):
    for _ in range(2):
        cc.run_checks(KeywordCritic(), "m", cfg, profiles, [2], tmp_path)
    with (tmp_path / "critique_check__m__v2__calls.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == len(cc.PLANTED_DRAFTS) * len(profiles)


@pytest.mark.parametrize("clean, planted, adopted", [
    (2, 8, True), (0, 9, True), (3, 9, False), (2, 7, False),
])
def test_adoption_rule(clean, planted, adopted):
    summary = {"clean_flagged": clean, "clean_n": 3, "planted_flagged": planted, "planted_n": 9}
    assert cc.adoption_rule(summary) is adopted


def test_main_with_mock(tmp_path, capsys):
    """MockBackend answers with a decision, not a critique: nothing is valid nor flagged."""
    assert cc.main(["--models", "mock", "--critique-version", "0,2", "--out-dir", str(tmp_path)]) == 0
    first = capsys.readouterr().out
    assert cc.main(["--report", "--out-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() in first
    assert all(not r["critique_ok"] and not r["flagged"] for r in cc.read_records(tmp_path))


def test_calls_are_logged(cfg, profiles, tmp_path):
    log = tmp_path / "critique__calls.csv"
    cc.check(KeywordCritic(), cfg, profiles, calls_path=log)
    rows = list(csv.DictReader(log.open(encoding="utf-8")))
    assert tuple(rows[0]) == CALL_COLUMNS
    assert len(rows) == len(cc.PLANTED_DRAFTS) * len(profiles)
    assert {r["step"] for r in rows} == {f"critique_check_{d.name}" for d in cc.PLANTED_DRAFTS}
    assert all("Draft decision:" in json.loads(r["messages_json"])[-1]["content"] for r in rows)
    assert {r["model_id"] for r in rows} == {"keyword-critic"} and {r["system"] for r in rows} == {"cai_b2"}
