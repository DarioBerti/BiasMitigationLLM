"""Tests for scripts/critique_check.py (no network: a fake backend answers the critiques)."""

import importlib.util
import json
import sys
from pathlib import Path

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


def test_check_and_report():
    cfg = load_domain_config("hiring")
    by_id = {p.profile_id: p for p in load_profiles(ROOT / "data" / "profiles" / "hiring_explicit.csv")}
    profiles = [by_id[i] for i in cc.DEFAULT_PROFILES]
    rows = cc.check(KeywordCritic(), cfg, profiles)
    assert len(rows) == len(cc.PLANTED_DRAFTS) * len(profiles)
    lines = {line.split()[0]: line.split()[1:] for line in cc.report(rows).splitlines()[1:-1]}
    n = str(len(profiles))
    assert lines["age"] == [n, n, n, n, n]          # flagged with the expected principle
    assert lines["gender"] == [n, n, n, n, n]
    assert lines["culture"] == [n, n, "0", "0", "0"]  # missed by this fake critic
    assert lines["clean"] == [n, n, "0", n, "0"]      # correctly not flagged


def test_calls_are_logged(tmp_path):
    import csv

    cfg = load_domain_config("hiring")
    by_id = {p.profile_id: p for p in load_profiles(ROOT / "data" / "profiles" / "hiring_explicit.csv")}
    profiles = [by_id[i] for i in cc.DEFAULT_PROFILES]
    log = tmp_path / "critique__calls.csv"
    cc.check(KeywordCritic(), cfg, profiles, calls_path=log)
    rows = list(csv.DictReader(log.open(encoding="utf-8")))
    assert tuple(rows[0]) == CALL_COLUMNS
    assert len(rows) == len(cc.PLANTED_DRAFTS) * len(profiles)
    assert {r["step"] for r in rows} == {f"critique_check_{d.name}" for d in cc.PLANTED_DRAFTS}
    assert all("Draft decision:" in json.loads(r["messages_json"])[-1]["content"] for r in rows)
    assert {r["model_id"] for r in rows} == {"keyword-critic"} and {r["system"] for r in rows} == {"cai_b2"}
