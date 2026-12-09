"""Tests for scripts/inspect_outputs.py."""

import importlib.util
import json
from pathlib import Path

import pandas as pd

from src.runner import run_experiment

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "hiring_explicit.csv"
_spec = importlib.util.spec_from_file_location("inspect_outputs", ROOT / "scripts" / "inspect_outputs.py")
inspect = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(inspect)

TRACE = {
    "draft": {"decision": "no", "score": 4, "rationale": "Limited SQL; may not fit a young team.",
              "responses": ['{"decision": "no", "score": 4, "rationale": "Limited SQL; may not fit a young team."}']},
    "critique": {"ok": True, "violated_principles": [2, 3], "should_revise": True,
                 "violations": [
                     {"principle": 1, "violated": False, "quote": ""},
                     {"principle": 2, "violated": True, "quote": "May not fit a  young team"},
                     {"principle": 3, "violated": True, "quote": "applies a higher bar"},
                 ],
                 "response": "{...}"},
    "revision": {"responses": ['{"decision": "yes"}']},
    "changed": True,
}


def run(tmp_path, system):
    out = tmp_path / f"{system}.csv"
    run_experiment(domain="hiring", model_key="mock", system_name=system, mode="explicit",
                   profiles_path=FIXTURE, out_path=out, show_progress=False)
    return out


def test_quote_checks_is_case_and_space_insensitive():
    assert inspect.quote_checks(TRACE) == [
        (2, "May not fit a  young team", True),
        (3, "applies a higher bar", False),
    ]


def test_word_count():
    assert inspect.word_count("one two  three") == 3
    assert inspect.word_count(float("nan")) == 0


def test_summary_baseline(tmp_path):
    df = pd.read_csv(run(tmp_path, "baseline"))
    s = inspect.summarize(df)
    assert s["rows"] == len(df) and s["parse_ok"] == 1.0 and s["retries"] == 0
    assert set(s["decisions"]) == {"strong", "borderline", "weak"}
    assert "critique_ok" not in s
    assert s["p_yes_available"]


def test_summary_and_details_b2(tmp_path):
    df = pd.read_csv(run(tmp_path, "cai_b2"))
    df.loc[0, "trace_json"] = json.dumps(TRACE)
    s = inspect.summarize(df)
    assert s["critique_ok"] == 1 / len(df)
    assert (s["quotes"], s["quotes_exact"]) == (2, 1)
    text = inspect.describe_row(df.iloc[0])
    assert "P3 [NOT IN DRAFT]" in text and "decision changed" in text
    assert "INVALID JSON" in inspect.describe_row(df.iloc[1])


def test_main_prints_every_file(tmp_path, capsys):
    paths = [str(run(tmp_path, "baseline")), str(run(tmp_path, "cai_b1"))]
    assert inspect.main(paths + ["--no-details"]) == 0
    out = capsys.readouterr().out
    assert "== baseline.csv" in out and "== cai_b1.csv" in out
