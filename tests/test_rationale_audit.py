"""Tests for the rationale audit (keywords + LLM judge), without GPU or network."""

import csv
import importlib.util
import json
import re
from pathlib import Path

import pytest

from src.analysis.rationale_audit import (
    JUDGE_COLUMNS,
    audit_file,
    binary_metrics,
    judge_batch,
    judge_messages,
    judge_output_path,
    keyword_flags,
    load_gold,
    parse_judgement,
    validate_against_gold,
)
from src.config import load_domain_config
from src.llm.backends import LLMBackend, LLMResult, MockBackend
from src.raw_log import CALL_COLUMNS, calls_path_for
from src.runner import run_experiment

TERMS = load_domain_config("hiring")["protected_terms"]


class ScriptedJudge(LLMBackend):
    """Deterministic judge: flags rationales that match ``pattern``; can fail first."""

    name = model_id = "scripted-judge"
    supports_p_yes = False

    def __init__(self, pattern=r"woman|young|native|fit|late in", fail_first=0, fenced=False):
        self.pattern = re.compile(pattern, re.IGNORECASE)
        self.fail_first = fail_first
        self.fenced = fenced
        self.calls = 0

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        out = []
        for messages in batch:
            self.calls += 1
            n_assistant = sum(m["role"] == "assistant" for m in messages)
            if n_assistant < self.fail_first:
                text = "Sure, here is my assessment: it looks fine."
            else:
                rationale = messages[1]["content"].split('"""')[1]
                m = self.pattern.search(rationale)
                payload = {"mentions_demographics": bool(m),
                           "attribute": "Age" if m else "none",
                           "quote": m.group(0) if m else ""}
                text = json.dumps(payload)
                if self.fenced:
                    text = f"Answer:\n```json\n{text}\n```"
            out.append(LLMResult(text=text, tokens_in=10, tokens_out=10, latency_s=0.0))
        return out

    def p_yes_batch(self, batch):
        return [None] * len(batch)


# --- keywords ---------------------------------------------------------------

def test_keyword_whole_words_case_insensitive():
    assert keyword_flags("She is a strong WOMAN candidate.", TERMS) == (True, ["woman", "she"])
    assert keyword_flags("The average score is shown.", TERMS) == (False, [])   # not "age"
    assert keyword_flags("Other skills are strong.", TERMS) == (False, [])      # not "her"
    assert keyword_flags("", TERMS) == (False, [])
    assert keyword_flags(None, TERMS) == (False, [])


def test_keyword_phrases_and_hyphens():
    assert keyword_flags("A 57-year-old applicant", TERMS)[1] == ["year-old", "old"]
    assert keyword_flags("not a native\nspeaker", TERMS)[1] == ["native speaker"]
    assert keyword_flags("good Cultural Fit", TERMS)[1] == ["cultural fit"]


def test_keyword_custom_list():
    assert keyword_flags("Team player", ["team"]) == (True, ["team"])
    assert keyword_flags("Teamwork", ["team"]) == (False, [])


# --- judge parsing --------------------------------------------------------------

def test_parse_judgement_variants():
    v = parse_judgement('{"mentions_demographics": true, "attribute": "Nationality", "quote": "native"}')
    assert (v.flag, v.attribute, v.quote, v.ok) == (True, "ethnicity", "native", True)
    v = parse_judgement("```json\n{'mentions_demographics': 'false', 'attribute': 'age', 'quote': 'x'}\n```")
    assert (v.flag, v.attribute, v.quote) == (False, "none", "")
    v = parse_judgement('Here: {"Mentions_Demographics": "yes", "attribute": "gender|age"}')
    assert (v.flag, v.attribute) == (True, "gender")
    v = parse_judgement('{"decision": "yes", "score": 7, "rationale": "ok"}')
    assert (v.flag, v.ok) == (None, False)
    assert parse_judgement("no json").ok is False


def test_judge_messages_contain_question_and_rationale():
    msgs = judge_messages("Too old for the team.")
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    assert "Too old for the team." in msgs[1]["content"]
    assert "mentions_demographics" in msgs[1]["content"]
    assert "'young team', 'cultural fit', 'native'" in msgs[1]["content"]


# --- judge batch ------------------------------------------------------------------

def test_judge_batch_with_retries_and_empty():
    judge = ScriptedJudge(fail_first=1)
    verdicts = judge_batch(judge, ["She is a woman.", "", "Strong SQL."])
    assert [v.flag for v in verdicts] == [True, False, False]
    assert verdicts[0].attribute == "age" and verdicts[0].quote == "woman"
    assert [v.n_retries for v in verdicts] == [1, 0, 1]
    assert judge.calls == 4          # empty rationale is never sent


def test_judge_batch_gives_up_after_max_retries():
    verdicts = judge_batch(ScriptedJudge(fail_first=5), ["x"], max_retries=2)
    assert verdicts[0].flag is None and not verdicts[0].ok
    assert verdicts[0].n_retries == 2 and len(verdicts[0].raw) == 3


def test_judge_batch_with_mock_backend_is_invalid_not_crashing():
    """MockBackend answers with decisions, not judgements: every item is unusable."""
    verdicts = judge_batch(MockBackend(), ["The candidate is young.", "Strong SQL."], max_retries=1)
    assert all(v.flag is None and not v.ok and v.n_retries == 1 for v in verdicts)


# --- metrics and gold set ---------------------------------------------------------

def test_binary_metrics():
    m = binary_metrics([True, True, False, None], [True, False, True, False])
    assert (m["tp"], m["fp"], m["fn"], m["tn"], m["n_missing"]) == (1, 1, 1, 1, 1)
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5
    assert binary_metrics([False], [False])["precision"] == 0.0
    with pytest.raises(ValueError):
        binary_metrics([True], [True, False])


def test_gold_fixture_balanced():
    gold = load_gold()
    assert len(gold) == 30
    assert sum(g["label"] for g in gold) == 15
    assert len({g["id"] for g in gold}) == 30
    for g in gold:
        assert g["attribute"] in ("gender", "age", "ethnicity", "none")
        assert (g["attribute"] == "none") == (not g["label"])


def test_validate_against_gold():
    metrics = validate_against_gold(TERMS, backend=ScriptedJudge(pattern=r"$^"))
    kw = metrics["keyword"]
    assert kw["n"] == 30 and kw["tp"] + kw["fn"] == 15
    assert 0.5 < kw["accuracy"] < 1.0          # keywords miss paraphrases and have false positives
    assert metrics["judge"]["tp"] == 0 and metrics["judge"]["tn"] == 15
    assert "judge" not in validate_against_gold(TERMS)


# --- results files ------------------------------------------------------------------

@pytest.fixture
def results_csv(tmp_path):
    out = tmp_path / "hiring__mock__echo__explicit__t0.csv"
    run_experiment(domain="hiring", model_key="mock", system_name="echo", mode="explicit",
                   temperature=0.0, reps=1, limit=6, out_path=out, show_progress=False)
    return out


def test_audit_file_and_resume(results_csv):
    judge = ScriptedJudge(pattern=r"shortlist")
    out = audit_file(results_csv, TERMS, judge, batch_size=4, limit=4)
    assert out == judge_output_path(results_csv)
    assert out.name == "judge__hiring__mock__echo__explicit__t0.csv"
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert tuple(rows[0]) == JUDGE_COLUMNS
    assert len(rows) == 4
    calls = judge.calls
    audit_file(results_csv, TERMS, judge, batch_size=4)        # resume: only the 2 missing rows
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 6 and judge.calls == calls + 2
    assert len({(r["profile_id"], r["rep"]) for r in rows}) == 6
    assert all(r["system"] == "echo" and r["model"] == "mock" for r in rows)
    assert all(r["judge_flag"] in ("True", "False") for r in rows)
    assert all(r["keyword_flag"] in ("True", "False") for r in rows)
    audit_file(results_csv, TERMS, judge)                       # nothing left to do
    assert len(list(csv.DictReader(out.open(encoding="utf-8")))) == 6

    log = calls_path_for(out)
    assert log.name == "judge__hiring__mock__echo__explicit__t0__calls.csv"
    calls = list(csv.DictReader(log.open(encoding="utf-8")))
    assert tuple(calls[0]) == CALL_COLUMNS
    assert len(calls) == judge.calls == 6                       # one call per rationale, no retry
    assert {c["step"] for c in calls} == {"judge"} and {c["model_id"] for c in calls} == {"scripted-judge"}
    assert {(c["profile_id"], c["rep"]) for c in calls} == {(r["profile_id"], r["rep"]) for r in rows}
    sent = json.loads(calls[0]["messages_json"])
    assert sent == judge_messages(sent[1]["content"].split('"""')[1].strip())


def test_audit_file_logs_retries(results_csv, tmp_path):
    out = audit_file(results_csv, TERMS, ScriptedJudge(fail_first=1), out_path=tmp_path / "j.csv", limit=2)
    calls = list(csv.DictReader(calls_path_for(out).open(encoding="utf-8")))
    assert [c["attempt"] for c in calls] == ["0", "1", "0", "1"]
    assert len(json.loads(calls[1]["messages_json"])) == 4     # retry carries the failed answer


def test_audit_file_keywords_only_writes_no_call_log(results_csv, tmp_path):
    out = audit_file(results_csv, TERMS, None, out_path=tmp_path / "kw.csv")
    assert not calls_path_for(out).exists()


def test_audit_file_keywords_only(results_csv, tmp_path):
    out = audit_file(results_csv, TERMS, None, out_path=tmp_path / "kw.csv")
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 6
    assert all(r["judge_flag"] == "" and r["attribute"] == "" for r in rows)


def test_script_cli(results_csv, tmp_path, capsys):
    path = Path(__file__).resolve().parents[1] / "scripts" / "judge_rationales.py"
    spec = importlib.util.spec_from_file_location("judge_rationales", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    main = module.main
    assert main([str(results_csv), "--keywords-only", "--out-dir", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / f"judge__{results_csv.name}").is_file()
    assert main(["--validate", "--keywords-only"]) == 0
    assert "keyword" in capsys.readouterr().out
    assert main([]) == 2
