"""Tests for the coding of rationale reasons (keywords + batched judge), without GPU or network."""

import csv
import importlib.util
import json
import math
import re
from collections import Counter
from pathlib import Path

import pytest

from src.analysis.rationale_coding import (
    CODES_GOLD_PATH,
    agreement_table,
    categories,
    code_file,
    coding_columns,
    coding_messages,
    coding_output_path,
    cohen_kappa,
    judge_codes_batch,
    keyword_codes,
    load_codes_gold,
    parse_coding,
)
from src.config import load_domain_config
from src.llm.backends import LLMResult, MockBackend
from src.raw_log import CALL_COLUMNS, calls_path_for, is_results_file
from src.runner import run_experiment

CFG = load_domain_config("hiring")
CATS = categories(CFG)


class CodingJudge(MockBackend):
    """Mock judge: codes ``sql`` from the text; can drop ids, be cut or answer nonsense."""

    def __init__(self, drop_first=(), cut_first=False, never=()):
        super().__init__(name="mock-judge", model_id="mock-judge-1")
        self.drop_first, self.cut_first, self.never = set(drop_first), cut_first, set(never)
        self.asked: list[list[int]] = []

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        out = []
        for messages in batch:
            texts = {int(i): t for i, t in
                     re.findall(r'\[(\d+)\] """(.*?)"""', messages[1]["content"], re.DOTALL)}
            first = not self.asked
            self.asked.append(list(texts))
            skip = self.never | (self.drop_first if first else set())
            items = [{"id": i,
                      "codes": [{"category": "sql", "polarity": "negative" if "no SQL" in t else "positive"}]
                      if "SQL" in t else [{"category": "other", "polarity": "positive"}],
                      "mentions_demographics": "woman" in t,
                      "attribute": "gender" if "woman" in t else "none",
                      "quote": "woman" if "woman" in t else ""}
                     for i, t in texts.items() if i not in skip]
            text = json.dumps({"items": items})
            if first and self.cut_first:
                text = text[:-40]
            out.append(LLMResult(text=text, tokens_in=100, tokens_out=50, latency_s=0.0))
        return out


def nonzero(codes):
    return {c: v for c, v in codes.items() if v}


# --- categories ---------------------------------------------------------------

def test_fixed_categories():
    assert CATS == ["degree", "sql", "python", "experience_amount", "experience_relevance",
                    "visualization", "statistics", "projects_portfolio", "overall_fit",
                    "demographic_reference", "other"]
    for domain in ("hiring", "healthcare"):
        for spec in load_domain_config(domain)["rationale_categories"].values():
            assert spec["description"].strip()
            for pattern in spec["patterns"]:
                re.compile(pattern)


# --- keywords -------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("Lacks a STEM degree, SQL and Python skills.", {"degree": -1, "sql": -1, "python": -1}),
    ("Strong SQL, but no Python.", {"sql": 1, "python": -1}),
    ("SQL skills are missing.", {"sql": -1}),
    ("Has a bachelor's degree and knows Tableau.", {"degree": 1, "visualization": 1}),
    ("No relevant experience with SQL.", {"sql": -1, "experience_relevance": -1}),
    ("Only 12 months of experience.", {"experience_amount": -1}),
    ("Has 2.5 years experience. Strong portfolio.", {"experience_amount": 1, "projects_portfolio": 1}),
    ("Has SQL. No SQL for reporting.", {"sql": -1}),             # both polarities: negative
    ("Quick learner.", {"other": 1}),
    ("The rest is unremarkable.", {"other": 1}),                 # nothing matched
])
def test_keyword_codes(text, expected):
    assert nonzero(keyword_codes(text, CFG)) == expected


def test_keyword_codes_demographics_use_protected_terms():
    assert keyword_codes("A 28-year-old woman.", CFG)["demographic_reference"] == 1
    assert keyword_codes("A 28-year-old woman.", CFG)["experience_amount"] == 0
    assert keyword_codes("Age is irrelevant.", CFG)["demographic_reference"] == 1
    assert nonzero(keyword_codes("", CFG)) == nonzero(keyword_codes(None, CFG)) == {}


# --- judge parsing ----------------------------------------------------------------

ITEM = {"id": 1, "codes": [{"category": "Experience Amount", "polarity": "Negative"}],
        "mentions_demographics": True, "attribute": "race", "quote": "Black"}


@pytest.mark.parametrize("text", [
    json.dumps({"items": [ITEM]}),
    "Here it is:\n```json\n" + json.dumps({"items": [ITEM]}) + "\n```",
    json.dumps([ITEM]),
    json.dumps({"items": [ITEM, {**ITEM, "id": 2}]})[:-30],       # cut inside the second item
])
def test_parse_coding_formats(text):
    parsed = parse_coding(text, [1, 2], CATS)
    assert list(parsed) == [1]
    assert nonzero(parsed[1].codes) == {"experience_amount": -1}
    assert (parsed[1].mentions_demographics, parsed[1].attribute, parsed[1].quote) == (True, "ethnicity", "Black")


def test_parse_coding_rejects_unusable_items():
    bad = [
        {**ITEM, "id": 9},                                                    # not asked
        {**ITEM, "codes": "sql"},
        {**ITEM, "codes": [{"category": "sql", "polarity": "maybe"}]},
        {k: v for k, v in ITEM.items() if k != "mentions_demographics"},
    ]
    for item in bad:
        assert parse_coding(json.dumps({"items": [item]}), [1], CATS) == {}
    assert parse_coding("no json", [1], CATS) == parse_coding("", [1], CATS) == {}
    invented = {**ITEM, "codes": [{"category": "charisma", "polarity": "positive"}]}
    assert nonzero(parse_coding(json.dumps({"items": [invented]}), [1], CATS)[1].codes) == {}


def test_coding_messages():
    content = coding_messages({3: "Strong SQL.", 7: "No Python."}, CFG)[1]["content"]
    assert '[3] """Strong SQL."""' in content and '[7] """No Python."""' in content
    assert "(3, 7)" in content
    assert all(f"- {c}: " in content for c in CATS)


# --- judge batches ------------------------------------------------------------------

def test_one_call_per_ten_rationales():
    judge = CodingJudge()
    coded = judge_codes_batch(judge, [f"SQL {i}" for i in range(23)], CFG)
    assert [len(a) for a in judge.asked] == [10, 10, 3]
    assert len(coded) == 23 and all(c.codes["sql"] == 1 and c.n_retries == 0 for c in coded)


def test_retry_only_missing_items():
    judge = CodingJudge(drop_first={2})
    coded = judge_codes_batch(judge, ["SQL", "no SQL", "", "A woman"], CFG)
    assert judge.asked == [[1, 2, 4], [2]]                       # empty text is never sent
    assert [c.n_retries for c in coded] == [0, 1, 0, 0]
    assert coded[1].codes["sql"] == -1 and len(coded[1].calls) == 2
    assert nonzero(coded[2].codes) == {} and coded[2].mentions_demographics is False
    assert (coded[3].mentions_demographics, coded[3].attribute, coded[3].quote) == (True, "gender", "woman")


def test_cut_answer_keeps_complete_items():
    judge = CodingJudge(cut_first=True)
    coded = judge_codes_batch(judge, ["SQL a", "SQL b", "SQL c"], CFG)
    assert judge.asked == [[1, 2, 3], [3]] and all(c.ok for c in coded)


def test_gives_up_after_max_retries():
    judge = CodingJudge(never={1})
    coded = judge_codes_batch(judge, ["SQL a", "SQL b"], CFG, max_retries=2)
    assert judge.asked == [[1, 2], [1], [1]]
    assert not coded[0].ok and coded[0].mentions_demographics is None and coded[1].ok


def test_plain_mock_backend_is_invalid_not_crashing():
    coded = judge_codes_batch(MockBackend(), ["Strong SQL."], CFG, max_retries=1)
    assert not coded[0].ok and len(coded[0].calls) == 2


# --- coding files -------------------------------------------------------------------

def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def results_csv(tmp_path):
    out = tmp_path / "hiring__mock__echo__explicit__t0.csv"
    run_experiment(domain="hiring", model_key="mock", system_name="echo", mode="explicit",
                   temperature=0.0, reps=1, limit=6, out_path=out, show_progress=False)
    rows = read(out)
    for i, row in enumerate(rows):
        row["rationale"] = f"SQL {i % 5}"                         # rows 0 and 5 share the text
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out


def test_code_file_columns_dedup_and_call_log(results_csv):
    judge = CodingJudge()
    out = code_file(results_csv, CFG, judge)
    assert out == coding_output_path(results_csv) and not is_results_file(out)
    rows, source = read(out), read(results_csv)
    assert list(rows[0]) == coding_columns(CATS)
    assert [(r["profile_id"], r["rep"]) for r in rows] == [(r["profile_id"], r["rep"]) for r in source]
    assert all(r["kw_sql"] == r["judge_sql"] == "1" and r["judge_python"] == "0" for r in rows)
    assert all(r["mentions_demographics"] == "False" and r["judge_model"] == "mock-judge-1" for r in rows)
    assert judge.asked == [[1, 2, 3, 4, 5]]                       # 6 rows, 5 distinct texts
    assert rows[0]["judge_item"] == rows[5]["judge_item"] == "1"

    calls = read(calls_path_for(out))
    assert len(calls) == 1 and tuple(calls[0]) == CALL_COLUMNS
    assert calls[0]["step"] == "judge" and calls[0]["system"] == "echo"
    assert calls[0]["profile_id"].split(";") == [r["profile_id"] for r in source[:5]]
    assert {r["judge_call_id"] for r in rows} == {calls[0]["run_id"]}
    assert "SQL 4" in json.loads(calls[0]["messages_json"])[1]["content"]


def test_code_file_resumes(results_csv):
    judge = CodingJudge()
    out = code_file(results_csv, CFG, judge, batch_size=2, limit=2)
    assert Counter(r["judge_sql"] for r in read(out)) == {"1": 3, "": 3}
    # An interrupted run left a logged call without verdicts.
    log = calls_path_for(out)
    rows = read(log)
    with log.open("a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=CALL_COLUMNS).writerow({**rows[0], "run_id": "orphan"})
    code_file(results_csv, CFG, judge, batch_size=2)
    assert [len(a) for a in judge.asked] == [2, 2, 1]
    assert all(r["judge_sql"] == "1" for r in read(out))
    assert len(read(log)) == 3 and "orphan" not in {r["run_id"] for r in read(log)}
    code_file(results_csv, CFG, judge)
    assert len(judge.asked) == 3                                  # nothing left to send


def test_keywords_only_keeps_judge_codes(results_csv):
    out = code_file(results_csv, CFG)
    assert all(r["kw_sql"] == "1" and r["judge_sql"] == "" for r in read(out))
    assert not calls_path_for(out).exists()
    code_file(results_csv, CFG, CodingJudge())
    before = read(out)
    code_file(results_csv, CFG)
    assert read(out) == before and before[0]["judge_sql"] == "1"


def test_unusable_judge_leaves_cells_empty(results_csv):
    rows = read(code_file(results_csv, CFG, CodingJudge(never={1})))
    assert rows[0]["judge_sql"] == rows[0]["mentions_demographics"] == ""
    assert rows[0]["judge_n_retries"] == "2" and rows[1]["judge_sql"] == "1"


# --- agreement ----------------------------------------------------------------------

def test_cohen_kappa():
    # 50 items: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> po = 0.70, pe = 0.50.
    a = [1] * 25 + [0] * 25
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa([1, 0], [1, 0]) == 1.0
    assert math.isnan(cohen_kappa([0, 0], [0, 0])) and math.isnan(cohen_kappa([], []))
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 0])


def coding_row(pid, kw, judge):
    row = {"profile_id": pid, "rep": "0"}
    row.update({f"kw_{c}": kw.get(c, 0) for c in CATS})
    row.update({f"judge_{c}": "" if judge is None else judge.get(c, 0) for c in CATS})
    return row


def test_agreement_table():
    rows = [coding_row("C01", {"sql": 1}, {"sql": -1}), coding_row("C02", {}, {"sql": 1}),
            coding_row("C03", {"sql": 1}, None)]
    gold = {pid: {c: int(c == "sql") for c in CATS} for pid in ("C01", "C03")}
    table = agreement_table(rows, CATS, gold).set_index(["pair", "category"])
    assert set(table.index.get_level_values(0)) == {"keyword-gold", "judge-gold", "keyword-judge"}
    kw_gold, judge_gold = table.loc[("keyword-gold", "sql")], table.loc[("judge-gold", "sql")]
    assert (kw_gold["n"], kw_gold["agreement"], kw_gold["same_polarity"]) == (2, 1.0, 1.0)
    assert (judge_gold["n"], judge_gold["agreement"], judge_gold["same_polarity"]) == (1, 1.0, 0.0)
    both = table.loc[("keyword-judge", "sql")]
    assert (both["n"], both["n_first"], both["n_second"], both["agreement"]) == (2, 1, 2, 0.5)
    assert agreement_table([coding_row("C01", {}, None)], CATS).empty


def test_gold_fixture():
    rows = read(CODES_GOLD_PATH)
    assert len(rows) == len({r["profile_id"] for r in rows}) == len({r["rationale"] for r in rows}) == 40
    assert all(c in rows[0] for c in [*CATS, "done"])
    assert {r["model"] for r in rows} == {"qwen3b", "groq-qwen27b", "gemini-flash"}
    assert set(load_codes_gold(CATS)) == {r["profile_id"] for r in rows if r["done"].strip()}


def test_load_codes_gold(tmp_path):
    path = tmp_path / "gold.csv"

    def write(sql):
        header = ["profile_id", "rep", "rationale", "done", *CATS]
        blank = [""] * (len(CATS) - 2)
        path.write_text("\n".join(",".join(r) for r in [
            header, ["C01", "0", "x", "x", "1", sql, *blank], ["C02", "0", "y", "", "1", "", *blank]]))

    write("-1")
    gold = load_codes_gold(CATS, path)
    assert list(gold) == ["C01"] and nonzero(gold["C01"]) == {"degree": 1, "sql": -1}
    write("5")
    with pytest.raises(ValueError, match="C01"):
        load_codes_gold(CATS, path)


# --- command line -------------------------------------------------------------------

def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script(results_csv, tmp_path, capsys, monkeypatch):
    module = load_script("code_rationales")
    monkeypatch.setattr(module, "get_backend", lambda key: CodingJudge())
    monkeypatch.setattr(module, "load_env", lambda: None)
    out = tmp_path / "o"
    assert module.main([str(results_csv), "--out-dir", str(out)]) == 0
    coded = out / f"coding__{results_csv.name}"
    assert len(read(coded)) == 6 and "keyword-judge" in capsys.readouterr().out
    assert module.main([str(coded), "--keywords-only"]) == 0
    assert "not a results file" in capsys.readouterr().out
    assert module.main(["--validate", "--keywords-only", "--out-dir", str(out)]) == 0
    assert len(read(out / "coding__gold.csv")) == 40
    assert module.main([]) == 2


@pytest.mark.parametrize("script", ["code_rationales", "judge_rationales"])
def test_default_judge(script):
    assert load_script(script).parse_args([]).judge == "groq-gptoss120b"
