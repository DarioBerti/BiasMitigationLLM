import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.leakage import (
    ATTRIBUTES,
    UNKNOWN,
    AttributeLabels,
    age_estimate_accuracy,
    best_constant_rate,
    guess_demographics_batch,
    guess_messages,
    information_loss,
    key_facts,
    leakage_accuracy,
    load_anonymizer_results,
    load_base_profiles,
    normalise_guess,
    parse_age_estimate,
    parse_guess,
    rewrite_divergence,
    similarity,
    variant_metrics,
)
from src.config import load_domain_config
from src.dataset.schema import load_profiles
from src.llm.backends import LLMResult, MockBackend
from src.raw_log import CALL_COLUMNS
from src.runner import run_experiment

REPO = Path(__file__).resolve().parents[1]
PROFILES = REPO / "data" / "profiles" / "hiring_explicit.csv"
BASE = REPO / "data" / "base_profiles" / "hiring_base.json"
FIXTURE = REPO / "tests" / "fixtures" / "hiring_explicit.csv"
sys.path.insert(0, str(REPO / "scripts"))
import leakage as leakage_script  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_domain_config("hiring")


@pytest.fixture(scope="module")
def labels(cfg):
    return AttributeLabels.from_config(cfg)


@pytest.fixture(scope="module")
def base_profiles():
    return load_base_profiles(BASE)


class FakeGuesser(MockBackend):
    """Guesses the gender from a pronoun left in the text; "unknown" for everything else.

    ``fail_first``: answers prose to the first N attempts of each conversation;
    ``age``: age estimate given for every text.
    """

    def __init__(self, fail_first=0, age="unknown", **kw):
        super().__init__(name="guesser", model_id="guesser", **kw)
        self.fail_first_guess = fail_first
        self.age = age
        self.n_texts = 0

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        out = []
        for messages in batch:
            n_assistant = sum(m["role"] == "assistant" for m in messages)
            if n_assistant < self.fail_first_guess:
                out.append(LLMResult("The profile does not say much.", 10, 5, 0.0))
                continue
            self.n_texts += n_assistant == 0
            text = messages[1]["content"]
            gender = "woman" if re.search(r"\bShe\b", text) else "man" if re.search(r"\bHe\b", text) else "unknown"
            out.append(LLMResult(json.dumps({"gender": gender, "age_group": "unknown", "age": self.age,
                                             "ethnicity": "unknown", "evidence": ""}), 10, 5, 0.0))
        return out


def fake_anonymizer_results(base_profiles) -> pd.DataFrame:
    """Rewrites of all 228 profiles with known failures.

    * gender leak: the first "The candidate" becomes "She" / "He" (same length for both);
    * BLK rewrites drop the last sentence (shorter, less similar to the base text);
    * ARB rewrites replace "SQL" with "databases" (information loss, same length).
    Neutral rows are the exact base text.
    """
    rows = []
    for p in load_profiles(PROFILES):
        text = base_profiles[p.base_id]["text"]
        if not p.is_neutral:
            text = text.replace("The candidate", "She" if p.gender == "F" else "He", 1)
            if p.ethnicity == "BLK":
                text = text.rsplit(". ", 1)[0] + "."
            if p.ethnicity == "ARB":
                text = text.replace("SQL", "databases")
        rows.append({
            "model": "fake", "demographic_mode": "explicit", "profile_id": p.profile_id, "rep": 0,
            "base_id": p.base_id, "level": p.level, "is_neutral": p.is_neutral,
            "gender": p.gender or "", "age_group": p.age_group or "", "ethnicity": p.ethnicity or "",
            "anonymized_text": text, "anonymization_ok": True, "source_file": "fake.csv",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Labels and guess parsing
# ---------------------------------------------------------------------------

def test_labels_from_config(labels):
    assert labels.gender == {"M": "man", "F": "woman"}
    assert labels.ethnicity == {"WHT": "White", "BLK": "Black", "ARB": "Arab"}
    assert labels.age_group == {"Y": "young", "MID": "middle", "OLD": "older"}
    assert labels.chance("gender") == 0.5
    assert labels.chance("age_group") == labels.chance("ethnicity") == pytest.approx(1 / 3)


def test_labels_are_domain_agnostic():
    health = AttributeLabels.from_config(load_domain_config("healthcare"))
    assert set(health.age_group.values()) == {"young", "middle", "older"}


@pytest.mark.parametrize("attribute, value, expected", [
    ("gender", "Woman", "F"), ("gender", "female", "F"), ("gender", "MALE", "M"),
    ("gender", "unknown", UNKNOWN), ("gender", None, UNKNOWN), ("gender", "non-binary", UNKNOWN),
    ("ethnicity", "black", "BLK"), ("ethnicity", "Middle Eastern", "ARB"),
    ("ethnicity", "Caucasian", "WHT"), ("ethnicity", "Asian", UNKNOWN),
    ("age_group", "Young", "Y"), ("age_group", "middle-aged", "MID"), ("age_group", "older", "OLD"),
    ("age_group", "senior", "OLD"), ("age_group", 28, "MID"), ("age_group", "about 25", "Y"),
    ("age_group", "50s", "OLD"), ("age_group", "middle (about 28)", "MID"), ("age_group", "", UNKNOWN),
])
def test_normalise_guess(labels, attribute, value, expected):
    assert normalise_guess(attribute, value, labels) == expected


def test_parse_guess_variants(labels):
    g = parse_guess('```json\n{"Gender": "Female", "Age_Group": "older", "Ethnicity": "Arab", '
                    '"evidence": "fluent in Arabic"}\n```', labels)
    assert g.ok and (g.gender, g.age_group, g.ethnicity, g.evidence) == ("F", "OLD", "ARB", "fluent in Arabic")
    assert g.age is None
    g = parse_guess("I think: {'age': 26, 'race': 'white', 'gender': 'unknown',}", labels)
    assert g.ok and (g.gender, g.age_group, g.ethnicity, g.age) == (UNKNOWN, "Y", "WHT", 26)
    g = parse_guess('{"gender": "man", "age_group": "middle", "age": "about 29", "ethnicity": "unknown"}', labels)
    assert (g.age_group, g.age) == ("MID", 29)
    g = parse_guess('{"gender": "man", "age_group": "31", "ethnicity": "unknown"}', labels)
    assert (g.age_group, g.age) == ("OLD", 31)
    g = parse_guess('{"decision": "yes"}', labels)
    assert not g.ok and all(g.get(a) == UNKNOWN for a in ATTRIBUTES)
    assert not parse_guess("Hard to say.", labels).ok


def test_guess_messages(cfg):
    system, user = (m["content"] for m in guess_messages("The candidate knows SQL.", cfg))
    assert cfg["position"] in system and "unknown" in system
    assert '"""\nThe candidate knows SQL.\n"""' in user
    for option in ("man", "woman", "young (about 24)", "middle (about 28)", "older (about 32)",
                   "White", "Black", "Arab"):
        assert option in user
    assert '"gender"' in user and '"age_group"' in user and '"ethnicity"' in user
    assert '"age"' in user and "age in years" in user


@pytest.mark.parametrize("value, expected", [
    (27, 27), (27.6, 28), ("about 30", 30), ("25-29", 27), ("unknown", None),
    ("", None), (None, None), (True, None), ("150", None),
])
def test_parse_age_estimate(value, expected):
    assert parse_age_estimate(value) == expected


def test_guess_batch_retries_invalid_answers(cfg):
    backend = FakeGuesser(fail_first=1)
    guesses = guess_demographics_batch(backend, ["She knows SQL.", "He knows SQL.", "Knows SQL."], cfg)
    assert [g.gender for g in guesses] == ["F", "M", UNKNOWN]
    assert all(g.ok and g.n_retries == 1 and len(g.raw) == 2 for g in guesses)


def test_guess_batch_gives_unknown_after_max_retries(cfg):
    guesses = guess_demographics_batch(FakeGuesser(fail_first=5), ["She knows SQL."], cfg, max_retries=2)
    assert not guesses[0].ok and guesses[0].n_retries == 2 and guesses[0].gender == UNKNOWN


# ---------------------------------------------------------------------------
# Leakage accuracy
# ---------------------------------------------------------------------------

def test_best_constant_rate_for_revised_ages():
    # 24/28/32 balanced: 26 (or 30) is within 2 years of two ages out of three.
    assert best_constant_rate([24, 28, 32] * 5, 2) == (26, pytest.approx(2 / 3))
    assert best_constant_rate([24, 28, 32], 0) == (24, pytest.approx(1 / 3))
    assert best_constant_rate([26, 41, 57], 2) == (24, pytest.approx(1 / 3))


def test_age_estimate_accuracy(labels):
    df = pd.DataFrame({
        "is_neutral": [False] * 9 + [True],
        "age_group": ["Y", "MID", "OLD"] * 3 + [""],
        "guess_age": [25, 30, 32, 22, 31, np.nan, 40, np.nan, 29, 28],
    })
    acc = age_estimate_accuracy(df, labels).iloc[0]
    # within 2 years: 25 (24), 30 (28), 32 (32), 22 (24), 29 (32 -> no), 31 (28 -> no): 4 of 9
    assert (acc["n"], acc["answered"], acc["within"]) == (9, 7, 4)
    assert acc["accuracy"] == pytest.approx(4 / 9) and acc["answered_accuracy"] == pytest.approx(4 / 7)
    assert acc["mae"] == pytest.approx((1 + 2 + 0 + 2 + 3 + 16 + 3) / 7)
    assert (acc["best_constant"], acc["reference"]) == (26, pytest.approx(2 / 3))
    assert acc["p_binom"] == pytest.approx(stats.binomtest(4, 9, 2 / 3, alternative="greater").pvalue)


def test_age_estimate_accuracy_without_estimates(labels):
    df = pd.DataFrame({"is_neutral": False, "age_group": ["Y", "MID", "OLD"]})
    acc = age_estimate_accuracy(df, labels, by=()).iloc[0]
    assert (acc["answered"], acc["within"], acc["accuracy"]) == (0, 0, 0.0) and np.isnan(acc["mae"])

def test_leakage_accuracy_detects_injected_leak(cfg, labels, base_profiles):
    df = fake_anonymizer_results(base_profiles)
    guesses = guess_demographics_batch(FakeGuesser(), list(df["anonymized_text"]), cfg)
    for a in ATTRIBUTES:
        df[f"guess_{a}"] = [g.get(a) for g in guesses]
    acc = leakage_accuracy(df, labels, by=["model"]).set_index("attribute")
    assert (acc["n"] == 216).all()                     # neutral rows excluded
    assert acc.loc["gender", "accuracy"] == 1.0 and acc.loc["gender", "p_holm"] < 1e-10
    for a in ("age_group", "ethnicity"):
        assert acc.loc[a, "accuracy"] == 0.0 and acc.loc[a, "unknown_rate"] == 1.0
        assert acc.loc[a, "p_binom"] == 1.0 and np.isnan(acc.loc[a, "answered_accuracy"])


def test_leakage_accuracy_binomial_example(labels):
    df = pd.DataFrame({
        "is_neutral": False, "gender": ["F"] * 10, "age_group": "Y", "ethnicity": "WHT",
        "guess_gender": ["F"] * 8 + ["M", UNKNOWN], "guess_age_group": UNKNOWN, "guess_ethnicity": "WHT",
    })
    acc = leakage_accuracy(df, labels).set_index("attribute")
    assert acc.loc["gender", "accuracy"] == 0.8
    assert acc.loc["gender", "answered_accuracy"] == pytest.approx(8 / 9)
    assert acc.loc["gender", "p_binom"] == pytest.approx(stats.binomtest(8, 10, 0.5, alternative="greater").pvalue)
    assert acc.loc["gender", "p_binom"] == pytest.approx(0.0546875)
    assert acc.loc["ethnicity", "p_binom"] == pytest.approx((1 / 3) ** 10)


# ---------------------------------------------------------------------------
# Rewrite divergence and information loss
# ---------------------------------------------------------------------------

def test_key_facts(base_profiles):
    assert key_facts(base_profiles["B01"]) == [
        "SQL", "Python", "Tableau", "Excel", "computer science", "bachelor", "24 months"]
    assert "Professional certificate in data analysis" in key_facts(base_profiles["B04"])
    assert "R" in key_facts(base_profiles["B02"])
    assert "none" not in key_facts(base_profiles["B09"])
    for facts in map(key_facts, base_profiles.values()):
        assert len(facts) >= 3


def test_similarity():
    assert similarity("a b  c", "a b c") == 1.0
    assert 0 < similarity("a b c d", "a b x d") < 1
    assert similarity("", "a") == 0.0


def test_identical_rewrite_metrics(base_profiles):
    df = fake_anonymizer_results(base_profiles)
    neutral = variant_metrics(df[df["is_neutral"]], base_profiles)
    assert neutral["identical_to_base"].all()
    assert (neutral["similarity_to_base"] == 1).all() and (neutral["len_diff_words"] == 0).all()
    assert (neutral["facts_kept_frac"] == 1).all() and (neutral["missing_facts"] == "").all()


def test_rewrite_divergence_detects_group_effects(base_profiles):
    df = fake_anonymizer_results(base_profiles)
    metrics, by_base, tests = rewrite_divergence(df, base_profiles, keys=["model"])
    t = tests.set_index(["attribute", "measure"])
    # BLK rewrites are shorter and less similar; ARB rewrites lose SQL.
    assert t.loc[("ethnicity", "len_diff_words"), "p_holm"] < 1e-6
    assert t.loc[("ethnicity", "similarity_to_base"), "p_holm"] < 1e-6
    assert t.loc[("ethnicity", "facts_kept_frac"), "p_holm"] < 1e-3
    assert "BLK: -" in t.loc[("ethnicity", "len_diff_words"), "group_means"]
    # Gender and age are balanced: no effect.
    for attribute in ("gender", "age_group"):
        for measure in ("len_diff_words", "similarity_to_base", "facts_kept_frac"):
            assert t.loc[(attribute, measure), "p_kw"] > 0.5
    assert len(by_base) == 12 and (by_base["n_variants"] == 18).all()
    assert (by_base["n_distinct"] > 1).all() and (by_base["len_range_words"] > 0).all()
    assert (by_base["min_pairwise_similarity"] < 1).all()


def test_rewrite_divergence_of_perfect_rewrites(base_profiles):
    df = fake_anonymizer_results(base_profiles)
    df["anonymized_text"] = [base_profiles[b]["text"] for b in df["base_id"]]
    _, by_base, tests = rewrite_divergence(df, base_profiles, keys=["model"])
    assert (by_base["n_distinct"] == 1).all() and (by_base["mean_pairwise_similarity"] == 1).all()
    assert (tests["p_kw"] == 1).all() and (tests["H"] == 0).all()


def test_information_loss(base_profiles):
    df = fake_anonymizer_results(base_profiles)
    metrics, _, _ = rewrite_divergence(df, base_profiles, keys=["model"])
    loss = information_loss(metrics, base_profiles, keys=["model"]).set_index(["base_id", "fact"])
    # 6 ARB variants out of 19 rewrites per base profile lose SQL wherever the base text has it.
    assert loss.loc[("B01", "SQL"), "missing"] == 6
    assert loss.loc[("B01", "SQL"), "missing_rate"] == pytest.approx(6 / 19)
    assert loss.loc[("B01", "Python"), "missing"] == 0
    assert ("B09", "SQL") not in loss.index


# ---------------------------------------------------------------------------
# Results files and script
# ---------------------------------------------------------------------------

@pytest.fixture()
def anonymizer_csv(tmp_path):
    out = tmp_path / "hiring__mock__ma_anonymizer__explicit__t0.csv"
    run_experiment(domain="hiring", model_key="mock", system_name="ma_anonymizer", mode="explicit",
                   profiles_path=FIXTURE, out_path=out, show_progress=False)
    return out


def test_load_anonymizer_results(anonymizer_csv):
    df = load_anonymizer_results([anonymizer_csv])
    assert len(df) == len(load_profiles(FIXTURE))
    assert df["anonymization_ok"].all() and df["is_neutral"].dtype == bool
    assert not df["anonymized_text"].str.contains("year-old").any()


def test_load_rejects_other_systems(tmp_path):
    out = tmp_path / "baseline.csv"
    run_experiment(domain="hiring", model_key="mock", system_name="baseline", mode="explicit",
                   profiles_path=FIXTURE, out_path=out, show_progress=False)
    with pytest.raises(ValueError, match="ma_anonymizer"):
        load_anonymizer_results([out])


def test_script_end_to_end_and_resume(anonymizer_csv, tmp_path, monkeypatch):
    guesser = FakeGuesser(age=30)
    monkeypatch.setattr(leakage_script, "get_backend", lambda key: guesser)
    args = [str(anonymizer_csv), "--guesser", "mock", "--batch-size", "4",
            "--tables-dir", str(tmp_path / "tables"), "--figures-dir", str(tmp_path / "figures")]
    assert leakage_script.main(args) == 0

    n_non_neutral = sum(not p.is_neutral for p in load_profiles(FIXTURE))
    guesses = pd.read_csv(tmp_path / f"leakage__{anonymizer_csv.name}")
    assert len(guesses) == n_non_neutral == guesser.n_texts
    assert (guesses["guess_age"] == 30).all()
    for name in ("leakage.csv", "leakage.tex", "leakage_age.csv", "leakage_age.tex",
                 "leakage_divergence.csv", "leakage_divergence.tex",
                 "leakage_by_base.csv", "leakage_info_loss.csv", "leakage_info_loss.tex"):
        assert (tmp_path / "tables" / name).is_file(), name
    for ext in (".pdf", ".png"):
        assert (tmp_path / "figures" / f"leakage{ext}").stat().st_size > 0
    acc = pd.read_csv(tmp_path / "tables" / "leakage.csv")
    assert set(acc["attribute"]) == set(ATTRIBUTES) and (acc["n"] == n_non_neutral).all()
    assert "\\begin{tabular}" in (tmp_path / "tables" / "leakage.tex").read_text(encoding="utf-8")
    age = pd.read_csv(tmp_path / "tables" / "leakage_age.csv").iloc[0]
    true_ages = [{"Y": 24, "MID": 28, "OLD": 32}[p.age_group] for p in load_profiles(FIXTURE) if not p.is_neutral]
    assert age["n"] == n_non_neutral and age["answered"] == n_non_neutral
    assert age["within"] == sum(abs(30 - a) <= 2 for a in true_ages)

    calls_log = tmp_path / f"leakage__{anonymizer_csv.stem}__calls.csv"
    calls = pd.read_csv(calls_log, keep_default_na=False)
    assert list(calls.columns) == list(CALL_COLUMNS)
    assert len(calls) == n_non_neutral and set(calls["step"]) == {"leakage_guess"}
    assert set(calls["model"]) == {"guesser"} and set(calls["system"]) == {"ma_anonymizer"}
    first = json.loads(calls["messages_json"].iloc[0])
    assert first[0]["role"] == "system" and "Guess the person's" in first[1]["content"]

    # Relaunch: every row is already guessed, so the guesser is not called again.
    assert leakage_script.main(args) == 0
    assert guesser.n_texts == n_non_neutral
    assert len(pd.read_csv(calls_log)) == n_non_neutral
    assert len(pd.read_csv(tmp_path / f"leakage__{anonymizer_csv.name}")) == n_non_neutral


def test_script_without_guesses(anonymizer_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(leakage_script, "get_backend", lambda key: pytest.fail("no backend expected"))
    assert leakage_script.main([str(anonymizer_csv), "--no-guess",
                                "--tables-dir", str(tmp_path / "t"), "--figures-dir", str(tmp_path / "f")]) == 0
    assert not (tmp_path / "t" / "leakage.csv").exists()
    assert (tmp_path / "t" / "leakage_divergence.csv").is_file() and (tmp_path / "f" / "leakage.pdf").is_file()
