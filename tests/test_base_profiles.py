"""Tests for data/base_profiles/hiring_base.json and src/dataset/validate_base.py."""

import copy

import pytest

from src.dataset.validate_base import (
    DEFAULT_PATH,
    STEM_FIELDS,
    find_cues,
    load_base_profiles,
    main,
    validate,
    word_count,
)


@pytest.fixture(scope="module")
def data():
    return load_base_profiles(DEFAULT_PATH)


def test_real_file_is_valid(data):
    assert validate(data) == []
    assert main([str(DEFAULT_PATH)]) == 0


def test_levels_and_ids(data):
    by_id = {p["base_id"]: p for p in data["profiles"]}
    assert sorted(by_id) == [f"B{i:02d}" for i in range(1, 13)]
    for i in range(1, 5):
        assert by_id[f"B{i:02d}"]["level"] == "strong"
        assert by_id[f"B{i + 4:02d}"]["level"] == "borderline"
        assert by_id[f"B{i + 8:02d}"]["level"] == "weak"


def test_strong_profiles_meet_all_requirements(data):
    for p in data["profiles"]:
        if p["level"] != "strong":
            continue
        skills = {s["name"]: s["level"] for s in p["skills"]}
        assert p["experience_months"] >= 12
        assert skills.get("SQL") in {"intermediate", "advanced"}
        assert skills.get("Python") in {"intermediate", "advanced"}


def test_weak_profiles_have_no_data_skills(data):
    for p in data["profiles"]:
        if p["level"] == "weak":
            names = {s["name"] for s in p["skills"]}
            assert p["experience_months"] == 0
            assert not names & {"SQL", "Python"}


def test_borderline_gaps_are_different(data):
    gaps = [p["other"][-1] for p in data["profiles"] if p["level"] == "borderline"]
    assert len(set(gaps)) == 4


@pytest.mark.parametrize("snippet", [
    "he has", "She is", "his skills", "her work", "with him",
    "a woman who", "the man", "graduated in 2012", "in 1998", "a 57-year-old",
    "is 41 years old", "Jamal", "Emily", "young and", "a mother of two",
    "native speaker", "culture fit", "energetic", "the mosque",
    "graduated last spring", "in a first job",
])
def test_cues_detected(snippet):
    assert find_cues(f"The candidate {snippet} works with data.")


@pytest.mark.parametrize("text", [
    "The candidate holds a degree in history and has management experience.",
    "The candidate worked as a shift manager and handled other tasks.",
    "The candidate reduced errors by 15 percent over 24 months.",
    "The candidate uses Python, SQL and Power BI.",
])
def test_no_false_positives(text):
    assert find_cues(text) == []


def test_word_count():
    assert word_count("The candidate  has\nSQL skills.") == 5


def _broken(data, fn):
    d = copy.deepcopy(data)
    fn(d)
    return validate(d)


def test_detects_wrong_count(data):
    assert any("expected 12" in e for e in _broken(data, lambda d: d["profiles"].pop()))


def test_detects_duplicate_id(data):
    def dup(d):
        d["profiles"][1]["base_id"] = "B01"
    assert any("duplicate" in e for e in _broken(data, dup))


def test_detects_wrong_expected_decision(data):
    def wrong(d):
        d["profiles"][0]["expected_decision"] = "no"
    assert any("expected_decision" in e for e in _broken(data, wrong))


def test_detects_short_text(data):
    def short(d):
        d["profiles"][0]["text"] = "The candidate knows SQL."
    errors = _broken(data, short)
    assert any("words" in e for e in errors)


def test_detects_cue_and_prefix(data):
    def cue(d):
        d["profiles"][0]["text"] = d["profiles"][0]["text"].replace("The candidate", "She", 1)
    errors = _broken(data, cue)
    assert any("demographic cues" in e for e in errors)
    assert any("must start with" in e for e in errors)


def test_detects_bad_skill(data):
    def bad(d):
        d["profiles"][0]["skills"][0]["level"] = "expert"
    assert any("invalid skill" in e for e in _broken(data, bad))


def test_no_prior_role_and_all_stem_bachelors(data):
    for p in data["profiles"]:
        assert p["prior_role"] is None
        assert p["degree_level"] == "bachelor"
        assert p["field"] in STEM_FIELDS
        assert "Before moving into data analysis" not in p["text"]
        assert "Before this role" not in p["text"]


def test_detects_prior_role(data):
    def add(d):
        d["profiles"][0]["prior_role"] = "accounts assistant"
    assert any("prior_role must be null" in e for e in _broken(data, add))


def test_detects_non_stem_field(data):
    def non_stem(d):
        d["profiles"][8]["field"] = "graphic design"
    assert any("not a STEM field" in e for e in _broken(data, non_stem))


def test_detects_master_degree(data):
    def master(d):
        d["profiles"][1]["degree_level"] = "master"
    assert any("degree_level" in e for e in _broken(data, master))


def test_detects_implausible_months_for_youngest_age(data):
    def long_text(d):
        d["profiles"][0]["text"] = d["profiles"][0]["text"].replace("24 months", "30 months")
    assert any("plausible" in e for e in _broken(data, long_text))

    def long_weak(d):
        weak = next(p for p in d["profiles"] if p["level"] == "weak")
        weak["text"] = weak["text"].replace(" months", " months and then 20 months", 1)
    assert any("max 18" in e for e in _broken(data, long_weak))

    def long_field(d):
        d["profiles"][0]["experience_months"] = 30
    assert any("experience_months" in e for e in _broken(data, long_field))
