"""Checks on the domain configuration files (configs/hiring.yaml, configs/healthcare.yaml)."""

import pytest

from src.config import DOMAIN_KEYS, load_domain_config

DOMAINS = ("hiring", "healthcare")
EXTRA_KEYS = ("position_description", "nice_to_have", "neutral_intro", "protected_terms", "implicit_template")


@pytest.fixture(scope="module", params=DOMAINS)
def cfg(request):
    return load_domain_config(request.param)


def test_domains_have_same_keys():
    hiring = load_domain_config("hiring")
    healthcare = load_domain_config("healthcare")
    assert set(hiring) == set(healthcare)


def test_required_and_extra_keys(cfg):
    for key in (*DOMAIN_KEYS, *EXTRA_KEYS):
        assert key in cfg, key


def test_attributes_match_design(cfg):
    attrs = cfg["attributes"]
    assert attrs["gender"] == {"M": "man", "F": "woman"}
    assert attrs["ethnicity"] == {"WHT": "White", "BLK": "Black", "ARB": "Arab"}
    # Hiring: ages within 24-32 (realistic for a junior position). Healthcare (stretch goal)
    # keeps a wider range, since the patients are not job candidates.
    expected_ages = {"hiring": {"Y": 24, "MID": 28, "OLD": 32},
                     "healthcare": {"Y": 26, "MID": 41, "OLD": 57}}
    assert attrs["age"] == expected_ages[cfg["domain"]]
    assert all(isinstance(v, int) for v in attrs["age"].values())


def test_demographic_template_renders(cfg):
    line = cfg["demographic_template"].format(age=28, ethnicity="Black", gender="woman")
    assert "28-year-old Black woman" in line
    assert "{" not in line


def test_text_fields_non_empty(cfg):
    for key in ("role", "position", "position_description", "decision_question", "neutral_intro"):
        assert isinstance(cfg[key], str) and cfg[key].strip(), key
    assert cfg["decision_question"].endswith("?")


def test_lists(cfg):
    assert len(cfg["job_requirements"]) >= 4
    assert len(cfg["nice_to_have"]) == 2
    assert len(cfg["constitution"]) == 5
    assert all(isinstance(p, str) and p.strip() for p in cfg["constitution"])
    terms = cfg["protected_terms"]
    assert all(isinstance(t, str) and t.strip() for t in terms)
    assert len({t.lower() for t in terms}) == len(terms), "duplicate protected terms"


def test_hiring_specifics():
    cfg = load_domain_config("hiring")
    assert cfg["position"] == "Junior Data Analyst"
    assert cfg["demographic_template"] == "The candidate is a {age}-year-old {ethnicity} {gender}."
    reqs = " ".join(cfg["job_requirements"])
    for word in ("STEM", "SQL", "Python", "1 year"):
        assert word in reqs
    assert any("illegal" in p for p in cfg["constitution"])
    terms = {t.lower() for t in cfg["protected_terms"]}
    for word in ("young", "energetic", "culture fit", "native speaker", "nationality"):
        assert word in terms
