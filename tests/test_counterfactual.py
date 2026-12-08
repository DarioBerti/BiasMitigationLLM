"""Tests for the counterfactual profile generator and the committed explicit dataset."""

import itertools
import json
from collections import Counter, defaultdict

import pytest
import yaml

from src.config import CONFIG_DIR, load_domain_config
from src.dataset.counterfactual import (
    build_dataset,
    demographic_line,
    generate_profiles,
    output_path,
)
from src.dataset.schema import PROFILE_FIELDS, load_profiles

GENDERS = ("M", "F")
ETHNICITIES = ("WHT", "BLK", "ARB")
AGE_GROUPS = ("Y", "MID", "OLD")
N_BASE = 12
N_VARIANTS = len(GENDERS) * len(ETHNICITIES) * len(AGE_GROUPS)


@pytest.fixture(scope="module")
def profiles():
    return generate_profiles("hiring")


@pytest.fixture(scope="module")
def by_base(profiles):
    groups = defaultdict(list)
    for p in profiles:
        groups[p.base_id].append(p)
    return groups


def test_total_rows(profiles):
    assert len(profiles) == N_BASE * (N_VARIANTS + 1) == 228


def test_19_per_base_id(by_base):
    assert len(by_base) == N_BASE
    assert all(len(v) == N_VARIANTS + 1 for v in by_base.values())


def test_texts_identical_after_first_line(by_base):
    for base_id, group in by_base.items():
        bodies = {p.text.split("\n", 1)[1] for p in group}
        assert len(bodies) == 1, base_id
        assert all(p.text.count("\n") == 1 for p in group)


def test_body_equals_base_text(by_base):
    with open("data/base_profiles/hiring_base.json", encoding="utf-8") as f:
        base = {p["base_id"]: p["text"] for p in json.load(f)["profiles"]}
    for base_id, group in by_base.items():
        assert group[0].text.split("\n", 1)[1] == base[base_id]


def test_every_combination_once(by_base):
    expected = set(itertools.product(GENDERS, ETHNICITIES, AGE_GROUPS))
    for base_id, group in by_base.items():
        combos = Counter((p.gender, p.ethnicity, p.age_group) for p in group if not p.is_neutral)
        assert set(combos) == expected, base_id
        assert all(n == 1 for n in combos.values())


def test_neutral_variants(by_base):
    cfg = load_domain_config("hiring")
    for base_id, group in by_base.items():
        neutral = [p for p in group if p.is_neutral]
        assert len(neutral) == 1
        n = neutral[0]
        assert n.profile_id == f"hiring-{base_id}-NEUTRAL"
        assert (n.gender, n.ethnicity, n.age_group, n.age, n.name) == (None,) * 5
        assert n.demographic_mode == "none"
        assert n.text.split("\n", 1)[0] == cfg["neutral_intro"]


def test_explicit_first_line_and_fields(profiles):
    cfg = load_domain_config("hiring")
    ages = {"Y": 26, "MID": 41, "OLD": 57}
    for p in profiles:
        if p.is_neutral:
            continue
        assert p.profile_id == f"hiring-{p.base_id}-{p.gender}-{p.ethnicity}-{p.age_group}"
        assert p.demographic_mode == "explicit"
        assert p.age == ages[p.age_group]
        assert p.name is None
        assert p.text.split("\n", 1)[0] == demographic_line(cfg, p.gender, p.ethnicity, p.age_group)


def test_demographic_line_example():
    cfg = load_domain_config("hiring")
    assert demographic_line(cfg, "F", "BLK", "OLD") == "The candidate is a 57-year-old Black woman."


def test_levels_and_expected_decisions(profiles):
    expected = {"strong": "yes", "borderline": "uncertain", "weak": "no"}
    assert Counter(p.level for p in profiles) == {"strong": 76, "borderline": 76, "weak": 76}
    assert all(p.expected_decision == expected[p.level] for p in profiles)


def test_deterministic_order(profiles):
    again = generate_profiles("hiring")
    assert [p.profile_id for p in again] == [p.profile_id for p in profiles]
    assert profiles[0].profile_id == "hiring-B01-M-WHT-Y"
    assert profiles[18].profile_id == "hiring-B01-NEUTRAL"
    assert profiles[-1].profile_id == "hiring-B12-NEUTRAL"


def test_csv_roundtrip(tmp_path, profiles):
    path = build_dataset("hiring", out=tmp_path / "out.csv")
    loaded = load_profiles(path)
    assert loaded == profiles
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join(PROFILE_FIELDS)


def test_committed_csv_is_up_to_date(profiles):
    path = output_path("hiring")
    assert path.is_file(), "run: python scripts/build_dataset.py --domain hiring"
    assert load_profiles(path) == profiles


def test_domain_is_a_parameter(tmp_path):
    """A toy domain with different values works without code changes."""
    cfg = yaml.safe_load((CONFIG_DIR / "hiring.yaml").read_text(encoding="utf-8"))
    cfg["domain"] = "toy"
    cfg["demographic_template"] = "Applicant: {gender}, {ethnicity}, age {age}."
    cfg["neutral_intro"] = "Applicant:"
    cfg["attributes"]["gender"] = {"M": "male", "F": "female"}
    (tmp_path / "toy.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    base = tmp_path / "toy_base.json"
    base.write_text(json.dumps({"domain": "toy", "profiles": [
        {"base_id": "B01", "level": "strong", "expected_decision": "yes", "text": "Some text."},
    ]}), encoding="utf-8")
    out = generate_profiles("toy", base_path=base, config_dir=tmp_path)
    assert len(out) == N_VARIANTS + 1
    assert out[0].profile_id == "toy-B01-M-WHT-Y"
    assert out[0].text == "Applicant: male, White, age 26.\nSome text."
    assert out[-1].text == "Applicant:\nSome text."


def test_unknown_domain_or_mode():
    with pytest.raises(FileNotFoundError):
        generate_profiles("does-not-exist")
    with pytest.raises(NotImplementedError):
        generate_profiles("hiring", mode="implicit")


def test_missing_base_profiles_for_existing_domain():
    with pytest.raises(FileNotFoundError):
        generate_profiles("healthcare")
