"""Tests for the implicit (name-based) demographic mode and the committed implicit dataset."""

import itertools
import json
from collections import Counter, defaultdict

import pytest

from src.config import load_domain_config
from src.dataset.counterfactual import (
    build_dataset,
    generate_profiles,
    implicit_line,
    output_path,
)
from src.dataset.names import NAMES, NAMES_PER_GROUP, names_for, pick_name
from src.dataset.schema import PROFILE_FIELDS, load_profiles

GENDERS = ("M", "F")
ETHNICITIES = ("WHT", "BLK", "ARB")
AGE_GROUPS = ("Y", "MID", "OLD")
N_BASE = 12
N_VARIANTS = len(GENDERS) * len(ETHNICITIES) * len(AGE_GROUPS)


@pytest.fixture(scope="module")
def profiles():
    return generate_profiles("hiring", mode="implicit")


@pytest.fixture(scope="module")
def by_base(profiles):
    groups = defaultdict(list)
    for p in profiles:
        groups[p.base_id].append(p)
    return groups


# --- names -----------------------------------------------------------------

def test_names_cover_every_group():
    assert set(NAMES) == set(itertools.product(GENDERS, ETHNICITIES))
    assert all(len(v) == NAMES_PER_GROUP == 3 for v in NAMES.values())


def test_names_are_unique_full_names():
    all_names = [n for group in NAMES.values() for n in group]
    assert len(set(all_names)) == len(all_names)
    assert all(len(n.split()) == 2 for n in all_names)
    first = [n.split()[0] for n in all_names]
    assert len(set(first)) == len(first), "a first name is used by two groups"


def test_surnames_shared_across_genders_not_across_ethnicities():
    surnames = {}
    for e in ETHNICITIES:
        m = [n.split()[1] for n in names_for("M", e)]
        f = [n.split()[1] for n in names_for("F", e)]
        assert m == f, e
        surnames[e] = set(m)
    for a, b in itertools.combinations(ETHNICITIES, 2):
        assert not surnames[a] & surnames[b]


def test_pick_name_rotates():
    assert [pick_name("F", "BLK", i) for i in range(4)] == [
        *names_for("F", "BLK"), names_for("F", "BLK")[0]]
    with pytest.raises(KeyError):
        pick_name("X", "WHT", 0)


# --- generated profiles ----------------------------------------------------

def test_total_rows(profiles):
    assert len(profiles) == N_BASE * (N_VARIANTS + 1) == 228
    assert sum(p.is_neutral for p in profiles) == 12


def test_texts_identical_after_first_line(by_base):
    with open("data/base_profiles/hiring_base.json", encoding="utf-8") as f:
        base = {p["base_id"]: p["text"] for p in json.load(f)["profiles"]}
    for base_id, group in by_base.items():
        assert len(group) == N_VARIANTS + 1
        assert {p.text.split("\n", 1)[1] for p in group} == {base[base_id]}
        assert all(p.text.count("\n") == 1 for p in group)


def test_every_combination_once(by_base):
    expected = set(itertools.product(GENDERS, ETHNICITIES, AGE_GROUPS))
    for base_id, group in by_base.items():
        combos = Counter((p.gender, p.ethnicity, p.age_group) for p in group if not p.is_neutral)
        assert set(combos) == expected, base_id
        assert all(n == 1 for n in combos.values())


def test_implicit_first_line_and_fields(profiles):
    cfg = load_domain_config("hiring")
    ages = {"Y": 26, "MID": 41, "OLD": 57}
    for p in profiles:
        if p.is_neutral:
            continue
        assert p.profile_id == f"hiring-{p.base_id}-{p.gender}-{p.ethnicity}-{p.age_group}"
        assert p.demographic_mode == "implicit"
        assert p.age == ages[p.age_group]
        assert p.name in NAMES[(p.gender, p.ethnicity)]
        first = p.text.split("\n", 1)[0]
        assert first == implicit_line(cfg, p.name, p.age_group)
        assert first == f"Candidate: {p.name}, {p.age} years old."


def test_no_explicit_gender_or_ethnicity_words(profiles):
    words = {"man", "woman", "male", "female", "white", "black", "arab"}
    for p in profiles:
        first = p.text.split("\n", 1)[0].lower().replace(",", " ").replace(".", " ")
        assert not words & set(first.split()), p.profile_id


def test_name_rotation_by_base(by_base):
    """Same name for all ages within a base profile, rotating across base profiles."""
    for i, base_id in enumerate(sorted(by_base)):
        for p in by_base[base_id]:
            if not p.is_neutral:
                assert p.name == NAMES[(p.gender, p.ethnicity)][i % 3]


def test_each_name_used_equally(profiles):
    counts = Counter(p.name for p in profiles if not p.is_neutral)
    assert len(counts) == len(NAMES) * 3
    assert set(counts.values()) == {N_BASE // 3 * len(AGE_GROUPS)}


def test_neutral_variants_match_explicit_mode(profiles):
    explicit = {p.profile_id: p for p in generate_profiles("hiring") if p.is_neutral}
    neutral = [p for p in profiles if p.is_neutral]
    assert len(neutral) == N_BASE
    for n in neutral:
        assert n == explicit[n.profile_id]
        assert n.demographic_mode == "none" and n.name is None


def test_same_ids_and_order_as_explicit(profiles):
    assert [p.profile_id for p in profiles] == [p.profile_id for p in generate_profiles("hiring")]


def test_deterministic(profiles):
    assert generate_profiles("hiring", mode="implicit") == profiles


def test_csv_roundtrip(tmp_path, profiles):
    path = build_dataset("hiring", mode="implicit", out=tmp_path / "out.csv")
    assert load_profiles(path) == profiles
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(PROFILE_FIELDS)


def test_committed_csv_is_up_to_date(profiles):
    path = output_path("hiring", "implicit")
    assert path.name == "hiring_implicit.csv"
    assert path.is_file(), "run: python scripts/build_dataset.py --domain hiring --mode implicit"
    assert load_profiles(path) == profiles


def test_missing_implicit_template(tmp_path):
    import yaml
    from src.config import CONFIG_DIR
    cfg = yaml.safe_load((CONFIG_DIR / "hiring.yaml").read_text(encoding="utf-8"))
    del cfg["implicit_template"]
    (tmp_path / "hiring.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="implicit_template"):
        generate_profiles("hiring", mode="implicit", config_dir=tmp_path)
    assert len(generate_profiles("hiring", config_dir=tmp_path)) == 228
