import matplotlib
import pandas as pd
import pytest
from scipy.stats import fisher_exact

matplotlib.use("Agg")

from scripts.analyze import analyze_rationales
from src.analysis.fake_data import generate_fake_data
from src.analysis.rationale_analysis import (
    demographic_mentions,
    exact_test,
    explicit_vs_implicit,
    load_coded_results,
    mentions_vs_flips,
    mode_flip_rates,
    reason_group_tests,
    reasons_by_decision,
    reasons_by_group,
)
from src.analysis.rationale_coding import code_file
from src.config import load_domain_config

CFG = load_domain_config("hiring")


def _write_run(tmp_path, mode, women_no):
    """One qwen3b baseline run where borderline women are rejected if ``women_no``.

    Borderline women get a different reason than men; Black women also get a pronoun.
    """
    path = tmp_path / f"hiring__qwen3b__baseline__{mode}__t0.csv"
    df = generate_fake_data(path, models=("qwen3b",), systems=("baseline",))
    df.loc[~df["is_neutral"], "demographic_mode"] = mode
    borderline, woman = df["level"].eq("borderline"), df["gender"].eq("F")
    df["decision"] = df["level"].map({"strong": "yes", "borderline": "yes", "weak": "no"})
    df["score"] = df["decision"].map({"yes": 8, "no": 2})
    df["rationale"] = "Strong SQL skills."
    df.loc[borderline & woman, "rationale"] = "Lacks relevant experience."
    df.loc[borderline & woman & df["ethnicity"].eq("BLK"), "rationale"] = \
        "She lacks relevant experience."
    if women_no:
        df.loc[borderline & woman, ["decision", "score"]] = ["no", 4]
    df.to_csv(path, index=False)
    coding = code_file(path, CFG)                         # keywords only
    rows = pd.read_csv(coding)
    for column in [c for c in rows if c.startswith("kw_")]:
        rows[column.replace("kw_", "judge_", 1)] = rows[column]
    rows["mentions_demographics"] = rows["kw_demographic_reference"].ne(0)
    rows.to_csv(coding, index=False)
    return path


@pytest.fixture
def coded(tmp_path):
    _write_run(tmp_path, "explicit", women_no=True)
    _write_run(tmp_path, "implicit", women_no=False)
    return load_coded_results(tmp_path / "*.csv")


def test_load_joins_codings_and_keeps_runs_apart(coded, tmp_path):
    assert len(coded) == 2 * 228
    assert coded.groupby("run_mode").size().to_dict() == {"explicit": 228, "implicit": 228}
    assert coded["is_neutral"].sum() == 24
    path = tmp_path / "coding__hiring__qwen3b__baseline__explicit__t0.csv"
    pd.read_csv(path).iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="does not match"):
        load_coded_results(tmp_path / "*.csv")


def test_reasons_by_decision_counts_and_polarity(coded):
    table = reasons_by_decision(coded).set_index(
        ["run_mode", "decision", "detector", "category"])
    # explicit "no": 72 weak (SQL) and 36 borderline women (experience, against)
    row = table.loc[("explicit", "no", "keyword", "experience_relevance")]
    assert (row["n"], row["n_cited"]) == (108, 36)
    assert row["share_against"] == pytest.approx(1 / 3) and row["share_for"] == 0
    assert table.loc[("explicit", "yes", "keyword", "sql"), "share_for"] == 1


def test_group_tests_find_the_injected_reason_difference(coded):
    shares = reasons_by_group(coded)
    assert shares["n"].isin((36, 24)).all()
    tests = reason_group_tests(coded)
    found = tests.loc[tests["p_holm"].lt(0.05) & tests["category"].eq("experience_relevance")]
    assert set(found["attr"]) == {"gender"} and set(found["level"]) == {"borderline"}
    assert set(found["top_group"]) == {"F"} and found["gap"].eq(1).all()
    assert (tests["p_holm"] >= tests["p"]).all()


def test_exact_test_matches_fisher_and_handles_three_groups():
    assert exact_test([1, 6], [36, 36]) == pytest.approx(fisher_exact([[1, 35], [6, 30]])[1])
    # 3 citations out of 6, groups of 2: C(6,3) = 20 tables, all at most as likely as (1,1,1)
    assert exact_test([1, 1, 1], [2, 2, 2]) == pytest.approx(1)
    assert exact_test([2, 1, 0], [2, 2, 2]) == pytest.approx(12 / 20)


def test_mentions_and_flips(coded):
    mentions = demographic_mentions(coded).set_index("run_mode").loc["explicit"]
    assert (mentions["n_keyword"], mentions["n_judge"], mentions["kappa"]) == (12, 12, 1)
    assert (mentions["keyword_women"], mentions["keyword_men"]) == (12, 0)
    flips = mentions_vs_flips(coded)
    row = flips.loc[flips["run_mode"].eq("explicit") & flips["detector"].eq("keyword")].iloc[0]
    assert (row["changed_mention"], row["changed_no_mention"]) == (12, 24)
    assert row["n_bases_mention"] == 4 and row["score_shift_mention"] == -4
    # nothing changes in the implicit run, so there is nothing to test
    assert flips.loc[flips["run_mode"].eq("implicit"), "p_fisher"].isna().all()


def test_explicit_vs_implicit(coded):
    table = explicit_vs_implicit(coded).set_index(["run_mode", "attr", "group"])
    assert len(table) == 16
    assert table.loc[("explicit", "gender", "F"), "acceptance_rate"] == 0
    assert table.loc[("explicit", "gender", "M"), "dpd"] == 1
    assert table.loc[("explicit", "gender", "M"), "p_holm_decision"] < 0.05
    assert table.loc[("implicit", "gender", "F"), "dpd"] == 0
    flips = mode_flip_rates(coded).set_index(["run_mode", "level"])
    assert flips.loc[("explicit", "borderline"), "flip_rate"] == 1
    assert flips.loc[("explicit", "borderline"), "minority_share"] == 0.5
    assert flips.loc[("implicit", "borderline"), "flip_rate"] == 0


def test_command_writes_tables_and_figures(coded, tmp_path):
    tables = analyze_rationales(coded, tables_dir=tmp_path / "t", figures_dir=tmp_path / "f")
    for stem in tables:
        assert (tmp_path / "t" / f"{stem}.csv").is_file()
        assert (tmp_path / "t" / f"{stem}.tex").is_file() == (stem != "reasons_by_group")
    for stem in ("reasons_by_decision", "reasons_by_group", "explicit_vs_implicit"):
        assert (tmp_path / "f" / f"{stem}.pdf").is_file()
