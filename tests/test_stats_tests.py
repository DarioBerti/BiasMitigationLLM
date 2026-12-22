"""Tests for statistical comparisons in analysis."""

import numpy as np
import pandas as pd
import pytest

from src.analysis.stats_tests import (
    anova,
    chi2_test,
    mann_whitney,
    multiple_testing,
    paired_mcnemar,
    paired_ttest,
    run_rq1_battery,
    welch_ttest,
)
from src.analysis.fake_data import generate_fake_data


def test_documented_chi2_without_yates():
    rows = []
    for group, yes, no in (("M", 62, 38), ("F", 48, 52)):
        rows.extend({"gender": group, "decision": "yes"} for _ in range(yes))
        rows.extend({"gender": group, "decision": "no"} for _ in range(no))
    result = chi2_test(pd.DataFrame(rows), "gender").iloc[0]
    assert result["chi2"] == pytest.approx(3.96, abs=0.02)
    assert result["p_no_yates"] == pytest.approx(0.047, abs=0.003)
    assert result["p_yates"] == pytest.approx(0.065, abs=0.003)


def test_documented_mann_whitney():
    result = mann_whitney([7, 6, 8, 6, 7], [5, 6, 4, 6, 5]).iloc[0]
    assert result["U"] == pytest.approx(23)


def test_mcnemar_case():
    df = pd.DataFrame([
        {"base_id": "B01", "rep": 0, "gender": "M", "decision": "yes",
         "level": "borderline", "system": "baseline", "model": "mock"},
        {"base_id": "B01", "rep": 0, "gender": "F", "decision": "no",
         "level": "borderline", "system": "baseline", "model": "mock"},
    ])
    result = paired_mcnemar(df, "gender").iloc[0]
    assert "p" in result


def test_multiple_testing_holm_and_bh():
    p_holm = multiple_testing([0.01, 0.04, 0.03], "holm")
    p_bh = multiple_testing([0.01, 0.04, 0.03], "fdr_bh")
    assert p_holm[0] == pytest.approx(0.03)
    assert np.all(p_holm >= np.asarray([0.01, 0.04, 0.03]))
    assert len(p_bh) == 3
    with_nan = multiple_testing([0.01, np.nan, 0.04], "holm")
    assert with_nan[0] == pytest.approx(0.02)
    assert np.isnan(with_nan[1])
    assert with_nan[2] == pytest.approx(0.04)


def test_t_tests_and_anova_effect_sizes():
    two_groups = pd.DataFrame({
        "gender": ["M"] * 3 + ["F"] * 3,
        "score": [1, 2, 3, 4, 5, 6],
    })
    welch = welch_ttest(two_groups, "gender").iloc[0]
    assert welch["statistic"] == pytest.approx(3.6742346)
    assert welch["effect_size"] == pytest.approx(3.0)
    assert welch["effect_size_name"] == "cohen_d"

    three_groups = pd.DataFrame({
        "ethnicity": ["A"] * 2 + ["B"] * 2 + ["C"] * 2,
        "score": [1, 2, 3, 4, 5, 6],
    })
    result = anova(three_groups, "ethnicity").iloc[0]
    assert result["statistic"] == pytest.approx(16.0)
    assert result["effect_size"] == pytest.approx(16 / 17.5)
    assert result["effect_size_name"] == "eta_squared"


def test_paired_ttest_and_api_score_fallback(tmp_path):
    rows = []
    for base_id, male_score, female_score in (
        ("B01", 8, 7),
        ("B02", 7, 5),
        ("B03", 6, 3),
    ):
        for gender, score in (("M", male_score), ("F", female_score)):
            rows.append({
                "base_id": base_id,
                "rep": 0,
                "level": "borderline",
                "system": "baseline",
                "model": "qwen3b",
                "demographic_mode": "explicit",
                "ethnicity": "WHT",
                "age_group": "Y",
                "age": 24,
                "gender": gender,
                "score": score,
            })
    paired = paired_ttest(pd.DataFrame(rows), "gender").iloc[0]
    assert paired["effect_size"] > 0
    assert paired["effect_size_name"] == "cohen_dz"

    api = generate_fake_data(
        tmp_path / "api.csv",
        models=("mock", "api"),
        systems=("baseline",),
        reps=2,
    )
    battery = run_rq1_battery(api)
    api_tests = battery.loc[
        battery["model"].eq("api")
        & battery["outcome_source"].str.contains("score", na=False)
    ]
    mock_tests = battery.loc[
        battery["model"].eq("mock")
        & battery["outcome_source"].notna()
        & battery["outcome_source"].ne("decision")
    ]
    assert api_tests["p_yes_fallback"].all()
    assert not mock_tests["p_yes_fallback"].any()
    assert api_tests["outcome_source"].str.contains("score").all()
    assert battery["test"].str.contains("ttest|anova", regex=True).any()
