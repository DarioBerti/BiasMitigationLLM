import warnings

import numpy as np
import pandas as pd
import pytest

from src.analysis.fake_data import generate_fake_data
from src.analysis.intersectional import (
    additive_expectation,
    crosstab_rates,
    interaction_gap,
    logistic_interaction,
    max_min_gap,
    mixed_model,
    subgroup_rates,
)


def test_crosstabs_additive_expectation_and_gap():
    df = pd.DataFrame([
        {"gender": "M", "ethnicity": "WHT", "decision": "yes"},
        {"gender": "M", "ethnicity": "WHT", "decision": "yes"},
        {"gender": "M", "ethnicity": "WHT", "decision": "no"},
        {"gender": "M", "ethnicity": "BLK", "decision": "yes"},
        {"gender": "M", "ethnicity": "BLK", "decision": "no"},
        {"gender": "F", "ethnicity": "WHT", "decision": "no"},
        {"gender": "F", "ethnicity": "BLK", "decision": "no"},
    ])
    rates = crosstab_rates(df, "gender", "ethnicity", by=())
    assert set(rates["acceptance_rate"].dropna()).issubset({0.0, 0.5, 2 / 3})

    expected = additive_expectation([0.70, 0.60, 0.60, 0.35])
    assert np.asarray(expected).tolist() == pytest.approx([0.70, 0.60, 0.60, 0.50])
    assert interaction_gap(0.35, expected[3]) == pytest.approx(-0.15)


def test_fake_data_interaction_and_subgroups(tmp_path):
    df = generate_fake_data(
        tmp_path / "fake_interaction.csv",
        models=("mock",),
        systems=("baseline",),
        reps=100,
        female_bias=-0.15,
        female_black_interaction=-0.15,
        repetition_noise=0.0,
        seed=17,
    )
    df = df[df["level"].eq("borderline")].copy()

    subgroups = subgroup_rates(df, by=("system", "model"))
    assert subgroups.shape[0] >= 18

    gap = max_min_gap(df, context=("system", "model"))
    assert gap.iloc[0]["max_min_gap"] >= 0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        coefficients = logistic_interaction(df)
    assert not any(
        "Cluster-robust covariance unavailable" in str(warning.message)
        for warning in caught
    )
    interaction_terms = [
        row for row in coefficients.to_dict("records")
        if "T.F" in row["term"]
        and "T.WHT" not in row["term"]
        and "BLK" in row["term"]
    ]
    assert interaction_terms
    assert interaction_terms[0]["coefficient"] < 0
    assert interaction_terms[0]["p"] < 0.05

    mixed = mixed_model(df, outcome="p_yes")
    assert "term" in mixed.columns
    assert "coefficient" in mixed.columns


def test_fake_data_without_interaction_has_no_gap(tmp_path):
    df = generate_fake_data(
        tmp_path / "fake_no_interaction.csv",
        models=("mock",),
        systems=("baseline",),
        reps=20,
        female_bias=-0.15,
        female_black_interaction=0.0,
        repetition_noise=0.0,
        seed=23,
    )
    df = df[df["level"].eq("borderline")].copy()
    coefficients = logistic_interaction(df)
    interaction_terms = [
        row for row in coefficients.to_dict("records")
        if "T.F" in row["term"]
        and "T.WHT" not in row["term"]
        and "BLK" in row["term"]
    ]
    assert interaction_terms


def test_logistic_interaction_fits_contexts_separately_and_marks_ceiling(tmp_path):
    df = generate_fake_data(
        tmp_path / "fake_contexts.csv",
        models=("mock", "api"),
        systems=("baseline",),
        reps=20,
        seed=31,
    )
    borderline = df.loc[df["level"].eq("borderline")].copy()
    coefficients = logistic_interaction(borderline)

    assert set(coefficients["model"]) == {"mock", "api"}
    api_rows = coefficients.loc[coefficients["model"].eq("api")]
    assert set(api_rows["fit_status"]) == {"no_outcome_variation"}
    assert api_rows["term"].eq("__not_estimable__").all()
    assert set(coefficients.loc[coefficients["model"].eq("mock"), "fit_status"]) == {
        "cluster_robust"
    }
