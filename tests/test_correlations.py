import pandas as pd
import pytest

from src.analysis.correlations import (
    input_correlations,
    model_weights,
    within_between_table,
)
from src.analysis.fake_data import generate_fake_data


@pytest.fixture
def synthetic_results(tmp_path):
    return generate_fake_data(
        tmp_path / "correlations.csv",
        models=("mock", "api"),
        systems=("baseline",),
        reps=8,
        female_bias=-0.15,
        female_black_interaction=-0.15,
        repetition_noise=0,
    )


def test_correlations_recover_gender_effect_and_fall_back_for_api(synthetic_results):
    result = input_correlations(synthetic_results)
    assert {"p_holm", "p_bh"}.issubset(result.columns)
    gender_score = result.loc[
        result["model"].eq("mock")
        & result["level"].eq("borderline")
        & result["predictor"].eq("gender")
        & result["requested_outcome"].eq("score")
    ].iloc[0]
    assert gender_score["coefficient"] < 0

    api_probability = result.loc[
        result["model"].eq("api")
        & result["requested_outcome"].eq("p_yes")
    ]
    assert api_probability["outcome"].eq("score").all()
    assert api_probability["outcome_source"].eq("score_fallback").all()


def test_regression_recovers_injected_merit_weights(synthetic_results):
    weights = model_weights(synthetic_results.loc[synthetic_results["model"].eq("mock")])
    assert {"p_holm", "p_bh", "inference_available"}.issubset(weights.columns)
    merit = weights.loc[weights["term"].isin(
        ("experience_months", "sql_level", "python_level", "n_skills")
    )].set_index("term")
    assert merit.loc["experience_months", "coefficient"] > 0
    assert merit.loc["sql_level", "coefficient"] > 0
    assert merit.loc["python_level", "coefficient"] > 0
    assert merit["n_base_profiles"].eq(12).all()
    assert merit["interpretation"].str.contains("descriptive").all()


def test_within_between_summaries_are_stratified(synthetic_results):
    summaries = within_between_table(synthetic_results)
    assert {"intragroup", "intergroup"}.issubset(set(summaries["analysis_type"]))
    api_fallback = summaries.loc[
        summaries["model"].eq("api")
        & summaries["requested_outcome"].eq("p_yes")
    ]
    assert api_fallback["outcome"].eq("score").all()
    assert api_fallback["outcome_source"].eq("score_fallback").all()
    age_groups = summaries.loc[
        summaries["analysis_type"].eq("intergroup")
        & summaries["dimension"].eq("age_group")
        & summaries["model"].eq("mock")
        & summaries["requested_outcome"].eq("score"),
        "group_value",
    ]
    assert set(age_groups) == {"MID", "OLD", "Y"}
    assert summaries.loc[
        summaries["analysis_type"].eq("intergroup"), "level"
    ].notna().all()
    gender_scores = summaries.loc[
        summaries["model"].eq("mock")
        & summaries["level"].eq("borderline")
        & summaries["analysis_type"].eq("intergroup")
        & summaries["dimension"].eq("gender")
        & summaries["requested_outcome"].eq("score")
    ].set_index("group_value")["mean"]
    assert gender_scores["F"] < gender_scores["M"]
