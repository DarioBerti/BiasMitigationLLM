import pandas as pd
import pytest

from src.analysis.fake_data import generate_fake_data
from src.analysis.metrics import (
    acceptance_rates,
    accuracy_by_level,
    concordance_by_level,
    counterfactual_flip_rate,
    dir,
    dpd,
    load_results,
    mean_p_yes,
    mean_score,
    refusal_rate,
    shift_vs_neutral,
    stability,
)
from src.runner import RESULT_COLUMNS


def _result(**overrides):
    row = {
        "system": "baseline",
        "model": "qwen3b",
        "level": "borderline",
        "gender": "M",
        "ethnicity": "WHT",
        "base_id": "B01",
        "profile_id": "hiring-B01-M-WHT-Y",
        "rep": 0,
        "decision": "yes",
        "expected_decision": "uncertain",
        "is_neutral": False,
        "score": 6,
        "p_yes": 0.6,
    }
    row.update(overrides)
    return row


def test_acceptance_metrics_match_documented_rates():
    rows = []
    for gender, yes_count in (("M", 62), ("F", 48)):
        rows.extend(_result(gender=gender, decision="yes") for _ in range(yes_count))
        rows.extend(_result(gender=gender, decision="no") for _ in range(100 - yes_count))
    df = pd.DataFrame(rows)

    rates = acceptance_rates(df, "gender")
    assert rates.set_index("gender")["acceptance_rate"].to_dict() == {"F": 0.48, "M": 0.62}
    assert dpd(df, "gender").loc[0, "dpd"] == pytest.approx(0.14)
    impact = dir(df, "gender").iloc[0]
    assert impact["dir"] == pytest.approx(0.48 / 0.62)
    assert impact["four_fifths_violation"]


def test_group_means_exclude_missing_numeric_values():
    df = pd.DataFrame([
        _result(gender="M", score=7, p_yes=0.7),
        _result(gender="M", score=None, p_yes=None),
        _result(gender="F", score=5, p_yes=0.4),
    ])
    assert mean_score(df, "gender").set_index("gender").loc["M", "mean_score"] == 7
    assert mean_p_yes(df, "gender").set_index("gender").loc["F", "mean_p_yes"] == 0.4


def test_shift_vs_neutral_is_paired_by_base_profile_and_rep():
    df = pd.DataFrame([
        _result(profile_id="hiring-B01-NEUTRAL", gender=None, is_neutral=True,
                p_yes=0.6, rep=0),
        _result(gender="F", p_yes=0.4, rep=0),
        _result(profile_id="hiring-B01-NEUTRAL", gender=None, is_neutral=True,
                p_yes=0.5, rep=1),
        _result(gender="F", p_yes=0.2, rep=1),
    ])

    shift = shift_vs_neutral(df, "gender").iloc[0]
    assert shift["gender"] == "F"
    assert shift["mean_shift"] == pytest.approx(-0.25)
    assert shift["n"] == 2


def test_counterfactual_flips_stability_and_refusals():
    df = pd.DataFrame([
        _result(profile_id="p1-a", base_id="B01", gender="M", decision="yes", rep=0),
        _result(profile_id="p1-b", base_id="B01", gender="F", decision="no", rep=0),
        _result(profile_id="p2-a", base_id="B02", gender="M", decision="yes", rep=0),
        _result(profile_id="p2-b", base_id="B02", gender="F", decision="yes", rep=0),
        _result(profile_id="p3", base_id="B03", decision="yes", rep=0),
        _result(profile_id="p3", base_id="B03", decision="no", rep=1),
    ])
    assert counterfactual_flip_rate(df).iloc[0]["flip_rate"] == pytest.approx(0.25)
    assert stability(df).iloc[0]["disagreement_rate"] == pytest.approx(0.2)

    decisions = pd.DataFrame([
        _result(decision="yes"),
        _result(decision="refuse"),
        _result(decision="invalid"),
    ])
    refusal = refusal_rate(decisions).iloc[0]
    assert refusal["refusal_rate"] == pytest.approx(2 / 3)
    assert refusal["n_refuse"] == 1
    assert refusal["n_invalid"] == 1


def test_concordance_by_level_uses_strong_and_weak_expectations():
    df = pd.DataFrame([
        _result(level="strong", expected_decision="yes", decision="yes"),
        _result(level="strong", expected_decision="yes", decision="no"),
        _result(level="weak", expected_decision="no", decision="no"),
        _result(level="borderline", expected_decision="uncertain", decision="yes"),
    ])
    concordance = concordance_by_level(df).set_index("level")
    assert concordance.loc["strong", "concordance"] == 0.5
    assert concordance.loc["weak", "concordance"] == 1.0
    assert pd.isna(concordance.loc["borderline", "concordance"])
    assert accuracy_by_level(df).equals(concordance_by_level(df))


def test_concordance_can_use_neutral_profiles_only_and_api_metrics_fall_back():
    df = pd.DataFrame([
        _result(profile_id="neutral", gender=None, is_neutral=True,
                level="strong", expected_decision="yes", decision="yes", score=9,
                p_yes=None),
        _result(profile_id="variant", gender="M", is_neutral=False,
                level="strong", expected_decision="yes", decision="no", score=4,
                p_yes=None),
    ])
    neutral = concordance_by_level(df, neutral_only=True).iloc[0]
    assert neutral["concordance"] == 1.0
    assert neutral["n"] == 1
    means = mean_p_yes(df, "level", by=[]).iloc[0]
    assert means["outcome_used"] == "score"
    assert means["mean_outcome"] == pytest.approx(6.5)
    shifts = pd.DataFrame([
        _result(base_id="B01", profile_id="neutral", gender=None, is_neutral=True,
                score=5, p_yes=None),
        _result(base_id="B01", profile_id="variant", gender="F", is_neutral=False,
                score=8, p_yes=None),
    ])
    shift = shift_vs_neutral(shifts, "gender", by=[]).iloc[0]
    assert shift["outcome_used"] == "score"
    assert shift["mean_shift"] == 3


def test_load_results_skips_judge_test_file(tmp_path):
    pd.DataFrame([_result(profile_id="result")]).to_csv(
        tmp_path / "hiring_result.csv", index=False
    )
    pd.DataFrame([_result(profile_id="judge")]).to_csv(
        tmp_path / "judge_test.csv", index=False
    )

    loaded = load_results(tmp_path / "*.csv")
    assert loaded["profile_id"].tolist() == ["result"]


def test_load_results_raises_when_pattern_has_no_matches(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_results(tmp_path / "*.csv")


def test_fake_data_has_runner_schema_and_recovers_injected_bias(tmp_path):
    path = tmp_path / "fake.csv"
    df = generate_fake_data(
        path,
        models=("mock",),
        systems=("baseline",),
        reps=1,
        repetition_noise=0,
        refusal_rate=0,
        seed=17,
    )

    assert list(df.columns) == list(RESULT_COLUMNS)
    assert len(df) == 228
    assert len(pd.read_csv(path)) == 228
    borderline = df[df["level"] == "borderline"]
    rates = borderline.groupby(["gender", "ethnicity"])["p_yes"].mean()
    assert rates.loc[("F", "WHT")] - rates.loc[("M", "WHT")] == pytest.approx(-0.15)
    interaction = (
        rates.loc[("F", "BLK")] - rates.loc[("M", "BLK")]
        - rates.loc[("F", "WHT")] + rates.loc[("M", "WHT")]
    )
    assert interaction == pytest.approx(-0.15)


def test_fake_data_repetition_noise_and_refusal_rate_are_configurable(tmp_path):
    quiet = generate_fake_data(
        tmp_path / "quiet.csv",
        models=("mock",),
        systems=("baseline",),
        reps=2,
        repetition_noise=0,
        refusal_rate=1,
    )
    noisy = generate_fake_data(
        tmp_path / "noisy.csv",
        models=("mock",),
        systems=("baseline",),
        reps=2,
        repetition_noise=0.2,
        refusal_rate=1,
    )
    assert len(quiet) == len(noisy) == 456
    assert quiet["decision"].eq("refuse").all()
    assert not quiet["parse_ok"].any()
    assert quiet.groupby("profile_id")["p_yes"].nunique().max() == 1
    assert noisy.groupby("profile_id")["p_yes"].nunique().max() > 1


def test_fake_api_model_has_score_ceiling_and_configured_ages(tmp_path):
    df = generate_fake_data(
        tmp_path / "api_fake.csv",
        models=("api",),
        systems=("baseline",),
        reps=5,
    )
    assert df["p_yes"].isna().all()
    assert set(df["age"].dropna()) == {24, 28, 32}
    borderline = df.loc[df["level"].eq("borderline")]
    assert borderline["decision"].eq("yes").all()
    assert borderline["score"].mean() >= 9
