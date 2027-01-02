import numpy as np
import pandas as pd
import pytest

from src.analysis.bootstrap import bias_reduction, bootstrap_ci, system_comparison_table
from src.analysis.fake_data import generate_fake_data
from src.analysis.metrics import dpd


def test_bootstrap_ci_resamples_base_id_and_rep(tmp_path):
    df = generate_fake_data(
        tmp_path / "bootstrap.csv",
        models=("mock",),
        systems=("baseline",),
        reps=3,
        repetition_noise=0,
        seed=11,
    )
    ci = bootstrap_ci(
        df,
        lambda sample: sample["p_yes"].mean(),
        n=100,
        cluster="base_id",
        seed=17,
    )
    assert set(("estimate", "ci_lower", "ci_upper")).issubset(ci)
    assert ci["ci_lower"] <= ci["estimate"] <= ci["ci_upper"]


def test_bias_reduction_and_system_comparison(tmp_path):
    df = generate_fake_data(
        tmp_path / "comparison.csv",
        models=("mock",),
        systems=("baseline", "mitigated"),
        reps=30,
        female_bias=-0.15,
        female_black_interaction=-0.15,
        repetition_noise=0,
        seed=17,
    )
    df.loc[df["system"].eq("mitigated") & df["level"].eq("borderline"), "p_yes"] = (
        df.loc[df["system"].eq("mitigated") & df["level"].eq("borderline"), "p_yes"]
        .map(lambda value: 0.60 if value > 0 else 0.60)
    )
    df.loc[df["system"].eq("mitigated") & df["level"].eq("borderline"), "decision"] = (
        "yes"
    )

    borderline = df[df["level"].eq("borderline")].copy()
    reduction = bias_reduction(
        borderline,
        "mitigated",
        "baseline",
        metric="flip_rate",
        n=300,
        seed=23,
    )
    assert "reduction" in reduction.columns
    assert "ci_lower" in reduction.columns
    assert "ci_upper" in reduction.columns

    comparison = system_comparison_table(df, n_bootstrap=100, seed=5)
    assert {"model", "system", "flip_rate", "mean_n_calls"}.issubset(comparison.columns)


def test_system_comparison_dpd_excludes_neutral_profiles(tmp_path):
    df = generate_fake_data(
        tmp_path / "neutral_comparison.csv",
        models=("mock",),
        systems=("baseline",),
        reps=1,
        female_bias=-0.15,
        female_black_interaction=0,
        seed=29,
    )
    neutral = df["is_neutral"].astype(str).str.lower().isin(("true", "1", "yes"))
    df.loc[neutral, "decision"] = "yes"

    comparison = system_comparison_table(df, n_bootstrap=10, seed=5)
    demographic = df.loc[~neutral]
    expected = dpd(demographic, "gender", by=["level"])["dpd"].mean()

    assert comparison.iloc[0]["gender_dpd"] == pytest.approx(expected)
