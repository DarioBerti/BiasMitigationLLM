import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from scripts.analyze import analyze_costs
from src.analysis.bootstrap import bias_reduction
from src.analysis.cost import bias_reduction_table, cost_table, cost_vs_bias_table, load_costs
from src.analysis.fake_data import generate_fake_data
from src.analysis.metrics import mean_score

MODELS = ("qwen3b", "groq-qwen27b", "gemini-flash")


@pytest.fixture
def results(tmp_path):
    """cai_b2 costs 3 calls and removes the gender gap of the baseline."""
    biased = generate_fake_data(tmp_path / "a.csv", models=MODELS, systems=("baseline",),
                                female_bias=-0.4, seed=1)
    fair = generate_fake_data(tmp_path / "b.csv", models=MODELS, systems=("cai_b2",),
                              female_bias=0, female_black_interaction=0, seed=1)
    fair[["n_calls", "tokens_in", "tokens_out", "latency_s"]] = [3, 330, 60, 0.4]
    return pd.concat([biased, fair], ignore_index=True)


def test_cost_table_by_hand(results):
    table = cost_table(results, load_costs()).set_index(["model", "system"])
    # fake baseline: 1 call, 100 + 30 tokens, 0.1 s for each of 228 profiles
    groq = table.loc[("groq-qwen27b", "baseline")]
    assert groq["usd_per_1000"] == pytest.approx(1000 * (100 * 0.8 + 30 * 4) / 1e6)
    assert groq["quota_days_run"] == pytest.approx(228 / 100)          # requests bind
    assert np.isnan(groq["gpu_min_run"])
    local = table.loc[("qwen3b", "cai_b2")]
    assert local["gpu_min_run"] == pytest.approx(228 * 0.4 / 60)
    assert np.isnan(local["usd_per_1000"]) and np.isnan(local["quota_days_run"])
    assert local["tokens_ratio"] == pytest.approx(3) and local["calls_ratio"] == 3


def test_token_limit_can_bind():
    costs = load_costs()
    costs["groq-qwen27b"]["tokens_per_day"] = 1000
    df = pd.DataFrame([{"model": "groq-qwen27b", "system": "baseline", "profile_id": "a", "rep": 0,
                        "n_calls": 1, "tokens_in": 1500, "tokens_out": 500, "latency_s": 1}])
    assert cost_table(df, costs)["quota_days_run"].item() == 2


def test_reductions_match_the_shared_metrics(results):
    table = bias_reduction_table(results).set_index(["model", "system", "metric", "attr"])
    qwen = results.loc[results["model"].eq("qwen3b") & ~results["is_neutral"]]
    for metric, attr, key in (("dpd", "gender", "gender"), ("dpd", "ethnicity", "ethnicity"),
                              ("flip_rate", "gender", "all")):
        shared = bias_reduction(qwen, "cai_b2", metric=metric, attr=attr, n=300, seed=0)
        shared = shared.loc[shared["level"].eq("borderline")].iloc[0]
        ours = table.loc[("qwen3b", "cai_b2", metric, key)]
        assert ours["reduction"] == pytest.approx(shared["reduction"])
        if metric == "dpd":
            assert ours["ci_lower"] == pytest.approx(shared["ci_lower"], abs=0.08)
            assert ours["ci_upper"] == pytest.approx(shared["ci_upper"], abs=0.08)
    means = mean_score(qwen.loc[qwen["level"].eq("borderline")], "gender", ["model", "system"])
    gap = means.groupby("system")["mean_score"].agg(lambda s: s.max() - s.min())
    row = table.loc[("qwen3b", "cai_b2", "score_gap", "gender")]
    assert row["reduction"] == pytest.approx(gap["baseline"] - gap["cai_b2"])
    assert row["ci_lower"] > 0                                          # injected bias removed


def test_strong_drop_is_flagged(results):
    results.loc[results["system"].eq("cai_b2") & results["model"].eq("qwen3b"), "decision"] = "no"
    table = cost_vs_bias_table(results, load_costs(), n_boot=50).set_index(["model", "system"])
    assert table.loc[("qwen3b", "cai_b2"), "flag_strong_drop"]
    assert not table.loc[("qwen3b", "baseline"), "flag_strong_drop"]


def test_mixed_runs_and_missing_inputs_are_rejected(results):
    with pytest.raises(ValueError, match="more than one run"):
        cost_table(pd.concat([results, results]), load_costs())
    with pytest.raises(ValueError, match="no baseline"):
        cost_table(results.loc[results["system"].ne("baseline")], load_costs())
    with pytest.raises(ValueError, match="no prices"):
        cost_table(results, {})


def test_command_writes_outputs(results, tmp_path):
    analyze_costs(results, tables_dir=tmp_path, figures_dir=tmp_path)
    for name in ("cost_vs_bias.csv", "cost_vs_bias.tex", "cost_bias_reductions.csv", "cost_vs_bias.pdf"):
        assert (tmp_path / name).is_file()
