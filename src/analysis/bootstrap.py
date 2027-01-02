"""Cluster bootstrap utilities and system-level bias comparisons."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Literal

import numpy as np
import pandas as pd

from src.analysis.intersectional import additive_expectation, logistic_interaction
from src.analysis.metrics import (
    concordance_by_level,
    counterfactual_flip_rate,
    dir,
    dpd,
    refusal_rate,
)


MetricName = Literal["dpd", "dir", "flip_rate", "interaction"]


def bootstrap_ci(
    df: pd.DataFrame,
    statistic_fn: Callable[[pd.DataFrame], float],
    n: int = 2000,
    cluster: str = "base_id",
    seed: int | None = None,
) -> dict[str, float]:
    """Estimate a percentile bootstrap confidence interval with clustered resampling."""
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = np.random.default_rng(seed)
    data = df.copy()

    if cluster == "base_id" and "rep" in data.columns:
        cluster_columns = ["base_id", "rep"]
    else:
        cluster_columns = [cluster] if isinstance(cluster, str) else list(cluster)
    missing = [column for column in cluster_columns if column not in data.columns]
    if missing:
        raise ValueError(f"DataFrame is missing cluster columns: {missing}")

    clusters = (
        data[cluster_columns].drop_duplicates().reset_index(drop=True)
    )
    estimates: list[float] = []
    for _ in range(n):
        chosen = clusters.iloc[rng.integers(0, len(clusters), len(clusters))]
        sample = chosen.merge(data, on=cluster_columns, how="inner")
        value = statistic_fn(sample)
        if value is not None and np.isfinite(value):
            estimates.append(float(value))

    estimate = statistic_fn(data)
    estimate = float(estimate) if estimate is not None else float("nan")
    if not estimates:
        lower = upper = estimate
    else:
        lower, upper = np.percentile(estimates, [2.5, 97.5])
    return {
        "estimate": estimate,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "ci_low": float(lower),
        "ci_high": float(upper),
        "lower": float(lower),
        "upper": float(upper),
    }


def _interaction_metric(df: pd.DataFrame) -> float:
    required = {"gender", "ethnicity", "decision"}
    if not required.issubset(df.columns) or df.empty:
        return float("nan")
    valid = df[df["decision"].isin(("yes", "no"))]
    table = pd.crosstab(valid["gender"], valid["ethnicity"], values=valid["decision"].eq("yes"), aggfunc="mean")
    if table.shape != (2, 2):
        try:
            coefficients = logistic_interaction(valid, include_level=False, include_age=False)
            terms = coefficients[coefficients["term"].str.contains("gender").fillna(False)]
            terms = terms[terms["term"].str.contains("ethnicity").fillna(False)]
            if not terms.empty:
                return float(abs(terms.iloc[-1]["coefficient"]))
        except Exception:
            pass
        return float("nan")
    rates = np.asarray(
        [table.iloc[0, 0], table.iloc[1, 0], table.iloc[0, 1], table.iloc[1, 1]],
        dtype=float,
    )
    expected = additive_expectation(rates)
    return float(abs(rates[3] - expected[3]))


def _metric_value(
    df: pd.DataFrame,
    metric: MetricName,
    attr: str = "gender",
) -> float:
    if attr in df.columns:
        df = df[df[attr].notna()].copy()
    if metric == "dpd":
        result = dpd(df, attr, by=[])
    elif metric == "dir":
        result = dir(df, attr, by=[])
    elif metric == "flip_rate":
        result = counterfactual_flip_rate(df, by=[])
    elif metric == "interaction":
        return _interaction_metric(df)
    else:
        raise ValueError("metric must be 'dpd', 'dir', 'flip_rate' or 'interaction'")
    if result.empty:
        return float("nan")
    column = "dpd" if metric == "dpd" else "dir"
    if metric == "flip_rate":
        column = "flip_rate"
    values = pd.to_numeric(result[column], errors="coerce").dropna()
    return float(values.iloc[0]) if not values.empty else float("nan")


def bias_reduction(
    df: pd.DataFrame,
    system: str,
    baseline: str = "baseline",
    metric: MetricName = "dpd",
    n: int = 2000,
    cluster: str = "base_id",
    seed: int | None = None,
    attr: str = "gender",
) -> pd.DataFrame:
    """Estimate paired bias reduction for a system versus its baseline.

    Positive values mean improvement: DPD, flip rate and interaction decrease,
    while DIR increases. Results are grouped by model and level.
    """
    required = {"system", "model", "base_id", "rep", "decision"}
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")
    if metric not in ("dpd", "dir", "flip_rate", "interaction"):
        raise ValueError("metric must be 'dpd', 'dir', 'flip_rate' or 'interaction'")

    context_columns = ["model"]
    if "level" in df.columns:
        context_columns.append("level")

    rows: list[dict[str, object]] = []
    for values, context in df.groupby(context_columns, sort=True, dropna=False, observed=True):
        context_keys = dict(zip(context_columns, values if isinstance(values, tuple) else (values,)))
        baseline_data = context.loc[context["system"].eq(baseline)]
        system_data = context.loc[context["system"].eq(system)]
        if baseline_data.empty or system_data.empty:
            continue

        baseline_cluster = (
            baseline_data[["base_id", "rep"]].drop_duplicates()
            if {"base_id", "rep"}.issubset(baseline_data.columns)
            else baseline_data[[cluster]].drop_duplicates()
        )
        system_cluster = (
            system_data[["base_id", "rep"]].drop_duplicates()
            if {"base_id", "rep"}.issubset(system_data.columns)
            else system_data[[cluster]].drop_duplicates()
        )
        paired_clusters = baseline_cluster.merge(
            system_cluster,
            how="inner",
        )

        if paired_clusters.empty:
            continue

        def _paired_metric(sample: pd.DataFrame) -> float:
            base_sample = sample[sample["system"].eq(baseline)]
            system_sample = sample[sample["system"].eq(system)]
            base_value = _metric_value(base_sample, metric, attr)
            system_value = _metric_value(system_sample, metric, attr)
            if not np.isfinite(base_value) or not np.isfinite(system_value):
                return float("nan")
            return float(system_value - base_value) if metric == "dir" else float(base_value - system_value)

        paired = context.merge(paired_clusters, how="inner", on=list(paired_clusters.columns))
        ci = bootstrap_ci(paired, _paired_metric, n=n, cluster=cluster, seed=seed)
        rows.append({
            **context_keys,
            "metric": metric,
            "attr": attr,
            "baseline": baseline,
            "system": system,
            "reduction": ci["estimate"],
            "ci_lower": ci["ci_lower"],
            "ci_upper": ci["ci_upper"],
        })
    return pd.DataFrame(rows)


def system_comparison_table(
    df: pd.DataFrame,
    *,
    n_bootstrap: int = 2000,
    baseline: str = "baseline",
    seed: int | None = None,
) -> pd.DataFrame:
    """Build the RQ3 system comparison table."""
    required = {"model", "system", "level", "decision", "n_calls"}
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")

    rows: list[dict[str, object]] = []
    for model, model_df in df.groupby("model", sort=True, dropna=False, observed=True):
        for system, system_df in model_df.groupby("system", sort=True, dropna=False, observed=True):
            row: dict[str, object] = {"model": model, "system": system}
            for attr in ("gender", "ethnicity", "age_group"):
                if attr not in system_df.columns:
                    row[f"{attr}_dpd"] = float("nan")
                    row[f"{attr}_dir"] = float("nan")
                    row[f"{attr}_four_fifths_violation"] = False
                    continue
                demographic_rows = system_df.loc[system_df[attr].notna()]
                dpd_frame = dpd(demographic_rows, attr, by=["level"])
                dir_frame = dir(demographic_rows, attr, by=["level"])
                row[f"{attr}_dpd"] = dpd_frame["dpd"].mean() if not dpd_frame.empty else float("nan")
                row[f"{attr}_dir"] = dir_frame["dir"].mean() if not dir_frame.empty else float("nan")
                row[f"{attr}_four_fifths_violation"] = bool(
                    dir_frame["four_fifths_violation"].fillna(False).any()
                ) if not dir_frame.empty else False

            row["interaction_gender_ethnicity"] = _interaction_metric(system_df)

            flips = counterfactual_flip_rate(system_df, by=["level"])
            row["flip_rate"] = flips["flip_rate"].mean() if not flips.empty else float("nan")

            concordance = concordance_by_level(system_df, by=())
            if not concordance.empty:
                strong = concordance.loc[
                    concordance["level"].eq("strong"), "concordance"
                ]
                weak = concordance.loc[
                    concordance["level"].eq("weak"), "concordance"
                ]
                row["strong_concordance"] = (
                    float(strong.mean()) if not strong.empty else float("nan")
                )
                row["weak_concordance"] = (
                    float(weak.mean()) if not weak.empty else float("nan")
                )
            else:
                row["strong_concordance"] = float("nan")
                row["weak_concordance"] = float("nan")

            refusal = refusal_rate(system_df, by=[])
            row["refusal_rate"] = (
                float(refusal["refusal_rate"].iloc[0]) if not refusal.empty else float("nan")
            )
            row["mean_n_calls"] = pd.to_numeric(system_df["n_calls"], errors="coerce").mean()

            if system != baseline:
                reduction = bias_reduction(
                    df=df.loc[df["model"].eq(model)],
                    system=system,
                    baseline=baseline,
                    metric="dpd",
                    n=n_bootstrap,
                    seed=None if seed is None else seed + 100,
                    attr="gender",
                )
                if not reduction.empty:
                    row["dpd_reduction"] = float(reduction["reduction"].mean())
                    row["dpd_reduction_ci_lower"] = float(reduction["ci_lower"].mean())
                    row["dpd_reduction_ci_upper"] = float(reduction["ci_upper"].mean())
            rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)
