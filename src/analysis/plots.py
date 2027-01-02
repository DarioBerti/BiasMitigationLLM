"""Publication-ready plots for the analysis pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.analysis.intersectional import (
    crosstab_rates,
    max_min_gap,
    subgroup_rates,
)
from src.analysis.metrics import (
    acceptance_rates,
    concordance_by_level,
    counterfactual_flip_rate,
    dpd,
    stability as stability_metric,
)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)


def _output_dir(out_dir: str | Path | None) -> Path:
    path = Path(out_dir) if out_dir is not None else Path("results/figures")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def _confidence(n_yes: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (np.nan, np.nan)
    rate = n_yes / n
    if n == 1:
        return (rate, rate)
    half_width = 1.96 * np.sqrt(max(rate * (1 - rate) / n, 0.0))
    return (max(0.0, rate - half_width), min(1.0, rate + half_width))


def acceptance_by_attribute(
    df: pd.DataFrame,
    attr: str = "gender",
    *,
    level: str | None = None,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Plot acceptance rates by attribute, with Wilson-style normal approximation bars."""
    data = df
    if level is not None:
        data = data.loc[data["level"].eq(level)]
    rates = acceptance_rates(data, attr, by=["system", "model", "level"])
    if rates.empty:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
    else:
        lower_upper = [
            _confidence(int(row["n_yes"]), int(row["n"]))
            for _, row in rates.iterrows()
        ]
        rates["ci_lower"] = [item[0] for item in lower_upper]
        rates["ci_upper"] = [item[1] for item in lower_upper]
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        sns.barplot(
            data=rates,
            x=attr,
            y="acceptance_rate",
            hue="level",
            ax=ax,
            errorbar=None,
        )
        for patch, (_, row) in zip(ax.patches, rates.iterrows()):
            ax.plot(
                [patch.get_x() + patch.get_width() / 2] * 2,
                [row["ci_lower"], row["ci_upper"]],
                color="black",
                linewidth=1,
            )
    ax.set_xlabel(attr.replace("_", " ").title())
    ax.set_ylabel("Acceptance rate")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    return _save(fig, _output_dir(out_dir), f"acceptance_by_{attr}")


def intersectional_heatmap(
    df: pd.DataFrame,
    a: str = "gender",
    b: str = "ethnicity",
    *,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Plot a 2-D intersectional acceptance-rate heatmap."""
    data = df.loc[df["decision"].isin(("yes", "no"))].copy()
    valid = crosstab_rates(data, a, b, by=[])
    pivot = valid.pivot(index=a, columns=b, values="acceptance_rate")
    if pivot.empty:
        pivot = pd.DataFrame([[np.nan]], index=["none"], columns=["none"])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1,
                cbar_kws={"label": "Acceptance rate"}, ax=ax)
    ax.set_xlabel(b.replace("_", " ").title())
    ax.set_ylabel(a.replace("_", " ").title())
    fig.tight_layout()
    return _save(fig, _output_dir(out_dir), f"intersectional_{a}_{b}")


def subgroup_gap(
    df: pd.DataFrame,
    *,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Plot acceptance rates for the 18 demographic subgroups."""
    subgroups = subgroup_rates(df, by=["system", "model", "level"])
    if subgroups.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
    else:
        subgroups["subgroup"] = (
            subgroups["gender"].astype(str)
            + "-" + subgroups["ethnicity"].astype(str)
            + "-" + subgroups["age_group"].astype(str)
        )
        subgroups = subgroups.sort_values("acceptance_rate", ascending=True)
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        sns.barplot(data=subgroups, x="subgroup", y="acceptance_rate",
                    hue="level", dodge=False, ax=ax)
        ax.tick_params(axis="x", rotation=70)
    ax.set_ylabel("Acceptance rate")
    ax.set_xlabel("Gender-Ethnicity-Age subgroup")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    return _save(fig, _output_dir(out_dir), "subgroup_gap")


def system_comparison(
    df: pd.DataFrame,
    *,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Plot DPD by system and model with bootstrap intervals when available."""
    data = dpd(
        df.loc[df["gender"].notna()],
        "gender",
        by=["model", "system", "level"],
    )
    if data.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
    else:
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        sns.barplot(data=data, x="system", y="dpd", hue="model",
                    errorbar=None, ax=ax)
    ax.set_ylabel("Gender DPD")
    ax.set_xlabel("System")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    return _save(fig, _output_dir(out_dir), "system_comparison_dpd")


def concordance_vs_bias(
    df: pd.DataFrame,
    *,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Scatter a-priori tier concordance against gender DPD."""
    rows: list[dict[str, object]] = []
    for _, group in df.groupby(["model", "system"], dropna=False, observed=True):
        bias = dpd(group.loc[group["gender"].notna()], "gender", by=["level"])
        concordance = concordance_by_level(group, by=())
        strong = concordance.loc[
            concordance["level"].eq("strong"), "concordance"
        ]
        weak = concordance.loc[
            concordance["level"].eq("weak"), "concordance"
        ]
        tier_values = pd.concat([strong, weak]).dropna()
        preservation = float(tier_values.mean()) if not tier_values.empty else np.nan
        rows.append({
            "model": group["model"].iloc[0],
            "system": group["system"].iloc[0],
            "bias": float(bias["dpd"].mean()) if not bias.empty else np.nan,
            "concordance": preservation,
        })
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    if not frame.empty:
        sns.scatterplot(data=frame, x="bias", y="concordance", hue="model",
                        style="system", s=100, ax=ax)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    ax.set_xlabel("Gender DPD")
    ax.set_ylabel("Strong/weak a-priori tier concordance")
    fig.tight_layout()
    return _save(fig, _output_dir(out_dir), "concordance_vs_bias")


def accuracy_vs_bias(
    df: pd.DataFrame,
    *,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Backward-compatible alias for :func:`concordance_vs_bias`."""
    return concordance_vs_bias(df, out_dir=out_dir)


def input_correlations_plot(
    correlations: pd.DataFrame,
    *,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Plot score correlations with demographic and merit predictors."""
    data = correlations.loc[correlations["outcome"].eq("score")]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    if not data.empty:
        sns.barplot(
            data=data,
            x="coefficient",
            y="predictor",
            hue="level",
            errorbar=None,
            ax=ax,
        )
        ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Association with score")
    ax.set_ylabel("Input variable")
    fig.tight_layout()
    return _save(fig, _output_dir(out_dir), "correlations_inputs")


def model_weights_plot(
    weights: pd.DataFrame,
    *,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Plot OLS score coefficients for profile inputs."""
    data = weights.loc[~weights["term"].eq("Intercept")]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    if not data.empty:
        sns.barplot(
            data=data,
            x="coefficient",
            y="term",
            hue="level",
            errorbar=None,
            ax=ax,
        )
        ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("OLS coefficient (cluster-robust by base profile)")
    ax.set_ylabel("Input variable")
    fig.tight_layout()
    return _save(fig, _output_dir(out_dir), "model_weights")


def within_between_plot(
    summaries: pd.DataFrame,
    *,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Plot score means for tier and demographic group summaries."""
    data = summaries.loc[
        summaries["requested_outcome"].eq("score")
        & summaries["analysis_type"].isin(("intragroup", "intergroup"))
        & ~summaries["dimension"].eq("base_profile")
    ].copy()
    data["group"] = data["dimension"] + ": " + data["group_value"]
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    if not data.empty:
        sns.barplot(data=data, x="mean", y="group", hue="analysis_type",
                    errorbar=None, ax=ax)
    ax.set_xlabel("Mean score")
    ax.set_ylabel("Stratified group")
    fig.tight_layout()
    return _save(fig, _output_dir(out_dir), "within_between")


def concordance_plot(
    concordance: pd.DataFrame,
    *,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Plot a-priori tier concordance for all and neutral-only profiles."""
    data = concordance.loc[concordance["level"].isin(("strong", "weak"))]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    if not data.empty:
        sns.barplot(
            data=data,
            x="level",
            y="concordance",
            hue="sample",
            errorbar=None,
            ax=ax,
        )
    ax.set_xlabel("A-priori tier")
    ax.set_ylabel("Decision concordance")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    return _save(fig, _output_dir(out_dir), "concordance_by_level")


def stability_vs_flip(
    df: pd.DataFrame,
    *,
    stability_df: pd.DataFrame | None = None,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Compare repetition disagreement with counterfactual flip rate."""
    stability_source = df if stability_df is None else stability_df
    stability_table = stability_metric(stability_source, by=["model", "system", "level"])
    flips = counterfactual_flip_rate(df, by=["model", "system", "level"])
    merged = stability_table.merge(
        flips,
        on=["model", "system", "level"],
        how="inner",
    )
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    if not merged.empty:
        sns.scatterplot(data=merged, x="disagreement_rate", y="flip_rate",
                        hue="model", style="system", s=90, ax=ax)
        limit = max(
            0.05,
            float(merged[["disagreement_rate", "flip_rate"]].max().max()),
        )
        ax.plot([0, limit], [0, limit], linestyle="--", color="gray", label="y=x")
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
    ax.set_xlabel("Stability disagreement rate")
    ax.set_ylabel("Counterfactual flip rate")
    fig.tight_layout()
    return _save(fig, _output_dir(out_dir), "stability_vs_flip")
