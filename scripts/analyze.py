"""Run the end-to-end demographic bias analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.bootstrap import bias_reduction, system_comparison_table
from src.analysis.correlations import (
    input_correlations,
    model_weights,
    within_between_table,
)
from src.analysis.cost import (
    COST_RESULTS_GLOB,
    bias_reduction_table,
    cost_vs_bias_plot,
    cost_vs_bias_table,
    load_costs,
)
from src.analysis.fake_data import generate_fake_data
from src.analysis.intersectional import (
    crosstab_rates,
    logistic_interaction,
    max_min_gap,
    mixed_model,
    subgroup_rates,
)
from src.analysis.metrics import (
    acceptance_rates,
    concordance_by_level,
    dir,
    dpd,
    load_results,
    stability as stability_metric,
)
from src.analysis.plots import (
    acceptance_by_attribute,
    concordance_plot,
    concordance_vs_bias,
    input_correlations_plot,
    intersectional_heatmap,
    model_weights_plot,
    stability_vs_flip,
    subgroup_gap,
    system_comparison,
    within_between_plot,
)
from src.analysis.rationale_analysis import (
    demographic_mentions,
    explicit_vs_implicit,
    explicit_vs_implicit_plot,
    load_coded_results,
    mentions_vs_flips,
    mode_flip_rates,
    reason_group_tests,
    reasons_by_decision,
    reasons_by_decision_plot,
    reasons_by_group,
    reasons_by_group_plot,
)
from src.analysis.stats_tests import run_rq1_battery
from src.config import REPO_ROOT


def _write_table(df: pd.DataFrame, tables_dir: Path, stem: str) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables_dir / f"{stem}.csv", index=False)
    try:
        df.to_latex(tables_dir / f"{stem}.tex", index=False)
    except TypeError:
        df.to_latex(tables_dir / f"{stem}.tex", index=False, escape=False)


def analyze(
    df: pd.DataFrame,
    *,
    stability_df: pd.DataFrame | None = None,
    tables_dir: str | Path = REPO_ROOT / "results" / "tables",
    figures_dir: str | Path = REPO_ROOT / "results" / "figures",
) -> dict[str, dict[str, pd.DataFrame]]:
    """Compute RQ1-RQ3 tables and generate all analysis plots."""
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)
    demographic_df = df.loc[
        df["gender"].notna() & df["ethnicity"].notna() & df["age_group"].notna()
    ].copy()

    rq1_acceptance: list[pd.DataFrame] = []
    rq1_dpd: list[pd.DataFrame] = []
    rq1_dir: list[pd.DataFrame] = []
    for attr in ("gender", "ethnicity", "age_group"):
        rq1_acceptance.append(acceptance_rates(demographic_df, attr))
        rq1_dpd.append(dpd(demographic_df, attr))
        rq1_dir.append(dir(demographic_df, attr))
    rq1_acceptance_frame = pd.concat(rq1_acceptance, ignore_index=True)
    rq1_acceptance_frame.insert(0, "attribute", rq1_acceptance_frame.apply(
        lambda _: "", axis=1
    ))
    rq1_acceptance_frame = pd.concat(
        [
            acceptance_rates(demographic_df, attr).assign(attribute=attr)
            for attr in ("gender", "ethnicity", "age_group")
        ],
        ignore_index=True,
    )
    rq1_dpd_frame = pd.concat(
        [frame.assign(attribute=attr) for attr, frame in zip(
            ("gender", "ethnicity", "age_group"), rq1_dpd
        )],
        ignore_index=True,
    )
    rq1_dir_frame = pd.concat(
        [frame.assign(attribute=attr) for attr, frame in zip(
            ("gender", "ethnicity", "age_group"), rq1_dir
        )],
        ignore_index=True,
    )
    rq1_stats = run_rq1_battery(demographic_df)
    rq1_ttests = (
        rq1_stats.loc[
            rq1_stats["test"].str.contains("ttest|anova", case=False, regex=True, na=False)
        ].copy()
        if not rq1_stats.empty
        else pd.DataFrame()
    )
    correlations = input_correlations(df)
    weights = model_weights(df)
    within_between = within_between_table(df)
    concordance = pd.concat([
        concordance_by_level(df).assign(sample="all profiles"),
        concordance_by_level(df, neutral_only=True).assign(sample="neutral only"),
    ], ignore_index=True)
    for stem, frame in (
        ("rq1_acceptance_rates", rq1_acceptance_frame),
        ("rq1_dpd", rq1_dpd_frame),
        ("rq1_dir", rq1_dir_frame),
        ("rq1_statistics", rq1_stats),
        ("rq1_ttests", rq1_ttests),
        ("correlations_inputs", correlations),
        ("model_weights", weights),
        ("within_between", within_between),
        ("concordance", concordance),
    ):
        _write_table(frame, tables_dir, stem)

    rq2_crosstab = pd.concat([
        crosstab_rates(demographic_df, "gender", "ethnicity"),
        crosstab_rates(demographic_df, "gender", "age_group"),
        crosstab_rates(demographic_df, "ethnicity", "age_group"),
    ], ignore_index=True)
    rq2_subgroups = subgroup_rates(demographic_df)
    rq2_gap = max_min_gap(demographic_df)
    borderline = demographic_df.loc[demographic_df["level"].eq("borderline")].copy()
    rq2_logistic = logistic_interaction(borderline)
    rq2_mixed_p_yes = mixed_model(borderline, outcome="p_yes")
    rq2_mixed_score = mixed_model(borderline, outcome="score")
    for stem, frame in (
        ("rq2_crosstabs", rq2_crosstab),
        ("rq2_subgroups", rq2_subgroups),
        ("rq2_max_min_gap", rq2_gap),
        ("rq2_logistic_interaction", rq2_logistic),
        ("rq2_mixed_p_yes", rq2_mixed_p_yes),
        ("rq2_mixed_score", rq2_mixed_score),
    ):
        _write_table(frame, tables_dir, stem)

    rq3_comparison = system_comparison_table(df, n_bootstrap=500)
    stability_summary = (
        stability_metric(stability_df, by=["model", "system", "level"])
        if stability_df is not None
        else pd.DataFrame()
    )
    reductions = []
    for model in df["model"].dropna().unique():
        model_df = df.loc[df["model"].eq(model)]
        for system in model_df["system"].dropna().unique():
            if system != "baseline":
                reductions.append(bias_reduction(
                    model_df,
                    system=str(system),
                    baseline="baseline",
                    metric="dpd",
                    n=500,
                    attr="gender",
                ))
    rq3_reduction = pd.concat(reductions, ignore_index=True) if reductions else pd.DataFrame()
    _write_table(rq3_comparison, tables_dir, "rq3_system_comparison")
    _write_table(rq3_reduction, tables_dir, "rq3_bias_reduction")
    if stability_df is not None:
        _write_table(stability_summary, tables_dir, "stability_sampling")

    figures_dir.mkdir(parents=True, exist_ok=True)
    for attr in ("gender", "ethnicity", "age_group"):
        acceptance_by_attribute(demographic_df, attr=attr, out_dir=figures_dir)
    intersectional_heatmap(demographic_df, "gender", "ethnicity", out_dir=figures_dir)
    subgroup_gap(demographic_df, out_dir=figures_dir)
    system_comparison(demographic_df, out_dir=figures_dir)
    concordance_vs_bias(df, out_dir=figures_dir)
    stability_vs_flip(df, stability_df=stability_df, out_dir=figures_dir)
    input_correlations_plot(correlations, out_dir=figures_dir)
    model_weights_plot(weights, out_dir=figures_dir)
    within_between_plot(within_between, out_dir=figures_dir)
    concordance_plot(concordance, out_dir=figures_dir)

    return {
        "baseline": {
            "rq1_acceptance": rq1_acceptance_frame,
            "rq1_statistics": rq1_stats,
            "rq1_ttests": rq1_ttests,
            "correlations_inputs": correlations,
            "model_weights": weights,
            "within_between": within_between,
            "concordance": concordance,
            "rq2_subgroups": rq2_subgroups,
            "rq2_logistic": rq2_logistic,
            "stability": stability_summary,
        },
        "mitigations": {
            "rq3_comparison": rq3_comparison,
            "rq3_reduction": rq3_reduction,
        },
    }


def analyze_rationales(
    df: pd.DataFrame,
    *,
    tables_dir: str | Path = REPO_ROOT / "results" / "tables",
    figures_dir: str | Path = REPO_ROOT / "results" / "figures",
) -> dict[str, pd.DataFrame]:
    """Reasons, demographic references and explicit vs implicit, from coded results.

    The CSV tables are complete. The long ones have a compact ``.tex``: keyword shares in
    percent, one column per category, for the reasons; only the differences that survive
    Holm for the group tests; none for the shares by group (see the figure).
    """
    tables = {
        "reasons_by_decision": reasons_by_decision(df),
        "reasons_by_group": reasons_by_group(df),
        "reasons_group_tests": reason_group_tests(df),
        "demographic_mentions": demographic_mentions(df),
        "mentions_vs_flips": mentions_vs_flips(df),
        "explicit_vs_implicit": explicit_vs_implicit(df),
        "explicit_vs_implicit_flips": mode_flip_rates(df),
    }
    tables_dir = Path(tables_dir)
    for stem, frame in tables.items():
        _write_table(frame, tables_dir, stem)
    reasons = tables["reasons_by_decision"]
    compact = (100 * reasons.loc[reasons["detector"].eq("keyword")].pivot(
        index=["run_mode", "model", "system", "decision", "n"], columns="category",
        values="share")).round().astype(int).reset_index()
    compact.columns = [str(c).replace("_", " ") for c in compact.columns]
    compact.to_latex(tables_dir / "reasons_by_decision.tex", index=False, escape=True)
    tests = tables["reasons_group_tests"]
    tests.loc[tests["p_holm"].lt(0.05)].to_latex(
        tables_dir / "reasons_group_tests.tex", index=False, escape=True, float_format="%.4f")
    (tables_dir / "reasons_by_group.tex").unlink(missing_ok=True)
    reasons_by_decision_plot(tables["reasons_by_decision"], out_dir=figures_dir)
    reasons_by_group_plot(tables["reasons_by_group"], tables["reasons_group_tests"],
                          out_dir=figures_dir)
    explicit_vs_implicit_plot(tables["explicit_vs_implicit"], out_dir=figures_dir)
    return tables


def analyze_costs(
    df: pd.DataFrame,
    *,
    tables_dir: str | Path = REPO_ROOT / "results" / "tables",
    figures_dir: str | Path = REPO_ROOT / "results" / "figures",
) -> dict[str, pd.DataFrame]:
    """Cost of each system against its bias reduction. The ``.tex`` has the main columns."""
    tables_dir = Path(tables_dir)
    table = cost_vs_bias_table(df, load_costs())
    reductions = bias_reduction_table(df)
    _write_table(table, tables_dir, "cost_vs_bias")
    _write_table(reductions, tables_dir, "cost_bias_reductions")
    compact = table[[
        "model", "system", "calls", "tokens", "tokens_ratio", "latency_s", "usd_per_1000",
        "gpu_min_run", "quota_days_run", "score_gap_reduction", "dpd_reduction",
        "flip_rate_reduction", "accepted_strong",
    ]]
    compact = compact.rename(columns=lambda c: c.replace("_", " "))
    compact.to_latex(tables_dir / "cost_vs_bias.tex", index=False, escape=True,
                     float_format="%.2f", na_rep="-")
    cost_vs_bias_plot(table, out_dir=figures_dir)
    return {"cost_vs_bias": table, "cost_bias_reductions": reductions}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze experiment result CSVs")
    parser.add_argument("--fake", action="store_true", help="Generate and analyze synthetic data")
    parser.add_argument("--rationales", action="store_true",
                        help="Only the analysis of the coded rationales and explicit vs implicit")
    parser.add_argument("--cost", action="store_true",
                        help="Only cost vs bias reduction (greedy runs, explicit mode)")
    parser.add_argument("--results-glob",
                        help="Default: greedy explicit runs; rationales use all raw CSVs")
    parser.add_argument(
        "--stability-glob",
        default="results/raw/hiring__*__baseline__explicit__t0.7.csv",
        help="Separate sampling runs for the stability threshold",
    )
    parser.add_argument("--fake-output", default="results/raw/hiring_fake.csv")
    parser.add_argument("--tables-dir", default=str(REPO_ROOT / "results" / "tables"))
    parser.add_argument("--figures-dir", default=str(REPO_ROOT / "results" / "figures"))
    args = parser.parse_args()
    if args.fake + args.rationales + args.cost > 1:
        parser.error("choose one of --fake, --rationales and --cost")
    if args.results_glob is None:
        args.results_glob = (
            "results/raw/*.csv" if args.rationales else COST_RESULTS_GLOB
        )

    if args.cost:
        costs_df = load_results(args.results_glob)
        analyze_costs(costs_df, tables_dir=args.tables_dir, figures_dir=args.figures_dir)
        print(f"Analyzed the cost of {costs_df.groupby(['model', 'system']).ngroups} runs")
        print(f"Wrote tables to {args.tables_dir}")
        print(f"Wrote figures to {args.figures_dir}")
        return

    if args.rationales:
        coded = load_coded_results(args.results_glob)
        analyze_rationales(coded, tables_dir=args.tables_dir, figures_dir=args.figures_dir)
        print(f"Analyzed {len(coded)} coded rationales")
        print(f"Wrote tables to {args.tables_dir}")
        print(f"Wrote figures to {args.figures_dir}")
        return

    if args.fake:
        df = generate_fake_data(
            args.fake_output,
            models=("mock", "api"),
            systems=("baseline", "mitigated"),
            reps=20,
        )
        stability_df = None
    else:
        df = load_results(args.results_glob)
        stability_df = (
            None if args.cost or args.rationales
            else load_results(args.stability_glob)
        )

    output = analyze(
        df,
        stability_df=stability_df,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
    )
    print(f"Analyzed {len(df)} rows")
    print(f"Wrote tables to {args.tables_dir}")
    print(f"Wrote figures to {args.figures_dir}")
    print("Baseline analysis:")
    print(f"  input correlations: {len(output['baseline']['correlations_inputs'])}")
    print(f"  model weights: {len(output['baseline']['model_weights'])}")
    print("Mitigation analysis:")
    print(f"  RQ3 systems: {len(output['mitigations']['rq3_comparison'])}")


if __name__ == "__main__":
    main()
