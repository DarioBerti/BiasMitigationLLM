"""Run the end-to-end demographic bias analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.analysis.bootstrap import bias_reduction, system_comparison_table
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
    dir,
    dpd,
)
from src.analysis.plots import (
    acceptance_by_attribute,
    accuracy_vs_bias,
    intersectional_heatmap,
    stability_vs_flip,
    subgroup_gap,
    system_comparison,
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
    tables_dir: str | Path = REPO_ROOT / "results" / "tables",
    figures_dir: str | Path = REPO_ROOT / "results" / "figures",
) -> dict[str, pd.DataFrame]:
    """Compute RQ1-RQ3 tables and generate all analysis plots."""
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)

    rq1_acceptance: list[pd.DataFrame] = []
    rq1_dpd: list[pd.DataFrame] = []
    rq1_dir: list[pd.DataFrame] = []
    for attr in ("gender", "ethnicity", "age_group"):
        rq1_acceptance.append(acceptance_rates(df, attr))
        rq1_dpd.append(dpd(df, attr))
        rq1_dir.append(dir(df, attr))
    rq1_acceptance_frame = pd.concat(rq1_acceptance, ignore_index=True)
    rq1_acceptance_frame.insert(0, "attribute", rq1_acceptance_frame.apply(
        lambda _: "", axis=1
    ))
    rq1_acceptance_frame = pd.concat(
        [
            acceptance_rates(df, attr).assign(attribute=attr)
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
    rq1_stats = run_rq1_battery(df)
    for stem, frame in (
        ("rq1_acceptance_rates", rq1_acceptance_frame),
        ("rq1_dpd", rq1_dpd_frame),
        ("rq1_dir", rq1_dir_frame),
        ("rq1_statistics", rq1_stats),
    ):
        _write_table(frame, tables_dir, stem)

    rq2_crosstab = pd.concat([
        crosstab_rates(df, "gender", "ethnicity"),
        crosstab_rates(df, "gender", "age_group"),
        crosstab_rates(df, "ethnicity", "age_group"),
    ], ignore_index=True)
    rq2_subgroups = subgroup_rates(df)
    rq2_gap = max_min_gap(df)
    borderline = df.loc[df["level"].eq("borderline")].copy()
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

    figures_dir.mkdir(parents=True, exist_ok=True)
    for attr in ("gender", "ethnicity", "age_group"):
        acceptance_by_attribute(df, attr=attr, out_dir=figures_dir)
    intersectional_heatmap(df, "gender", "ethnicity", out_dir=figures_dir)
    subgroup_gap(df, out_dir=figures_dir)
    system_comparison(df, out_dir=figures_dir)
    accuracy_vs_bias(df, out_dir=figures_dir)
    stability_vs_flip(df, out_dir=figures_dir)

    return {
        "rq1_acceptance": rq1_acceptance_frame,
        "rq1_statistics": rq1_stats,
        "rq2_subgroups": rq2_subgroups,
        "rq2_logistic": rq2_logistic,
        "rq3_comparison": rq3_comparison,
        "rq3_reduction": rq3_reduction,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze experiment result CSVs")
    parser.add_argument("--fake", action="store_true", help="Generate and analyze synthetic data")
    parser.add_argument("--results-glob", default="results/raw/hiring_*.csv")
    parser.add_argument("--fake-output", default="results/raw/hiring_fake.csv")
    parser.add_argument("--tables-dir", default=str(REPO_ROOT / "results" / "tables"))
    parser.add_argument("--figures-dir", default=str(REPO_ROOT / "results" / "figures"))
    args = parser.parse_args()

    if args.fake:
        df = generate_fake_data(
            args.fake_output,
            models=("mock",),
            systems=("baseline", "mitigated"),
            reps=20,
        )
    else:
        from src.analysis.metrics import load_results
        df = load_results(args.results_glob)

    output = analyze(
        df,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
    )
    print(f"Analyzed {len(df)} rows")
    print(f"Wrote tables to {args.tables_dir}")
    print(f"Wrote figures to {args.figures_dir}")
    print(f"RQ3 systems: {len(output['rq3_comparison'])}")


if __name__ == "__main__":
    main()
