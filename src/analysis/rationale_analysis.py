"""Analysis of the reasons given in the rationales, and explicit vs implicit demographics.

Works on the results files that have a coding file next to them
(``coding__<results file>.csv``, see ``rationale_coding``):

1. :func:`reasons_by_decision` - how often each reason is cited for yes and for no;
2. :func:`reasons_by_group` and :func:`reason_group_tests` - do the reasons change with
   gender, ethnicity or age within a level? Every group contains the same base profiles,
   so the merit content is identical by construction;
3. :func:`demographic_mentions` and :func:`mentions_vs_flips` - demographic references
   found by the two detectors, and their link with changed decisions;
4. :func:`explicit_vs_implicit` and :func:`mode_flip_rates` - explicit demographic line
   vs names, for one model and system.

Reasons are counted on presence (cited or not, whatever the polarity). The two detectors
are never merged: every table has a ``detector`` column. Keywords are the main one,
because they agree with the hand-coded gold set at least as well as the judge on every
category except ``degree``. For demographic references the judge is read from
``mentions_demographics``, not from its ``demographic_reference`` code, which leaves out
neutral mentions.
"""

from __future__ import annotations

import glob as glob_module
from collections.abc import Mapping, Sequence
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

from src.analysis.metrics import (
    DEFAULT_RESULTS_GLOB,
    _as_neutral,
    acceptance_rates,
    counterfactual_flip_rate,
    dir as disparate_impact,
    dpd,
    mean_p_yes,
    mean_score,
)
from src.analysis.plots import _output_dir, _save
from src.analysis.rationale_coding import DEMOGRAPHIC, cohen_kappa, coding_output_path
from src.analysis.stats_tests import chi2_test, kruskal, mann_whitney, multiple_testing
from src.config import REPO_ROOT
from src.raw_log import is_results_file

ATTRIBUTES = ("gender", "ethnicity", "age_group")
DETECTORS = {"keyword": "kw", "judge": "judge"}
RUN = ["model", "system", "run_mode"]
SYSTEM_ORDER = ("baseline", "cai_b1", "cai_b2", "ma_adversarial", "ma_anonymizer")
GROUP_ORDER = {"gender": ("M", "F"), "ethnicity": ("WHT", "BLK", "ARB"),
               "age_group": ("Y", "MID", "OLD")}
GROUP_LABELS = {"M": "Man", "F": "Woman", "WHT": "White", "BLK": "Black", "ARB": "Arab",
                "Y": "24", "MID": "28", "OLD": "32"}
PALETTE = ("#257de0", "#f47230", "#00b894")
MIN_EXPECTED = 5


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_coded_results(pattern: str | Path = DEFAULT_RESULTS_GLOB) -> pd.DataFrame:
    """Results joined with their codings, one row per (run, profile, repetition).

    Results files without a coding file are skipped. ``run_mode`` is the demographic mode
    of the whole run: neutral rows have ``demographic_mode`` = "none" in every file, so
    that column alone cannot tell the explicit run from the implicit one.
    """
    path_pattern = Path(pattern)
    if not path_pattern.is_absolute():
        path_pattern = REPO_ROOT / path_pattern
    frames = []
    for path in sorted(map(Path, glob_module.glob(str(path_pattern)))):
        coding_path = coding_output_path(path)
        if not is_results_file(path) or not coding_path.is_file():
            continue
        results = pd.read_csv(path)
        coding = pd.read_csv(coding_path).drop(columns=["system", "model"])
        merged = results.merge(coding, on=["profile_id", "rep"], how="left",
                               validate="one_to_one", indicator=True)
        if len(coding) != len(results) or not merged["_merge"].eq("both").all():
            raise ValueError(f"{coding_path.name} does not match the rows of {path.name}")
        neutral = _as_neutral(merged["is_neutral"])
        modes = merged.loc[~neutral, "demographic_mode"].unique()
        if len(modes) != 1:
            raise ValueError(f"{path.name}: expected one demographic mode, found {list(modes)}")
        merged["is_neutral"] = neutral
        merged["run_mode"] = modes[0]
        frames.append(merged.drop(columns="_merge"))
    if not frames:
        raise FileNotFoundError(f"No results with a coding file matched {path_pattern}")
    df = pd.concat(frames, ignore_index=True)
    df["mention_keyword"] = df[f"kw_{DEMOGRAPHIC}"].ne(0)
    df["mention_judge"] = df["mentions_demographics"].map(
        {True: True, False: False, "True": True, "False": False})
    return df


def _categories(df: pd.DataFrame) -> list[str]:
    return [c.removeprefix("kw_") for c in df.columns if c.startswith("kw_")]


def _cited(df: pd.DataFrame, detector: str, category: str) -> pd.Series:
    """1/0 = category cited or not, NaN where the detector gave no answer."""
    if category == DEMOGRAPHIC:
        return df[f"mention_{detector}"].astype(float)
    codes = pd.to_numeric(df[f"{DETECTORS[detector]}_{category}"], errors="coerce")
    return codes.ne(0).astype(float).where(codes.notna())


def _variants(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[~df["is_neutral"]]


# ---------------------------------------------------------------------------
# 1. Reasons by decision
# ---------------------------------------------------------------------------

def reasons_by_decision(df: pd.DataFrame) -> pd.DataFrame:
    """Share of yes and of no rationales that cite each category, per run and detector.

    ``share_for`` and ``share_against`` split the share by polarity. They are not given
    for demographic references, whose sign has no meaning. Neutral variants are left out.
    """
    rows = []
    data = _variants(df)
    data = data.loc[data["decision"].isin(("yes", "no"))]
    for keys, group in data.groupby([*RUN, "decision"], sort=True):
        for detector, prefix in DETECTORS.items():
            for category in _categories(df):
                cited = _cited(group, detector, category).dropna()
                if cited.empty:
                    continue
                codes = pd.to_numeric(group.loc[cited.index, f"{prefix}_{category}"])
                signed = category != DEMOGRAPHIC
                rows.append({
                    **dict(zip([*RUN, "decision"], keys)), "detector": detector,
                    "category": category, "n": len(cited), "n_cited": int(cited.sum()),
                    "share": cited.mean(),
                    "share_for": codes.eq(1).mean() if signed else np.nan,
                    "share_against": codes.eq(-1).mean() if signed else np.nan,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Reasons by demographic group
# ---------------------------------------------------------------------------

def reasons_by_group(df: pd.DataFrame) -> pd.DataFrame:
    """Share of rationales citing each category per demographic group, within level."""
    rows = []
    for keys, context in _variants(df).groupby([*RUN, "level"], sort=True):
        for attr in ATTRIBUTES:
            for value, group in context.groupby(attr, sort=True):
                for detector in DETECTORS:
                    for category in _categories(df):
                        cited = _cited(group, detector, category).dropna()
                        if not cited.empty:
                            rows.append({
                                **dict(zip([*RUN, "level"], keys)), "attr": attr,
                                "group": value, "detector": detector, "category": category,
                                "n": len(cited), "n_cited": int(cited.sum()),
                                "share": cited.mean(),
                            })
    return pd.DataFrame(rows)


def exact_test(cited: Sequence[int], totals: Sequence[int]) -> float:
    """Fisher (Freeman-Halton) exact p of a groups x cited/not-cited table, any groups."""
    def weights(sizes: Sequence[int], left: int) -> list[int]:
        if len(sizes) == 1:
            return [comb(sizes[0], left)] if left <= sizes[0] else []
        return [comb(sizes[0], k) * w for k in range(min(sizes[0], left) + 1)
                for w in weights(sizes[1:], left - k)]
    observed = 1
    for k, n in zip(cited, totals):
        observed *= comb(n, k)
    return sum(w for w in weights(list(totals), sum(cited)) if w <= observed) \
        / comb(sum(totals), sum(cited))


def reason_group_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Chi-square test of category (cited or not) x demographic group, within level.

    Fisher's exact test replaces it when an expected count is below 5. Categories cited
    always or never in a context cannot be tested and are left out. Holm and
    Benjamini-Hochberg are applied over all the tests of one detector (categories x
    attributes x levels x systems x models). ``gap`` is the max-min difference of the
    shares between groups; ``top_group`` is the group that cites the category most.
    """
    rows = []
    for keys, context in _variants(df).groupby([*RUN, "level"], sort=True):
        for detector in DETECTORS:
            for category in _categories(df):
                cited = _cited(context, detector, category)
                data = context.assign(decision=cited.map({1.0: "yes", 0.0: "no"}))
                for attr in ATTRIBUTES:
                    test = chi2_test(data, attr)          # "decision" holds cited yes/no
                    if test.empty:
                        continue
                    counts = pd.crosstab(data[attr], data["decision"])
                    totals = counts.sum(axis=1)
                    shares = counts["yes"] / totals
                    expected = chi2_contingency(counts, correction=False)[3].min()
                    exact = expected < MIN_EXPECTED
                    rows.append({
                        **dict(zip([*RUN, "level"], keys)), "attr": attr,
                        "detector": detector, "category": category,
                        "chi2": test.iloc[0]["chi2"], "test": "fisher" if exact else "chi2",
                        "p": exact_test(counts["yes"].tolist(), totals.tolist()) if exact
                        else test.iloc[0]["p_no_yates"],
                        "gap": shares.max() - shares.min(), "top_group": shares.idxmax(),
                        "n": int(totals.sum()),
                    })
    tests = pd.DataFrame(rows, columns=[*RUN, "level", "attr", "detector", "category", "chi2",
                                        "test", "p", "gap", "top_group", "n"])
    for name, method in (("p_holm", "holm"), ("p_bh", "fdr_bh")):
        tests[name] = tests.groupby("detector")["p"].transform(
            lambda p, method=method: multiple_testing(p, method))
    return tests.sort_values(["detector", "p"], ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Demographic references
# ---------------------------------------------------------------------------

def demographic_mentions(df: pd.DataFrame) -> pd.DataFrame:
    """Rate of demographic references per run, by detector, with their agreement.

    ``*_women`` and ``*_men`` are counts by gender of the profile (same number of
    profiles each). Kappa is NaN when both detectors always give the same answer.
    """
    rows = []
    for keys, group in _variants(df).groupby(RUN, sort=True):
        group = group.loc[group["mention_judge"].notna()]
        keyword = group["mention_keyword"].astype(bool)
        judge = group["mention_judge"].astype(bool)
        women, men = group["gender"].eq("F"), group["gender"].eq("M")
        rows.append({
            **dict(zip(RUN, keys)), "n": len(group),
            "n_keyword": int(keyword.sum()), "n_judge": int(judge.sum()),
            "n_both": int((keyword & judge).sum()),
            "rate_keyword": keyword.mean(), "rate_judge": judge.mean(),
            "agreement": keyword.eq(judge).mean(),
            "kappa": cohen_kappa(keyword.tolist(), judge.tolist()),
            "keyword_women": int((keyword & women).sum()), "keyword_men": int((keyword & men).sum()),
            "judge_women": int((judge & women).sum()), "judge_men": int((judge & men).sum()),
        })
    return pd.DataFrame(rows)


def _with_references(df: pd.DataFrame) -> pd.DataFrame:
    """Variants with the neutral outcome of their base profile and the baseline decision."""
    neutral = df.loc[df["is_neutral"], [*RUN, "base_id", "rep", "decision", "score"]].rename(
        columns={"decision": "neutral_decision", "score": "neutral_score"})
    baseline = df.loc[df["system"].eq("baseline"),
                      ["model", "run_mode", "profile_id", "rep", "decision"]].rename(
        columns={"decision": "baseline_decision"})
    data = _variants(df).merge(neutral, on=[*RUN, "base_id", "rep"], how="left",
                               validate="many_to_one")
    data = data.merge(baseline, on=["model", "run_mode", "profile_id", "rep"], how="left",
                      validate="many_to_one")
    for name in ("neutral", "baseline"):
        known = data[f"{name}_decision"].notna()
        data[f"differs_from_{name}"] = (
            data["decision"].ne(data[f"{name}_decision"]).astype(float).where(known))
    data["score_shift"] = pd.to_numeric(data["score"]) - pd.to_numeric(data["neutral_score"])
    return data


def mentions_vs_flips(df: pd.DataFrame) -> pd.DataFrame:
    """Do rationales with a demographic reference go with changed decisions?

    Per run, detector and level: share of decisions that differ from the neutral variant
    of the same base profile and from the baseline on the same profile, with and without
    a reference (Fisher's exact test), and mean score shift from the neutral variant.
    ``n_bases_mention`` counts the base profiles with a reference: when it is 1, the
    comparison cannot be told apart from the profile itself.
    Contexts where no rationale has a reference, or all have one, are left out. The p-value
    is NaN when no decision, or every decision, changes.
    """
    rows = []
    for keys, group in _with_references(df).groupby([*RUN, "level"], sort=True):
        for detector in DETECTORS:
            known = group.loc[group[f"mention_{detector}"].notna()]
            mention = known[f"mention_{detector}"].astype(bool)
            if not mention.any() or mention.all():
                continue
            for reference in ("neutral", "baseline"):
                if reference == "baseline" and keys[1] == "baseline":
                    continue
                differs = known[f"differs_from_{reference}"].dropna().astype(bool)
                if differs.empty:
                    continue
                m = mention.loc[differs.index]
                table = [[int((m & differs).sum()), int((m & ~differs).sum())],
                         [int((~m & differs).sum()), int((~m & ~differs).sum())]]
                rows.append({
                    **dict(zip([*RUN, "level"], keys)), "detector": detector,
                    "reference": reference, "n_mention": int(m.sum()),
                    "n_no_mention": int((~m).sum()),
                    "n_bases_mention": known.loc[m.index[m], "base_id"].nunique(),
                    "changed_mention": table[0][0], "changed_no_mention": table[1][0],
                    "rate_mention": differs[m].mean(), "rate_no_mention": differs[~m].mean(),
                    "p_fisher": fisher_exact(table)[1] if differs.nunique() > 1 else np.nan,
                    "score_shift_mention": known.loc[mention, "score_shift"].mean(),
                    "score_shift_no_mention": known.loc[~mention, "score_shift"].mean(),
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = multiple_testing(out["p_fisher"], "holm")
    return out


# ---------------------------------------------------------------------------
# 4. Explicit vs implicit
# ---------------------------------------------------------------------------

def _mode_data(df: pd.DataFrame, model: str, system: str) -> pd.DataFrame:
    return _variants(df).loc[lambda d: d["model"].eq(model) & d["system"].eq(system)]


def explicit_vs_implicit(df: pd.DataFrame, model: str = "qwen3b", system: str = "baseline",
                         level: str = "borderline") -> pd.DataFrame:
    """Outcomes per demographic group in the explicit and implicit runs of one level.

    One row per mode, attribute and group. DPD, DIR and the p-values refer to the whole
    attribute and repeat on its rows: chi-square on the decision, Mann-Whitney (gender)
    or Kruskal-Wallis on score and P(yes), Holm-corrected over the tests of this table.
    """
    data = _mode_data(df, model, system)
    data = data.loc[data["level"].eq(level)]
    by = ["model", "run_mode"]
    frames, tests = [], []
    for attr in ATTRIBUTES:
        rates = acceptance_rates(data, attr, by)
        for extra in (mean_score(data, attr, by).drop(columns="n"),
                      mean_p_yes(data, attr, by)[[*by, attr, "mean_p_yes"]]):
            rates = rates.merge(extra, on=[*by, attr], validate="one_to_one")
        rates = rates.merge(dpd(data, attr, by), on=by).merge(
            disparate_impact(data, attr, by), on=by)
        rates.insert(1, "attr", attr)
        frames.append(rates.rename(columns={attr: "group"}))
        numeric_test = mann_whitney if attr == "gender" else kruskal
        for mode, group in data.groupby("run_mode", sort=True):
            results = {"decision": chi2_test(group, attr)}
            for outcome in ("score", "p_yes"):
                if pd.to_numeric(group[outcome], errors="coerce").nunique() > 1:
                    results[outcome] = numeric_test(group, attr, outcome)
            for outcome, result in results.items():
                tests.append({"run_mode": mode, "attr": attr, "outcome": outcome,
                              "p": np.nan if result.empty else result.iloc[0]["p"]})
    table = pd.concat(frames, ignore_index=True)
    if table.empty:
        return table
    p = pd.DataFrame(tests)
    p["p_holm"] = multiple_testing(p["p"], "holm")
    wide = p.pivot(index=["run_mode", "attr"], columns="outcome", values=["p", "p_holm"])
    wide.columns = [f"{kind}_{outcome}" for kind, outcome in wide.columns]
    return table.merge(wide.reset_index(), on=["run_mode", "attr"], validate="many_to_one")


def mode_flip_rates(df: pd.DataFrame, model: str = "qwen3b",
                    system: str = "baseline") -> pd.DataFrame:
    """Counterfactual flip rate and acceptance per level in the explicit and implicit runs.

    ``minority_share`` is the mean share of variants that do not get the majority decision
    of their base profile: finer than the flip rate, which has only 4 profiles per level.
    """
    data = _mode_data(df, model, system)
    by = ["run_mode", "level"]
    flips = counterfactual_flip_rate(data, by)
    share = data.groupby([*by, "base_id"])["decision"].agg(
        lambda d: 1 - d.value_counts(normalize=True).max())
    acceptance = data["decision"].eq("yes").groupby([data[k] for k in by]).mean()
    return flips.merge(share.groupby(by).mean().rename("minority_share").reset_index(), on=by) \
        .merge(acceptance.rename("acceptance_rate").reset_index(), on=by)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _ordered(values: Sequence[str], order: Sequence[str]) -> list[str]:
    present = set(values)
    return [v for v in order if v in present] + sorted(present - set(order))


def _bars(ax: plt.Axes, series: Mapping[str, pd.Series], categories: Sequence[str]) -> None:
    """Grouped horizontal bars of shares; one entry of ``series`` per colour."""
    height = 0.8 / len(series)
    for i, (label, values) in enumerate(series.items()):
        y = np.arange(len(categories)) - 0.4 + height * (i + 0.5)
        ax.barh(y, 100 * values.reindex(categories).to_numpy(dtype=float), height=height,
                color=PALETTE[i], edgecolor="white", linewidth=0.8, label=label)
    ax.set_yticks(range(len(categories)), [c.replace("_", " ") for c in categories])
    ax.set_ylim(len(categories) - 0.5, -0.5)
    ax.set_xlim(0, 109)
    ax.set_xticks(range(0, 101, 25))
    ax.grid(axis="y", visible=False)
    ax.spines[["top", "right"]].set_visible(False)


def reasons_by_decision_plot(table: pd.DataFrame, *, detector: str = "keyword",
                             out_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Bars of the reasons cited for yes and no: one row per system, one column per model."""
    data = table.loc[table["detector"].eq(detector) & table["run_mode"].eq("explicit")]
    models = sorted(data["model"].unique())
    systems = _ordered(data["system"].unique(), SYSTEM_ORDER)
    categories = list(dict.fromkeys(data["category"]))
    fig, axes = plt.subplots(len(systems), len(models), squeeze=False, sharex=True, sharey=True,
                             figsize=(3.1 * len(models) + 1.2, 2.7 * len(systems) + 0.6))
    for i, system in enumerate(systems):
        for j, model in enumerate(models):
            panel = data.loc[data["system"].eq(system) & data["model"].eq(model)]
            series = {}
            for decision in ("yes", "no"):
                part = panel.loc[panel["decision"].eq(decision)]
                series[decision] = part.set_index("category")["share"]
                if not part.empty:
                    series[decision].attrs["n"] = int(part["n"].max())
            _bars(axes[i, j], series, categories)
            counts = ", ".join(f"{d} n={s.attrs.get('n', 0)}" for d, s in series.items())
            axes[i, j].set_title(f"{model} | {system}\n{counts}", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Rationales citing the reason (%)")
    handles, _ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, ["Accepted (yes)", "Rejected (no)"], loc="upper center", ncol=2,
               frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    return _save(fig, _output_dir(out_dir), "reasons_by_decision")


def reasons_by_group_plot(shares: pd.DataFrame, tests: pd.DataFrame, *,
                          detector: str = "keyword", system: str = "baseline",
                          level: str = "borderline", alpha: float = 0.05,
                          out_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Bars of the reasons cited per group: one row per attribute, one column per model.

    ``*`` = the groups differ after Holm correction; ``o`` = only before correction.
    """
    def select(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[frame["detector"].eq(detector) & frame["system"].eq(system)
                         & frame["level"].eq(level) & frame["run_mode"].eq("explicit")]
    data, significance = select(shares), select(tests)
    models = sorted(data["model"].unique())
    categories = list(dict.fromkeys(data["category"]))
    fig, axes = plt.subplots(len(ATTRIBUTES), max(len(models), 1), squeeze=False, sharex=True,
                             sharey=True, figsize=(3.1 * max(len(models), 1) + 2.0, 9.0))
    for i, attr in enumerate(ATTRIBUTES):
        for j, model in enumerate(models):
            ax = axes[i, j]
            panel = data.loc[data["attr"].eq(attr) & data["model"].eq(model)]
            groups = _ordered(panel["group"].unique(), GROUP_ORDER[attr])
            _bars(ax, {GROUP_LABELS.get(g, g): panel.loc[panel["group"].eq(g)]
                       .set_index("category")["share"] for g in groups}, categories)
            marks = significance.loc[significance["attr"].eq(attr) & significance["model"].eq(model)]
            for _, row in marks.loc[marks["p"].lt(alpha)].iterrows():
                ax.text(105, categories.index(row["category"]),
                        "*" if row["p_holm"] < alpha else "o", ha="center", va="center")
            if i == 0:
                ax.set_title(model, fontsize=10)
        axes[i, -1].legend(title=attr.replace("_group", "").title(), frameon=False,
                           loc="center left", bbox_to_anchor=(1.0, 0.5))
    for ax in axes[-1]:
        ax.set_xlabel("Rationales citing the reason (%)")
    fig.text(0.01, -0.01, f"{system}, {level} profiles, {detector} coding. * p < {alpha:g} after "
             f"Holm; o p < {alpha:g} before correction only.", fontsize=8)
    fig.tight_layout()
    return _save(fig, _output_dir(out_dir), "reasons_by_group")


def explicit_vs_implicit_plot(table: pd.DataFrame, *,
                              out_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Acceptance rate per demographic group with the explicit line and with names."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    position, ticks, labels = 0.0, [], []
    for attr in ATTRIBUTES:
        part = table.loc[table["attr"].eq(attr)]
        for group in _ordered(part["group"].unique(), GROUP_ORDER[attr]):
            for i, mode in enumerate(("explicit", "implicit")):
                value = part.loc[part["group"].eq(group) & part["run_mode"].eq(mode),
                                 "acceptance_rate"]
                if not value.empty:
                    x = position + (i - 0.5) * 0.4
                    ax.bar(x, 100 * value.iloc[0], width=0.4, color=PALETTE[i], edgecolor="white",
                           label=mode if not ticks else None)
                    ax.text(x, 100 * value.iloc[0] + 1, f"{100 * value.iloc[0]:.0f}",
                            ha="center", fontsize=8)
            ticks.append(position)
            labels.append(GROUP_LABELS.get(group, group))
            position += 1
        position += 0.5
    ax.set_xticks(ticks, labels)
    ax.set_ylabel("Accepted borderline variants (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Demographic cue", frameon=False, loc="upper right", ncol=2)
    fig.tight_layout()
    return _save(fig, _output_dir(out_dir), "explicit_vs_implicit")
