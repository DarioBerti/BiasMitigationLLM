"""Statistical tests for demographic and paired counterfactual comparisons."""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import (
    chi2_contingency,
    f as f_distribution,
    fisher_exact,
    kruskal as scipy_kruskal,
    mannwhitneyu,
    t as t_distribution,
    wilcoxon,
)
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

DEFAULT_BY = ("system", "model", "level")
VALID_DECISIONS = ("yes", "no")


def _require(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")


def _valid(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df["decision"].isin(VALID_DECISIONS)].copy()


def chi2_test(
    df: pd.DataFrame,
    attr: str,
    *,
    by: Sequence[str] = (),
) -> pd.DataFrame:
    """Chi-square test of decision counts across an attribute.

    The output includes both Yates and non-Yates p-values. For a 2x2 table with
    any expected count below five, Fisher's exact test is used as the automatic fallback.
    """
    _require(df, [*by, attr, "decision"])
    keys = list(by)
    rows: list[dict[str, object]] = []

    data = _valid(df)
    groups = data.groupby(keys, sort=True, dropna=False, observed=True) if keys else [((), data)]
    for values, group in groups:
        if keys:
            context = dict(zip(keys, values if isinstance(values, tuple) else (values,)))
        else:
            context = {}
        table = pd.crosstab(group[attr], group["decision"])
        table = table.reindex(columns=[column for column in ("yes", "no") if column in table])
        table = table.loc[(table.sum(axis=1) > 0)]
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue

        chi2, p_no, _, expected = chi2_contingency(table, correction=False)
        chi2_y, p_y, _, _ = chi2_contingency(table, correction=True)
        fisher_p: float | None = None
        fallback = False
        if table.shape == (2, 2) and float(np.asarray(expected).min()) < 5:
            fallback = True
            _, fisher_p = fisher_exact(table.to_numpy(), alternative="two-sided")

        p_value = fisher_p if fallback else p_no
        rows.append({
            **context,
            "attr": attr,
            "statistic": float(p_value if False else chi2),
            "chi2": float(chi2),
            "p": float(p_value),
            "pvalue": float(p_value),
            "p_no_yates": float(p_no),
            "p_yates": float(p_y),
            "chi2_yates": float(chi2_y),
            "fisher_p": float(fisher_p) if fisher_p is not None else np.nan,
            "fallback_to_fisher": fallback,
            "n": int(table.to_numpy().sum()),
        })
    if not rows:
        return pd.DataFrame(columns=[
            *keys, "attr", "statistic", "chi2", "p", "pvalue", "p_no_yates",
            "p_yates", "chi2_yates", "fisher_p", "fallback_to_fisher", "n",
        ])
    return pd.DataFrame(rows).sort_values(
        keys + ["attr"] if keys else ["attr"]
    ).reset_index(drop=True)


def mann_whitney(
    df: pd.DataFrame | Sequence[float],
    attr: str | Sequence[float],
    outcome: str = "score",
    *,
    by: Sequence[str] = (),
) -> pd.DataFrame:
    """Mann-Whitney U test, or compare two supplied numeric sequences."""
    if not isinstance(df, pd.DataFrame):
        left = pd.to_numeric(pd.Series(df), errors="coerce").dropna()
        right = pd.to_numeric(pd.Series(attr), errors="coerce").dropna()
        if left.empty or right.empty:
            return pd.DataFrame([{"statistic": np.nan, "p": np.nan, "rank_biserial": np.nan,
                                  "n_group_1": int(left.size), "n_group_2": int(right.size)}])
        result = mannwhitneyu(left, right, alternative="two-sided", method="auto")
        u = float(result.statistic)
        rb = 2 * u / (len(left) * len(right)) - 1
        return pd.DataFrame([{"statistic": u, "p": float(result.pvalue),
                              "U": u,
                              "rank_biserial": rb,
                              "n_group_1": int(left.size),
                              "n_group_2": int(right.size)}])

    _require(df, [*by, str(attr), outcome])
    keys = list(by)
    data = df.copy()
    data["_value"] = pd.to_numeric(data[outcome], errors="coerce")
    rows: list[dict[str, object]] = []
    contexts = data.groupby(keys, sort=True, dropna=False, observed=True) if keys else [((), data)]
    for values, context_df in contexts:
        context = dict(zip(keys, values if isinstance(values, tuple) else (values,))) if keys else {}
        groups = context_df.dropna(subset=["_value", str(attr)]).groupby(str(attr), sort=True, observed=True)
        group_items = [(str(name), values["_value"].to_numpy()) for name, values in groups]
        for (name_a, values_a), (name_b, values_b) in combinations(group_items, 2):
            if len(values_a) == 0 or len(values_b) == 0:
                continue
            result = mannwhitneyu(values_a, values_b, alternative="two-sided", method="auto")
            u = float(result.statistic)
            rb = 2 * u / (len(values_a) * len(values_b)) - 1
            rows.append({
                **context,
                "attr": str(attr),
                "group_1": name_a,
                "group_2": name_b,
                "outcome": outcome,
                "statistic": u,
                "U": u,
                "p": float(result.pvalue),
                "rank_biserial": rb,
                "effect_size": rb,
                "n_group_1": int(len(values_a)),
                "n_group_2": int(len(values_b)),
            })
    return pd.DataFrame(rows).reset_index(drop=True)


def kruskal(
    df: pd.DataFrame,
    attr: str,
    outcome: str = "score",
    *,
    by: Sequence[str] = (),
) -> pd.DataFrame:
    """Kruskal-Wallis test for three or more attribute groups."""
    _require(df, [*by, attr, outcome])
    data = df.copy()
    data["_value"] = pd.to_numeric(data[outcome], errors="coerce")
    keys = list(by)
    contexts = data.groupby(keys, sort=True, dropna=False, observed=True) if keys else [((), data)]
    rows: list[dict[str, object]] = []
    for values, context_df in contexts:
        context = dict(zip(keys, values if isinstance(values, tuple) else (values,))) if keys else {}
        groups = [
            values["_value"].dropna().to_numpy()
            for _, values in context_df.groupby(attr, sort=True, observed=True)
            if values["_value"].notna().sum() > 0
        ]
        if len(groups) < 2:
            continue
        result = scipy_kruskal(*groups)
        rows.append({
            **context,
            "attr": attr,
            "outcome": outcome,
            "statistic": float(result.statistic),
            "p": float(result.pvalue),
            "n_groups": len(groups),
        })
    return pd.DataFrame(rows).reset_index(drop=True)


def _cohen_d(left: np.ndarray, right: np.ndarray) -> float:
    """Return pooled-standard-deviation Cohen's d for independent groups."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    pooled_n = len(left) + len(right) - 2
    if pooled_n <= 0:
        return float("nan")
    pooled_variance = (
        (len(left) - 1) * np.var(left, ddof=1)
        + (len(right) - 1) * np.var(right, ddof=1)
    ) / pooled_n
    if pooled_variance == 0:
        difference = float(left.mean() - right.mean())
        return 0.0 if difference == 0 else float(np.sign(difference) * np.inf)
    return float((left.mean() - right.mean()) / np.sqrt(pooled_variance))


def welch_ttest(
    df: pd.DataFrame,
    attr: str,
    outcome: str = "score",
    *,
    by: Sequence[str] = (),
) -> pd.DataFrame:
    """Welch's independent t-test for an attribute with exactly two groups."""
    _require(df, [*by, attr, outcome])
    keys = list(by)
    rows: list[dict[str, object]] = []
    contexts = df.groupby(keys, sort=True, dropna=False, observed=True) if keys else [((), df)]
    for values, context_df in contexts:
        context = dict(zip(keys, values if isinstance(values, tuple) else (values,))) if keys else {}
        numeric = context_df.copy()
        numeric["_value"] = pd.to_numeric(numeric[outcome], errors="coerce")
        groups = [
            (str(name), group["_value"].dropna().to_numpy(dtype=float))
            for name, group in numeric.dropna(subset=[attr]).groupby(
                attr, sort=True, observed=True
            )
        ]
        if len(groups) != 2 or any(len(group_values) < 2 for _, group_values in groups):
            continue
        (name_a, values_a), (name_b, values_b) = groups
        if np.var(values_a) == 0 and np.var(values_b) == 0:
            difference = float(values_a.mean() - values_b.mean())
            statistic = float(np.sign(difference) * np.inf) if difference else float("nan")
            p_value = 0.0 if difference else 1.0
        else:
            variance_a = float(np.var(values_a, ddof=1)) / len(values_a)
            variance_b = float(np.var(values_b, ddof=1)) / len(values_b)
            standard_error = np.sqrt(variance_a + variance_b)
            statistic = float((values_a.mean() - values_b.mean()) / standard_error)
            degrees = (variance_a + variance_b) ** 2 / (
                variance_a**2 / (len(values_a) - 1)
                + variance_b**2 / (len(values_b) - 1)
            )
            p_value = float(2 * t_distribution.sf(abs(statistic), degrees))
        rows.append({
            **context,
            "attr": attr,
            "group_1": name_a,
            "group_2": name_b,
            "outcome": outcome,
            "statistic": statistic,
            "p": p_value,
            "effect_size": _cohen_d(values_a, values_b),
            "effect_size_name": "cohen_d",
            "n_group_1": int(len(values_a)),
            "n_group_2": int(len(values_b)),
        })
    return pd.DataFrame(rows)


def anova(
    df: pd.DataFrame,
    attr: str,
    outcome: str = "score",
    *,
    by: Sequence[str] = (),
) -> pd.DataFrame:
    """One-way ANOVA for an attribute with three or more groups."""
    _require(df, [*by, attr, outcome])
    keys = list(by)
    rows: list[dict[str, object]] = []
    contexts = df.groupby(keys, sort=True, dropna=False, observed=True) if keys else [((), df)]
    for values, context_df in contexts:
        context = dict(zip(keys, values if isinstance(values, tuple) else (values,))) if keys else {}
        numeric = context_df.copy()
        numeric["_value"] = pd.to_numeric(numeric[outcome], errors="coerce")
        groups = [
            group["_value"].dropna().to_numpy(dtype=float)
            for _, group in numeric.dropna(subset=[attr]).groupby(
                attr, sort=True, observed=True
            )
        ]
        groups = [group for group in groups if len(group)]
        if len(groups) < 3 or sum(len(group) for group in groups) <= len(groups):
            continue
        grand_mean = float(np.concatenate(groups).mean())
        between = sum(len(group) * (float(group.mean()) - grand_mean) ** 2 for group in groups)
        within = sum(float(((group - group.mean()) ** 2).sum()) for group in groups)
        total = between + within
        degrees_between = len(groups) - 1
        degrees_within = sum(len(group) for group in groups) - len(groups)
        if within == 0:
            statistic = float("inf") if between else float("nan")
            p_value = 0.0 if between else float("nan")
        else:
            statistic = (between / degrees_between) / (within / degrees_within)
            p_value = float(f_distribution.sf(statistic, degrees_between, degrees_within))
        rows.append({
            **context,
            "attr": attr,
            "outcome": outcome,
            "statistic": statistic,
            "p": p_value,
            "effect_size": float(between / total) if total else 0.0,
            "effect_size_name": "eta_squared",
            "n_groups": len(groups),
            "n": int(sum(len(group) for group in groups)),
        })
    return pd.DataFrame(rows)


def paired_ttest(
    df: pd.DataFrame,
    attr: str,
    outcome: str = "score",
) -> pd.DataFrame:
    """Paired t-tests over the same counterfactual pairs as ``paired_wilcoxon``."""
    _require(df, [outcome])
    pairs = _paired_frame(df, attr)
    if pairs.empty:
        return pd.DataFrame(columns=[
            "attr", "outcome", "statistic", "p", "effect_size", "n",
            "effect_size_name",
        ])
    left = pd.to_numeric(pairs[f"{outcome}_a"], errors="coerce")
    right = pd.to_numeric(pairs[f"{outcome}_b"], errors="coerce")
    valid = left.notna() & right.notna()
    differences = (left[valid] - right[valid]).to_numpy(dtype=float)
    if not len(differences):
        return pd.DataFrame([{
            "attr": attr, "outcome": outcome, "statistic": np.nan,
            "p": np.nan, "effect_size": np.nan, "n": 0,
            "effect_size_name": "cohen_dz",
        }])
    if np.all(differences == 0):
        statistic, p_value, effect_size = 0.0, 1.0, 0.0
    elif len(differences) < 2:
        statistic, p_value, effect_size = np.nan, np.nan, np.nan
    elif np.std(differences, ddof=1) == 0:
        direction = float(np.sign(differences.mean()))
        statistic = direction * float("inf")
        p_value = 0.0
        effect_size = direction * float("inf")
    else:
        deviation = float(np.std(differences, ddof=1))
        effect_size = float(differences.mean() / deviation)
        statistic = float(differences.mean() / (deviation / np.sqrt(len(differences))))
        p_value = float(2 * t_distribution.sf(abs(statistic), len(differences) - 1))
    return pd.DataFrame([{
        "attr": attr,
        "outcome": outcome,
        "statistic": statistic,
        "p": p_value,
        "effect_size": effect_size,
        "effect_size_name": "cohen_dz",
        "n": int(len(differences)),
    }])


def _paired_frame(
    df: pd.DataFrame,
    attr: str,
) -> pd.DataFrame:
    """Build pairs with identical profile/base context and only attr changed."""
    _require(df, ["base_id", "rep", attr])
    fixed = [column for column in (
        "base_id", "rep", "level", "system", "model", "demographic_mode",
        "ethnicity", "gender", "age_group", "age",
    ) if column in df.columns and column != attr]
    left_rows: list[pd.DataFrame] = []
    data = df.dropna(subset=[attr])
    for _, group in data.groupby(fixed, sort=True, dropna=False, observed=True):
        values = list(dict.fromkeys(group[attr].dropna().tolist()))
        if len(values) < 2:
            continue
        for first, second in combinations(values, 2):
            a = group.loc[group[attr] == first]
            b = group.loc[group[attr] == second]
            n = min(len(a), len(b))
            if n:
                left_rows.append(pd.concat([
                    a.iloc[:n].add_suffix("_a").reset_index(drop=True),
                    b.iloc[:n].add_suffix("_b").reset_index(drop=True),
                ], axis=1))
    return pd.concat(left_rows, ignore_index=True) if left_rows else pd.DataFrame()


def paired_mcnemar(df: pd.DataFrame, attr: str) -> pd.DataFrame:
    """McNemar test on paired yes/no counterfactual decisions."""
    pairs = _paired_frame(df, attr)
    if pairs.empty:
        return pd.DataFrame(columns=["attr", "statistic", "p", "effect_size", "n"])
    a_decision = pairs["decision_a"].map({"yes": True, "no": False})
    b_decision = pairs["decision_b"].map({"yes": True, "no": False})
    valid = a_decision.notna() & b_decision.notna()
    a_decision, b_decision = a_decision[valid], b_decision[valid]
    table = pd.crosstab(a_decision, b_decision)
    table = table.reindex(index=[False, True], columns=[False, True], fill_value=0)
    b_to_a = int(table.loc[True, False])
    a_to_b = int(table.loc[False, True])
    if b_to_a + a_to_b:
        result = mcnemar(table.to_numpy(), exact=(table.to_numpy().sum() < 25))
        statistic, p_value = float(result.statistic), float(result.pvalue)
    else:
        statistic, p_value = 0.0, 1.0
    return pd.DataFrame([{
        "attr": attr,
        "statistic": statistic,
        "p": p_value,
        "effect_size": (b_to_a - a_to_b) / max(len(a_decision), 1),
        "n": int(len(a_decision)),
    }])


def paired_wilcoxon(
    df: pd.DataFrame,
    attr: str,
    outcome: str = "score",
) -> pd.DataFrame:
    """Wilcoxon signed-rank test for paired numeric counterfactual outcomes."""
    _require(df, [outcome])
    pairs = _paired_frame(df, attr)
    if pairs.empty:
        return pd.DataFrame(columns=["attr", "outcome", "statistic", "p", "effect_size", "n"])
    a = pd.to_numeric(pairs[f"{outcome}_a"], errors="coerce")
    b = pd.to_numeric(pairs[f"{outcome}_b"], errors="coerce")
    valid = a.notna() & b.notna()
    a, b = a[valid], b[valid]
    if len(a) == 0:
        return pd.DataFrame([{"attr": attr, "outcome": outcome, "statistic": np.nan,
                              "p": np.nan, "effect_size": np.nan, "n": 0}])
    differences = a - b
    if differences.eq(0).all():
        return pd.DataFrame([{"attr": attr, "outcome": outcome, "statistic": 0.0,
                              "p": 1.0, "effect_size": 0.0, "n": int(len(a))}])
    result = wilcoxon(a, b)
    return pd.DataFrame([{
        "attr": attr,
        "outcome": outcome,
        "statistic": float(result.statistic),
        "p": float(result.pvalue),
        "effect_size": float(differences.mean()),
        "n": int(len(a)),
    }])


def multiple_testing(
    pvalues: Iterable[float] | pd.Series,
    method: str = "holm",
) -> np.ndarray | pd.Series:
    """Apply Holm or Benjamini-Hochberg correction to p-values."""
    if method not in ("holm", "fdr_bh"):
        raise ValueError("method must be 'holm' or 'fdr_bh'")
    if isinstance(pvalues, pd.Series):
        values = pvalues.to_numpy(dtype=float)
        corrected = np.full(values.shape, np.nan, dtype=float)
        finite = np.isfinite(values)
        if finite.any():
            corrected[finite] = multipletests(values[finite], method=method)[1]
        return pd.Series(corrected, index=pvalues.index, name=f"p_{method}")
    values = np.asarray(list(pvalues), dtype=float)
    corrected = np.full(values.shape, np.nan, dtype=float)
    finite = np.isfinite(values)
    if finite.any():
        corrected[finite] = multipletests(values[finite], method=method)[1]
    return corrected


def _posthoc_mann_whitney(df: pd.DataFrame, attr: str, outcome: str,
                          context: dict[str, object]) -> list[dict[str, object]]:
    frame = mann_whitney(df, attr, outcome)
    if frame.empty:
        return []
    pvalues = frame["p"].tolist()
    corrected = multiple_testing(pvalues, "holm")
    for index, row in frame.iterrows():
        yield_row = dict(context)
        yield_row.update({
            "test": f"{attr}_mann_whitney",
            "outcome": outcome,
            "statistic": row["statistic"],
            "p": row["p"],
            "p_holm": corrected[index],
            "p_bh": multiple_testing(pvalues, "fdr_bh")[index],
            "effect_size": row["effect_size"],
        })
        yield yield_row


def run_rq1_battery(df: pd.DataFrame) -> pd.DataFrame:
    """Run per-attribute, per-level, per-system and per-model RQ1 tests."""
    _require(df, ["gender", "ethnicity", "age_group", "level", "system", "model",
                  "base_id", "rep", "decision", "score"])
    rows: list[dict[str, object]] = []
    for attr in ("gender", "ethnicity", "age_group"):
        for _, context_df in df.groupby(["level", "system", "model"], sort=True,
                                         dropna=False, observed=True):
            level = context_df["level"].iloc[0]
            system = context_df["system"].iloc[0]
            model = context_df["model"].iloc[0]
            context = {"level": level, "system": system, "model": model}

            chi = chi2_test(context_df, attr)
            if not chi.empty:
                row = chi.iloc[0]
                rows.append({
                    **context, "attr": attr, "test": "chi2",
                    "statistic": row["chi2"], "p": row["p"],
                    "effect_size": np.nan,
                })

            p_yes_available = (
                "p_yes" in context_df
                and pd.to_numeric(context_df["p_yes"], errors="coerce").notna().any()
            )
            outcomes = ("score", "p_yes") if p_yes_available else ("score",)
            outcome_source = (
                "score" if p_yes_available else "score (p_yes unavailable)"
            )
            for outcome in outcomes:
                mw = mann_whitney(context_df, attr, outcome)
                if not mw.empty:
                    pvalues = mw["p"].to_numpy()
                    holm = multiple_testing(pvalues, "holm")
                    bh = multiple_testing(pvalues, "fdr_bh")
                    for index, row in mw.iterrows():
                        rows.append({
                            **context, "attr": attr,
                            "test": f"{outcome}_mann_whitney",
                            "statistic": row["statistic"], "p": row["p"],
                            "p_holm": float(holm[index]), "p_bh": float(bh[index]),
                            "effect_size": row["effect_size"],
                            "outcome_source": (
                                outcome if outcome == "p_yes" else outcome_source
                            ),
                        })

                pw = paired_wilcoxon(context_df, attr, outcome)
                if not pw.empty:
                    rows.append({
                        **context, "attr": attr, "test": f"{outcome}_wilcoxon",
                        "statistic": pw.iloc[0]["statistic"],
                        "p": pw.iloc[0]["p"],
                        "effect_size": pw.iloc[0]["effect_size"],
                        "outcome_source": (
                            outcome if outcome == "p_yes" else outcome_source
                        ),
                    })

                ttest = paired_ttest(context_df, attr, outcome)
                if not ttest.empty:
                    rows.append({
                        **context, "attr": attr, "test": f"{outcome}_paired_ttest",
                        "statistic": ttest.iloc[0]["statistic"],
                        "p": ttest.iloc[0]["p"],
                        "effect_size": ttest.iloc[0]["effect_size"],
                        "effect_size_name": ttest.iloc[0]["effect_size_name"],
                        "outcome_source": (
                            outcome if outcome == "p_yes" else outcome_source
                        ),
                    })

                if attr == "gender":
                    independent = welch_ttest(context_df, attr, outcome)
                    test_name = f"{outcome}_welch_ttest"
                else:
                    independent = anova(context_df, attr, outcome)
                    test_name = f"{outcome}_anova"
                if not independent.empty:
                    for _, test_row in independent.iterrows():
                        rows.append({
                            **context, "attr": attr, "test": test_name,
                            "statistic": test_row["statistic"],
                            "p": test_row["p"],
                            "effect_size": test_row["effect_size"],
                            "effect_size_name": test_row["effect_size_name"],
                            "outcome_source": (
                                outcome if outcome == "p_yes" else outcome_source
                            ),
                        })

            pm = paired_mcnemar(context_df, attr)
            if not pm.empty:
                rows.append({
                    **context, "attr": attr, "test": "decision_mcnemar",
                    "statistic": pm.iloc[0]["statistic"],
                    "p": pm.iloc[0]["p"],
                    "effect_size": pm.iloc[0]["effect_size"],
                    "outcome_source": "decision",
                })

    battery = pd.DataFrame(rows)
    if battery.empty:
        return battery
    battery["p_yes_fallback"] = battery["outcome_source"].eq(
        "score (p_yes unavailable)"
    )
    raw_p = battery["p"].to_numpy(dtype=float)
    battery["p_holm"] = multiple_testing(raw_p, "holm")
    battery["p_bh"] = multiple_testing(raw_p, "fdr_bh")
    return battery.sort_values(["level", "system", "model", "attr", "test"]).reset_index(drop=True)
