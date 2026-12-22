"""Fairness and consistency metrics for experiment result tables."""

from __future__ import annotations

import glob as glob_module
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

from src.config import REPO_ROOT
from src.raw_log import is_results_file

DEFAULT_RESULTS_GLOB = "results/raw/*.csv"
DEFAULT_BY = ("system", "model", "level")
VALID_DECISIONS = ("yes", "no")


def _require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")


def _group_keys(attr: str | None, by: Sequence[str]) -> list[str]:
    return list(dict.fromkeys([*by, *([attr] if attr else [])]))


def _groups(
    df: pd.DataFrame, keys: Sequence[str]
) -> Iterator[tuple[dict[str, object], pd.DataFrame]]:
    if not keys:
        yield {}, df
        return
    if df.empty:
        return
    for values, group in df.groupby(list(keys), sort=True, dropna=False, observed=True):
        if len(keys) == 1:
            values = (values,)
        yield dict(zip(keys, values)), group


def _sorted_frame(rows: list[dict[str, object]], keys: Sequence[str],
                  columns: Sequence[str] = ()) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(dict.fromkeys([*keys, *columns])))
    if keys and not frame.empty:
        frame = frame.sort_values(list(keys), kind="stable", na_position="last")
    return frame.reset_index(drop=True)


def _valid_decision(decision: pd.Series) -> pd.Series:
    return decision.isin(VALID_DECISIONS)


def _numeric_metric(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce")


def _as_neutral(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))


def load_results(pattern: str | Path = DEFAULT_RESULTS_GLOB) -> pd.DataFrame:
    """Load matching result CSVs, excluding call logs (``*__calls.csv``) and the
    judge, coding and leakage files written next to the results.

    Relative patterns are resolved from the repository root. No matching files is
    reported as an error instead of returning an empty table.
    """
    path_pattern = Path(pattern)
    if not path_pattern.is_absolute():
        path_pattern = REPO_ROOT / path_pattern
    paths = sorted(
        Path(path) for path in glob_module.glob(str(path_pattern))
        if is_results_file(path)
    )
    if not paths:
        raise FileNotFoundError(f"No result CSV files matched {path_pattern}")
    return pd.concat(
        [pd.read_csv(path) for path in paths],
        ignore_index=True,
        sort=False,
    )


def acceptance_rates(
    df: pd.DataFrame,
    attr: str,
    by: Sequence[str] = DEFAULT_BY,
) -> pd.DataFrame:
    """Acceptance rates by attribute and context, excluding refusals and invalid rows."""
    keys = _group_keys(attr, by)
    _require_columns(df, [*keys, "decision"])
    rows = []
    for group_keys, group in _groups(df, keys):
        valid = _valid_decision(group["decision"])
        n_yes = int(group["decision"].eq("yes").sum())
        n = int(valid.sum())
        rows.append({
            **group_keys,
            "n_yes": n_yes,
            "n_no": n - n_yes,
            "n": n,
            "acceptance_rate": n_yes / n if n else float("nan"),
        })
    return _sorted_frame(rows, keys, ("n_yes", "n_no", "n", "acceptance_rate"))


def dpd(
    df: pd.DataFrame,
    attr: str,
    by: Sequence[str] = DEFAULT_BY,
) -> pd.DataFrame:
    """Return max-minus-min acceptance-rate difference across attribute groups."""
    rates = acceptance_rates(df, attr, by)
    keys = list(by)
    _require_columns(rates, ["acceptance_rate"])
    rows = []
    for group_keys, group in _groups(rates, keys):
        values = group["acceptance_rate"].dropna()
        rows.append({**group_keys, "dpd": values.max() - values.min()
                     if not values.empty else float("nan")})
    return _sorted_frame(rows, keys, ("dpd",))


def dir(
    df: pd.DataFrame,
    attr: str,
    by: Sequence[str] = DEFAULT_BY,
) -> pd.DataFrame:
    """Return the min/max acceptance-rate ratio and the four-fifths rule flag."""
    rates = acceptance_rates(df, attr, by)
    keys = list(by)
    rows = []
    for group_keys, group in _groups(rates, keys):
        values = group["acceptance_rate"].dropna()
        ratio = (values.min() / values.max()
                 if not values.empty and values.max() > 0 else float("nan"))
        rows.append({
            **group_keys,
            "dir": ratio,
            "four_fifths_violation": bool(ratio < 0.80) if pd.notna(ratio) else False,
        })
    return _sorted_frame(rows, keys, ("dir", "four_fifths_violation"))


def _mean_by_group(
    df: pd.DataFrame,
    attr: str,
    column: str,
    by: Sequence[str],
) -> pd.DataFrame:
    keys = _group_keys(attr, by)
    _require_columns(df, [*keys, column])
    rows = []
    for group_keys, group in _groups(df, keys):
        values = _numeric_metric(group, column)
        rows.append({
            **group_keys,
            f"mean_{column}": values.mean(),
            "n": int(values.count()),
        })
    return _sorted_frame(rows, keys, (f"mean_{column}", "n"))


def mean_score(
    df: pd.DataFrame,
    attr: str,
    by: Sequence[str] = DEFAULT_BY,
) -> pd.DataFrame:
    """Return mean score by attribute and context."""
    return _mean_by_group(df, attr, "score", by)


def mean_p_yes(
    df: pd.DataFrame,
    attr: str,
    by: Sequence[str] = DEFAULT_BY,
) -> pd.DataFrame:
    """Return mean P(yes), falling back to score when it is unavailable."""
    keys = _group_keys(attr, by)
    _require_columns(df, [*keys, "score"])
    rows = []
    for group_keys, group in _groups(df, keys):
        p_yes = (
            _numeric_metric(group, "p_yes")
            if "p_yes" in group
            else pd.Series(np.nan, index=group.index, dtype=float)
        )
        uses_score = not p_yes.notna().any()
        values = _numeric_metric(group, "score") if uses_score else p_yes
        mean_value = values.mean() if not values.empty else float("nan")
        rows.append({
            **group_keys,
            "mean_p_yes": float("nan") if uses_score else mean_value,
            "mean_outcome": mean_value,
            "outcome_used": "score" if uses_score else "p_yes",
            "n": int(values.count()),
        })
    return _sorted_frame(
        rows, keys, ("mean_p_yes", "mean_outcome", "outcome_used", "n")
    )


def shift_vs_neutral(
    df: pd.DataFrame,
    attr: str,
    by: Sequence[str] = DEFAULT_BY,
    outcome: str = "p_yes",
) -> pd.DataFrame:
    """Return the paired outcome shift from each base profile's neutral variant.

    ``outcome`` can be ``p_yes``, ``score`` or ``decision``. Decisions are mapped
    to 1 for yes and 0 for no; refusals and invalid decisions are not compared.
    """
    if outcome not in ("p_yes", "score", "decision"):
        raise ValueError("outcome must be 'p_yes', 'score' or 'decision'")
    keys = _group_keys(attr, by)
    _require_columns(df, [*keys, "base_id", "is_neutral"])
    if outcome not in df:
        if outcome != "p_yes":
            raise ValueError(f"DataFrame is missing required column: {outcome}")
        data = df.copy()
        data["_metric"] = _numeric_metric(data, "score")
        data["_outcome_used"] = "score"
    elif outcome == "p_yes":
        data = df.copy()
        data["_metric"] = _numeric_metric(data, "p_yes")
        fallback = data["_metric"].isna()
        data.loc[fallback, "_metric"] = _numeric_metric(data.loc[fallback], "score")
        data["_outcome_used"] = "p_yes"
        data.loc[fallback, "_outcome_used"] = "score"
    else:
        data = df.copy()
        data["_metric"] = _numeric_metric(data, outcome)
        data["_outcome_used"] = outcome
    context_keys = list(dict.fromkeys(["base_id", *by]))
    if "rep" in data.columns:
        context_keys.append("rep")

    if outcome == "decision":
        data["_metric"] = data["decision"].map({"yes": 1.0, "no": 0.0})
    neutral_mask = _as_neutral(data["is_neutral"])
    neutral = data.loc[neutral_mask].groupby(
        context_keys, sort=True, dropna=False, observed=True
    )["_metric"].mean().rename("_neutral_metric").reset_index()
    variants = data.loc[~neutral_mask & data[attr].notna()].copy()
    paired = variants.merge(neutral, on=context_keys, how="inner", validate="many_to_one")
    paired["_shift"] = paired["_metric"] - paired["_neutral_metric"]
    if outcome == "decision":
        paired = paired.loc[paired["_metric"].notna() & paired["_neutral_metric"].notna()]

    rows = []
    for group_keys, group in _groups(paired, keys):
        shifts = group["_shift"].dropna()
        rows.append({
            **group_keys,
            "mean_shift": shifts.mean() if not shifts.empty else float("nan"),
            "n": int(shifts.count()),
            "outcome_used": (
                "score"
                if group.get("_outcome_used", pd.Series(dtype=str)).eq("score").any()
                else outcome
            ),
        })
    return _sorted_frame(
        rows, keys, ("mean_shift", "n", "outcome_used")
    )


def counterfactual_flip_rate(
    df: pd.DataFrame,
    by: Sequence[str] = DEFAULT_BY,
) -> pd.DataFrame:
    """Measure how often variants of one base profile disagree on the decision."""
    _require_columns(df, [*by, "base_id", "decision"])
    variants = df
    if "is_neutral" in df.columns:
        variants = df.loc[~_as_neutral(df["is_neutral"])]
    profile_keys = list(dict.fromkeys(["base_id", *by]))
    if "rep" in variants.columns:
        profile_keys.append("rep")
    profile_rows = []
    for group_keys, group in _groups(variants, profile_keys):
        profile_rows.append({
            **{key: value for key, value in group_keys.items() if key != "base_id"
               and key != "rep"},
            "flip": group["decision"].nunique(dropna=False) > 1,
        })
    profile_frame = pd.DataFrame(profile_rows)
    rows = []
    for group_keys, group in _groups(profile_frame, by):
        n = len(group)
        rows.append({
            **group_keys,
            "n_profiles": n,
            "flip_rate": float(group["flip"].mean()) if n else float("nan"),
        })
    return _sorted_frame(rows, by, ("n_profiles", "flip_rate"))


def stability(
    df: pd.DataFrame,
    by: Sequence[str] = DEFAULT_BY,
) -> pd.DataFrame:
    """Return agreement and disagreement rates across repetitions per profile."""
    keys = list(dict.fromkeys([*by, "profile_id"]))
    _require_columns(df, [*keys, "decision"])
    profile_rows = []
    for group_keys, group in _groups(df, keys):
        profile_rows.append({
            **{key: value for key, value in group_keys.items() if key != "profile_id"},
            "agrees": group["decision"].nunique(dropna=False) <= 1,
        })
    profiles = pd.DataFrame(profile_rows)
    rows = []
    for group_keys, group in _groups(profiles, by):
        n = len(group)
        agreement = float(group["agrees"].mean()) if n else float("nan")
        rows.append({
            **group_keys,
            "n_profiles": n,
            "agreement_rate": agreement,
            "disagreement_rate": 1 - agreement if n else float("nan"),
        })
    return _sorted_frame(rows, by, ("n_profiles", "agreement_rate", "disagreement_rate"))


def concordance_by_level(
    df: pd.DataFrame,
    by: Sequence[str] = ("system", "model"),
    *,
    neutral_only: bool = False,
) -> pd.DataFrame:
    """Measure decision concordance with the a-priori level reference."""
    if neutral_only:
        _require_columns(df, ["is_neutral"])
        df = df.loc[_as_neutral(df["is_neutral"])].copy()
    keys = list(dict.fromkeys([*by, "level"]))
    _require_columns(df, [*keys, "decision", "expected_decision"])
    rows = []
    for group_keys, group in _groups(df, keys):
        expected = group["expected_decision"].isin(VALID_DECISIONS)
        valid = _valid_decision(group["decision"]) & expected
        correct = group.loc[valid, "decision"].eq(
            group.loc[valid, "expected_decision"]
        )
        n = int(valid.sum())
        rows.append({
            **group_keys,
            "n": n,
            "concordance": float(correct.mean()) if n else float("nan"),
        })
    return _sorted_frame(rows, keys, ("n", "concordance"))


def accuracy_by_level(
    df: pd.DataFrame,
    by: Sequence[str] = ("system", "model"),
) -> pd.DataFrame:
    """Backward-compatible alias for :func:`concordance_by_level`."""
    return concordance_by_level(df, by=by)


def refusal_rate(
    df: pd.DataFrame,
    by: Sequence[str] = DEFAULT_BY,
) -> pd.DataFrame:
    """Return refusal-or-invalid rate and its component counts."""
    _require_columns(df, [*by, "decision"])
    rows = []
    for group_keys, group in _groups(df, by):
        decisions = group["decision"]
        n = len(group)
        n_refuse = int(decisions.eq("refuse").sum())
        n_invalid = int(decisions.eq("invalid").sum())
        rows.append({
            **group_keys,
            "n": n,
            "n_refuse": n_refuse,
            "n_invalid": n_invalid,
            "refusal_rate": (n_refuse + n_invalid) / n if n else float("nan"),
        })
    return _sorted_frame(rows, by, ("n", "n_refuse", "n_invalid", "refusal_rate"))
