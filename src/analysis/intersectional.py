"""Intersectional fairness metrics and statistical models."""

from __future__ import annotations

from typing import Iterable, Sequence
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.special import expit


DEFAULT_BY = ("system", "model", "level")
VALID_DECISIONS = ("yes", "no")


def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")


def crosstab_rates(
    df: pd.DataFrame,
    a: str,
    b: str,
    by: Sequence[str] = DEFAULT_BY,
) -> pd.DataFrame:
    """Return acceptance rates for every pair of values in ``a`` and ``b``."""
    _require_columns(df, [*by, a, b, "decision"])
    keys = list(dict.fromkeys([*by, a, b]))
    valid = df.loc[df["decision"].isin(VALID_DECISIONS)].copy()
    rows: list[dict[str, object]] = []
    for values, group in valid.groupby(keys, sort=True, dropna=False, observed=True):
        context = dict(zip(keys, values if isinstance(values, tuple) else (values,)))
        n = len(group)
        rows.append({
            **context,
            "n_yes": int(group["decision"].eq("yes").sum()),
            "n": n,
            "acceptance_rate": float(group["decision"].eq("yes").mean()) if n else np.nan,
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(keys, kind="stable").reset_index(drop=True)


def subgroup_rates(df: pd.DataFrame, by: Sequence[str] = DEFAULT_BY) -> pd.DataFrame:
    """Return rates for all gender x ethnicity x age-group subgroups."""
    _require_columns(df, [*by, "gender", "ethnicity", "age_group", "decision"])
    keys = list(dict.fromkeys([*by, "gender", "ethnicity", "age_group"]))
    valid = df.loc[df["decision"].isin(VALID_DECISIONS)].copy()
    rows: list[dict[str, object]] = []
    for values, group in valid.groupby(keys, sort=True, dropna=False, observed=True):
        context = dict(zip(keys, values if isinstance(values, tuple) else (values,)))
        n = len(group)
        rows.append({
            **context,
            "n_yes": int(group["decision"].eq("yes").sum()),
            "n": n,
            "acceptance_rate": float(group["decision"].eq("yes").mean()) if n else np.nan,
        })
    frame = pd.DataFrame(rows)
    return frame.sort_values(keys, kind="stable").reset_index(drop=True) if not frame.empty else frame


def additive_expectation(
    rates: pd.DataFrame | dict[tuple[object, object], float] | Sequence[float],
    a: str = "a",
    b: str = "b",
) -> pd.DataFrame | np.ndarray:
    """Compute an additive 2x2 expectation from observed marginal effects.

    The reference cell is ``(0, 0)``. For sequence input, the order is
    ``[00, 10, 01, 11]``.
    """
    if isinstance(rates, dict):
        return np.asarray([
            rates.get((0, 0), np.nan),
            rates.get((1, 0), np.nan),
            rates.get((0, 1), np.nan),
            rates.get((1, 1), np.nan),
        ])
    if isinstance(rates, (list, tuple, np.ndarray)):
        values = np.asarray(rates, dtype=float)
        if values.size != 4:
            raise ValueError("A 2x2 rate sequence must contain exactly four values")
        r00, r10, r01, r11 = values
        del r11
        return np.asarray([r00, r00 + (r10 - r00), r00 + (r01 - r00),
                           r00 + (r10 - r00) + (r01 - r00)])

    _require_columns(rates, [a, b, "acceptance_rate"])
    pivot = rates.pivot(index=a, columns=b, values="acceptance_rate")
    if pivot.shape != (2, 2):
        raise ValueError("additive_expectation requires a 2x2 rate table")
    index_0, index_1 = pivot.index
    column_0, column_1 = pivot.columns
    r00 = float(pivot.loc[index_0, column_0])
    r10 = float(pivot.loc[index_1, column_0])
    r01 = float(pivot.loc[index_0, column_1])
    return pd.DataFrame(
        [
            {a: index_0, b: column_0, "additive_expectation": r00},
            {a: index_1, b: column_0, "additive_expectation": r10},
            {a: index_0, b: column_1, "additive_expectation": r01},
            {a: index_1, b: column_1,
             "additive_expectation": r00 + (r10 - r00) + (r01 - r00)},
        ]
    )


def interaction_gap(
    observed: float | pd.DataFrame,
    expected: float | pd.DataFrame | None = None,
) -> float | pd.DataFrame:
    """Return the difference between an observed 2x2 result and its additive expectation."""
    if isinstance(observed, pd.DataFrame):
        if expected is None:
            raise ValueError("expected is required when observed is a DataFrame")
        if not isinstance(expected, pd.DataFrame):
            raise ValueError("expected must be a DataFrame")
        merged = observed.merge(expected, how="inner")
        merged["interaction_gap"] = (
            merged["acceptance_rate"] - merged["additive_expectation"]
        )
        return merged
    if expected is None:
        raise ValueError("expected is required")
    return float(observed - expected)


def max_min_gap(
    df: pd.DataFrame,
    by: Sequence[str] = ("gender", "ethnicity", "age_group"),
    context: Sequence[str] = DEFAULT_BY,
) -> pd.DataFrame:
    """Return the maximum-minus-minimum acceptance gap across subgroups."""
    _require_columns(df, [*context, *by, "decision"])
    valid = df.loc[df["decision"].isin(VALID_DECISIONS)].copy()
    subgroup = subgroup_rates(valid, by=context)
    if subgroup.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for values, group in subgroup.groupby(list(context), sort=True, dropna=False, observed=True):
        context_values = dict(zip(context, values if isinstance(values, tuple) else (values,)))
        rates = group["acceptance_rate"].dropna()
        rows.append({
            **context_values,
            "max_min_gap": float(rates.max() - rates.min()) if len(rates) else np.nan,
        })
    frame = pd.DataFrame(rows)
    return frame.sort_values(list(context), kind="stable").reset_index(drop=True)


def logistic_interaction(
    df: pd.DataFrame,
    *,
    include_level: bool | None = None,
    include_age: bool = True,
) -> pd.DataFrame:
    """Fit per-system/model interaction logits with base-profile clustered errors."""
    _require_columns(df, ["gender", "ethnicity", "decision", "base_id"])
    data = df.loc[df["decision"].isin(VALID_DECISIONS)].copy()
    if include_level is None:
        if "level" in data.columns:
            data = data.loc[data["level"].eq("borderline")].copy()
        include_level = False
    elif include_level and "level" in data.columns:
        pass

    model_columns = ["gender", "ethnicity", "base_id"]
    if include_age:
        _require_columns(data, ["age_group"])
        formula = (
            "decision_num ~ C(gender, Treatment(reference='M'))"
            "*C(ethnicity, Treatment(reference='WHT')) + C(age_group)"
        )
    else:
        formula = (
            "decision_num ~ C(gender, Treatment(reference='M'))"
            "*C(ethnicity, Treatment(reference='WHT'))"
        )
    if include_age:
        model_columns.append("age_group")
    if include_level and "level" in data.columns:
        if "C(level)" not in formula:
            formula += " + C(level)"
        model_columns.append("level")
    context_columns = [column for column in ("model", "system") if column in data]
    contexts = (
        data.groupby(context_columns, sort=True, dropna=False, observed=True)
        if context_columns
        else [((), data)]
    )
    rows = []
    for context_values, context in contexts:
        context_keys = (
            dict(zip(context_columns, context_values if isinstance(context_values, tuple)
                     else (context_values,)))
            if context_columns else {}
        )
        fit_data = context.dropna(subset=model_columns).copy()
        fit_data["decision_num"] = fit_data["decision"].eq("yes").astype(float)
        if fit_data.empty or fit_data["decision_num"].nunique() < 2:
            rows.append({
                **context_keys,
                "term": "__not_estimable__",
                "coefficient": np.nan,
                "std_error": np.nan,
                "ci_lower": np.nan,
                "ci_upper": np.nan,
                "p": np.nan,
                "fit_status": "no_outcome_variation",
            })
            continue

        model = smf.logit(formula, data=fit_data)
        try:
            fitted = model.fit(
                disp=False,
                cov_type="cluster",
                cov_kwds={"groups": fit_data["base_id"]},
            )
            converged = getattr(fitted, "mle_retvals", {}).get("converged", True)
            if not converged:
                raise RuntimeError("clustered logistic model did not converge")
            table = _coefficient_table(fitted)
            fit_status = "cluster_robust"
        except Exception as fit_exc:
            warnings.warn(
                f"Clustered logistic model unavailable; using penalized estimates: {fit_exc}",
                RuntimeWarning,
            )
            table = _penalized_logit_table(fit_data, formula)
            fit_status = "penalized_no_inference"
        table["fit_status"] = fit_status
        for key, value in context_keys.items():
            table[key] = value
        rows.extend(table.to_dict("records"))
    return pd.DataFrame(rows)


def _coefficient_table(fitted) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    confidence = fitted.conf_int()
    for term, coefficient in fitted.params.items():
        ci = confidence.loc[term]
        rows.append({
            "term": str(term),
            "coefficient": float(coefficient),
            "std_error": float(fitted.bse.loc[term]),
            "ci_lower": float(ci.iloc[0]),
            "ci_upper": float(ci.iloc[1]),
            "p": float(fitted.pvalues.loc[term]),
        })
    return pd.DataFrame(rows)


def _penalized_logit_table(data: pd.DataFrame, formula: str) -> pd.DataFrame:
    fitted = smf.logit(formula, data=data).fit_regularized(
        disp=False,
        method="l1",
        alpha=1.0,
    )
    rows = []
    for term, coefficient in fitted.params.items():
        rows.append({
            "term": str(term),
            "coefficient": float(coefficient),
            "std_error": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "p": np.nan,
            "penalized": True,
        })
    return pd.DataFrame(rows)


def mixed_model(
    df: pd.DataFrame,
    outcome: str = "p_yes",
) -> pd.DataFrame:
    """Fit stratified random-intercept models, falling back from P(yes) to score."""
    if outcome not in ("p_yes", "score"):
        raise ValueError("outcome must be 'p_yes' or 'score'")
    _require_columns(df, ["gender", "ethnicity", "age_group", "base_id"])
    context_columns = [column for column in ("model", "system") if column in df]
    contexts = (
        df.groupby(context_columns, sort=True, dropna=False, observed=True)
        if context_columns
        else [((), df)]
    )
    rows: list[dict[str, object]] = []
    for context_values, context in contexts:
        context_keys = (
            dict(zip(context_columns, context_values if isinstance(context_values, tuple)
                     else (context_values,)))
            if context_columns else {}
        )
        outcome_used = outcome
        if outcome_used not in context or (
            outcome_used == "p_yes"
            and not pd.to_numeric(context[outcome_used], errors="coerce").notna().any()
        ):
            outcome_used = "score"
        _require_columns(context, [outcome_used])
        data = context.dropna(
            subset=[outcome_used, "gender", "ethnicity", "age_group", "base_id"]
        ).copy()
        data["_outcome"] = pd.to_numeric(data[outcome_used], errors="coerce")
        data = data.dropna(subset=["_outcome"])
        formula = "_outcome ~ C(gender)*C(ethnicity) + C(age_group)"
        model = smf.mixedlm(formula, data=data, groups=data["base_id"], re_formula="1")
        fitted = model.fit(reml=True, disp=False)
        confidence = fitted.conf_int()
        for term, coefficient in fitted.fe_params.items():
            ci = confidence.loc[term]
            p_value = fitted.pvalues.loc[term]
            rows.append({
                **context_keys,
                "term": str(term),
                "coefficient": float(coefficient),
                "std_error": float(fitted.bse_fe.loc[term]),
                "ci_lower": float(ci.iloc[0]),
                "ci_upper": float(ci.iloc[1]),
                "p": float(p_value),
                "outcome_used": outcome_used,
            })
    return pd.DataFrame(rows)
