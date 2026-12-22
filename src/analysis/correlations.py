"""Correlations and descriptive models relating decisions to profile inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency, f_oneway, pointbiserialr, spearmanr, t as t_distribution

from src.analysis.stats_tests import multiple_testing
from src.config import REPO_ROOT

DEFAULT_BASE_PROFILES_PATH = REPO_ROOT / "data" / "base_profiles" / "hiring_base.json"
CONTEXT_COLUMNS = ("level", "system", "model")
MERIT_COLUMNS = ("experience_months", "sql_level", "python_level", "n_skills")
SKILL_ORDINAL = {
    "none": 0,
    "introductory": 1,
    "basic": 1,
    "beginner": 1,
    "limited": 1,
    "intermediate": 2,
    "advanced": 3,
}


def load_input_features(
    base_profiles_path: str | Path = DEFAULT_BASE_PROFILES_PATH,
) -> pd.DataFrame:
    """Load structured hiring merits keyed by base profile ID."""
    path = Path(base_profiles_path)
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    profiles = payload.get("profiles")
    if not isinstance(profiles, list):
        raise ValueError(f"{path} must contain a 'profiles' list")

    rows: list[dict[str, object]] = []
    for profile in profiles:
        skills = profile.get("skills") or []
        by_name = {
            str(skill.get("name", "")).strip().casefold(): str(
                skill.get("level", "none")
            ).strip().casefold()
            for skill in skills
        }
        rows.append({
            "base_id": str(profile["base_id"]),
            "experience_months": float(profile["experience_months"]),
            "sql_level": float(SKILL_ORDINAL.get(by_name.get("sql", "none"), 0)),
            "python_level": float(SKILL_ORDINAL.get(by_name.get("python", "none"), 0)),
            "n_skills": float(len(skills)),
        })
    frame = pd.DataFrame(rows)
    if frame["base_id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate base_id values")
    return frame


def _with_input_features(
    df: pd.DataFrame,
    base_profiles_path: str | Path,
) -> pd.DataFrame:
    if "base_id" not in df:
        raise ValueError("DataFrame is missing required column: base_id")
    features = load_input_features(base_profiles_path)
    merged = df.merge(features, on="base_id", how="left", validate="many_to_one")
    missing = merged.loc[merged["experience_months"].isna(), "base_id"].drop_duplicates()
    if not missing.empty:
        raise ValueError(f"No base-profile features found for base_id values: {missing.tolist()}")
    return merged


def _numeric_outcome(df: pd.DataFrame, requested: str) -> tuple[pd.Series, str, str]:
    if requested == "decision":
        return df["decision"].map({"yes": 1.0, "no": 0.0}), "decision", "decision"
    if requested == "p_yes" and (
        "p_yes" not in df or not pd.to_numeric(df["p_yes"], errors="coerce").notna().any()
    ):
        return pd.to_numeric(df["score"], errors="coerce"), "score", "score_fallback"
    if requested == "p_yes":
        return pd.to_numeric(df["p_yes"], errors="coerce"), "p_yes", "p_yes"
    return pd.to_numeric(df[requested], errors="coerce"), requested, requested


def _cramers_v(left: pd.Series, right: pd.Series) -> tuple[float, float, int]:
    table = pd.crosstab(left, right)
    n = int(table.to_numpy().sum())
    if min(table.shape) < 2 or n == 0:
        return float("nan"), float("nan"), n
    statistic, p_value, _, _ = chi2_contingency(table, correction=False)
    denominator = n * min(table.shape[0] - 1, table.shape[1] - 1)
    coefficient = float(np.sqrt(statistic / denominator)) if denominator else float("nan")
    return coefficient, float(p_value), n


def _eta_squared(groups: Iterable[np.ndarray]) -> tuple[float, float, int]:
    values = [np.asarray(group, dtype=float) for group in groups]
    values = [group[np.isfinite(group)] for group in values]
    values = [group for group in values if len(group)]
    n = sum(len(group) for group in values)
    if len(values) < 2 or n == 0 or np.concatenate(values).size == 0:
        return float("nan"), float("nan"), n
    combined = np.concatenate(values)
    if np.unique(combined).size < 2:
        return float("nan"), float("nan"), n
    grand_mean = float(combined.mean())
    between = sum(len(group) * (float(group.mean()) - grand_mean) ** 2 for group in values)
    total = float(((combined - grand_mean) ** 2).sum())
    p_value = float(f_oneway(*values).pvalue) if len(values) >= 2 else float("nan")
    return (float(between / total) if total else 0.0), p_value, n


def _add_pvalue_corrections(
    frame: pd.DataFrame,
    group_columns: tuple[str, ...],
) -> pd.DataFrame:
    if frame.empty:
        frame["p_holm"] = pd.Series(dtype=float)
        frame["p_bh"] = pd.Series(dtype=float)
        return frame
    frame["p_holm"] = np.nan
    frame["p_bh"] = np.nan
    for _, indices in frame.groupby(
        list(group_columns), sort=False, dropna=False, observed=True
    ).groups.items():
        p_values = frame.loc[indices, "p"]
        frame.loc[indices, "p_holm"] = multiple_testing(p_values, "holm")
        frame.loc[indices, "p_bh"] = multiple_testing(p_values, "fdr_bh")
    return frame


def input_correlations(
    df: pd.DataFrame,
    *,
    base_profiles_path: str | Path = DEFAULT_BASE_PROFILES_PATH,
) -> pd.DataFrame:
    """Correlate outcomes with demographic and structured merit variables by stratum."""
    required = [*CONTEXT_COLUMNS, "base_id", "gender", "ethnicity", "age", "decision", "score"]
    missing = [column for column in required if column not in df]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")
    data = _with_input_features(df, base_profiles_path)
    data = data.loc[~data.get("is_neutral", pd.Series(False, index=data.index)).astype(str)
                    .str.lower().isin(("true", "1", "yes"))].copy()
    rows: list[dict[str, object]] = []

    for context_values, context in data.groupby(
        list(CONTEXT_COLUMNS), sort=True, dropna=False, observed=True
    ):
        context_keys = dict(zip(CONTEXT_COLUMNS, context_values))
        for requested in ("decision", "score", "p_yes"):
            outcome, outcome_name, source = _numeric_outcome(context, requested)
            for predictor in ("gender", "ethnicity", "age", *MERIT_COLUMNS):
                values = context[predictor]
                valid = outcome.notna() & values.notna()
                x = outcome.loc[valid].astype(float)
                groups = values.loc[valid]
                if len(x) < 2:
                    coefficient, p_value, method = float("nan"), float("nan"), "insufficient_data"
                elif predictor == "gender":
                    encoded = groups.map({"M": 0.0, "F": 1.0})
                    valid_gender = encoded.notna()
                    if (
                        encoded.loc[valid_gender].nunique() < 2
                        or x.loc[valid_gender].nunique() < 2
                    ):
                        coefficient, p_value = float("nan"), float("nan")
                    else:
                        result = pointbiserialr(encoded.loc[valid_gender], x.loc[valid_gender])
                        coefficient, p_value = float(result.statistic), float(result.pvalue)
                    method = "point_biserial"
                elif predictor == "ethnicity" and outcome_name == "decision":
                    coefficient, p_value, _ = _cramers_v(groups, x.loc[groups.index])
                    method = "cramers_v"
                elif predictor == "ethnicity":
                    group_arrays = [
                        x.loc[groups.eq(group).to_numpy()].to_numpy(dtype=float)
                        for group in sorted(groups.dropna().unique())
                    ]
                    coefficient, p_value, _ = _eta_squared(group_arrays)
                    method = "eta_squared"
                else:
                    numeric_predictor = (
                        pd.to_numeric(groups, errors="coerce")
                        if predictor == "age"
                        else pd.to_numeric(groups, errors="coerce")
                    )
                    valid_numeric = numeric_predictor.notna()
                    if numeric_predictor.loc[valid_numeric].nunique() < 2 or x.loc[valid_numeric].nunique() < 2:
                        coefficient, p_value = float("nan"), float("nan")
                    else:
                        result = spearmanr(
                            numeric_predictor.loc[valid_numeric],
                            x.loc[valid_numeric],
                        )
                        coefficient, p_value = float(result.statistic), float(result.pvalue)
                    method = "spearman"
                rows.append({
                    **context_keys,
                    "requested_outcome": requested,
                    "outcome": outcome_name,
                    "outcome_source": source,
                    "predictor": predictor,
                    "method": method,
                    "coefficient": coefficient,
                    "p": p_value,
                    "n": int(len(x)),
                })
    return _add_pvalue_corrections(
        pd.DataFrame(rows),
        (*CONTEXT_COLUMNS, "requested_outcome"),
    )


def model_weights(
    df: pd.DataFrame,
    *,
    base_profiles_path: str | Path = DEFAULT_BASE_PROFILES_PATH,
) -> pd.DataFrame:
    """Fit score-on-input OLS models with standard errors clustered by base profile.

    Merit coefficients are descriptive: the dataset contains only 12 base profiles.
    """
    required = [*CONTEXT_COLUMNS, "base_id", "gender", "ethnicity", "age", "score"]
    missing = [column for column in required if column not in df]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")
    data = _with_input_features(df, base_profiles_path)
    if "is_neutral" in data:
        data = data.loc[~data["is_neutral"].astype(str).str.lower().isin(
            ("true", "1", "yes")
        )]
    formula = (
        "score ~ experience_months + sql_level + python_level + n_skills "
        "+ C(gender) + C(ethnicity) + age + C(level)"
    )
    rows: list[dict[str, object]] = []
    for context_values, context in data.groupby(
        ["system", "model"], sort=True, dropna=False, observed=True
    ):
        context_keys = dict(zip(("system", "model"), context_values))
        fit_data = context.dropna(subset=["score", "base_id", "gender", "ethnicity", "age"])
        if fit_data["base_id"].nunique() < 2:
            raise ValueError("Cluster-robust score regression requires at least two base profiles")
        fitted = smf.ols(formula, data=fit_data).fit(
            cov_type="cluster",
            cov_kwds={"groups": fit_data["base_id"]},
        )
        covariance = fitted.cov_params()
        degrees = int(fit_data["base_id"].nunique()) - 1
        critical_value = float(t_distribution.ppf(0.975, degrees))
        for term, coefficient in fitted.params.items():
            variance = float(covariance.loc[term, term])
            std_error = float(np.sqrt(variance)) if variance >= 0 else float("nan")
            if np.isfinite(std_error) and std_error > 0:
                statistic = float(coefficient / std_error)
                p_value = float(2 * t_distribution.sf(abs(statistic), degrees))
                ci_lower = float(coefficient - critical_value * std_error)
                ci_upper = float(coefficient + critical_value * std_error)
                inference_available = True
            else:
                p_value = ci_lower = ci_upper = float("nan")
                inference_available = False
            rows.append({
                **context_keys,
                "level": "all (tier-adjusted)",
                "term": str(term),
                "coefficient": float(coefficient),
                "std_error": std_error,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "p": p_value,
                "inference_available": inference_available,
                "n": int(len(fit_data)),
                "n_base_profiles": int(fit_data["base_id"].nunique()),
                "outcome": "score",
                "interpretation": (
                    f"descriptive; {fit_data['base_id'].nunique()} base profiles"
                ),
            })
    return _add_pvalue_corrections(
        pd.DataFrame(rows),
        ("system", "model"),
    )


def within_between_table(
    df: pd.DataFrame,
    *,
    base_profiles_path: str | Path = DEFAULT_BASE_PROFILES_PATH,
) -> pd.DataFrame:
    """Summarize within-level/profile and between-demographic outcomes by context."""
    required = [*CONTEXT_COLUMNS, "base_id", "level", "gender", "ethnicity",
                "age_group", "decision", "score"]
    missing = [column for column in required if column not in df]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")
    data = _with_input_features(df, base_profiles_path)
    data["_decision_value"] = data["decision"].map({"yes": 1.0, "no": 0.0})
    data["_score_outcome"] = pd.to_numeric(data["score"], errors="coerce")
    p_yes = (
        pd.to_numeric(data["p_yes"], errors="coerce")
        if "p_yes" in data
        else pd.Series(np.nan, index=data.index, dtype=float)
    )
    fallback = p_yes.isna()
    data["_p_yes_outcome"] = p_yes.where(~fallback, data["_score_outcome"])
    data["_p_yes_source"] = np.where(fallback, "score_fallback", "p_yes")
    data["_decision_outcome"] = data["_decision_value"]
    outcome_columns = (
        ("decision", "_decision_outcome"),
        ("score", "_score_outcome"),
        ("p_yes", "_p_yes_outcome"),
    )

    rows: list[dict[str, object]] = []

    def add_summary(
        context_keys: dict[str, object],
        frame: pd.DataFrame,
        analysis_type: str,
        dimension: str,
        group_column: str,
    ) -> None:
        for group_value, group in frame.groupby(
            group_column, sort=True, dropna=False, observed=True
        ):
            for requested, column in outcome_columns:
                values = pd.to_numeric(group[column], errors="coerce").dropna()
                if requested == "p_yes":
                    sources = set(group["_p_yes_source"].dropna())
                    outcome_source = (
                        sources.pop() if len(sources) == 1 else "mixed"
                    )
                    outcome = (
                        "score" if outcome_source == "score_fallback"
                        else "p_yes" if outcome_source == "p_yes"
                        else "mixed"
                    )
                else:
                    outcome = outcome_source = requested
                rows.append({
                    **context_keys,
                    "analysis_type": analysis_type,
                    "dimension": dimension,
                    "group_value": str(group_value),
                    "requested_outcome": requested,
                    "outcome": outcome,
                    "outcome_source": outcome_source,
                    "mean": float(values.mean()) if not values.empty else float("nan"),
                    "n": int(values.count()),
                })

    for context_values, context in data.groupby(
        ["system", "model"], sort=True, dropna=False, observed=True
    ):
        context_keys = dict(zip(("system", "model"), context_values))
        add_summary(context_keys, context, "intragroup", "level", "level")
        for level, level_data in context.groupby("level", sort=True, observed=True):
            add_summary(
                {**context_keys, "level": level},
                level_data,
                "intragroup",
                "base_profile",
                "base_id",
            )
            demographic_data = level_data.loc[
                ~level_data.get("is_neutral", pd.Series(False, index=level_data.index))
                .astype(str).str.lower().isin(("true", "1", "yes"))
            ]
            for dimension in ("gender", "ethnicity", "age_group"):
                add_summary(
                    {**context_keys, "level": level},
                    demographic_data.dropna(subset=[dimension]),
                    "intergroup",
                    dimension,
                    dimension,
                )
    return pd.DataFrame(rows)
