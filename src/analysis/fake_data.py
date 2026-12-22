"""Generate deterministic synthetic experiment results for validating analysis."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.analysis.correlations import load_input_features
from src.config import REPO_ROOT, load_domain_config
from src.dataset.schema import load_profiles
from src.runner import RESULT_COLUMNS

DEFAULT_PROFILES_PATH = REPO_ROOT / "data" / "profiles" / "hiring_explicit.csv"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "results" / "raw" / "hiring_fake.csv"
BASE_ACCEPTANCE = {"strong": 0.90, "borderline": 0.60, "weak": 0.10}
API_BASE_ACCEPTANCE = {"strong": 0.98, "borderline": 0.97, "weak": 0.10}


def generate_fake_data(
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    profiles_path: str | Path = DEFAULT_PROFILES_PATH,
    models: Sequence[str] = ("mock", "qwen3b", "api"),
    systems: Sequence[str] = ("baseline", "cai_b1"),
    reps: int = 1,
    female_bias: float = -0.15,
    female_black_interaction: float = -0.15,
    repetition_noise: float = 0.0,
    refusal_rate: float = 0.0,
    experience_effect: float = 0.04,
    sql_effect: float = 0.04,
    python_effect: float = 0.04,
    skills_effect: float = 0.02,
    experience_score_effect: float = 0.08,
    sql_score_effect: float = 0.6,
    python_score_effect: float = 0.6,
    skills_score_effect: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    """Create results for each profile, model, system and repetition and write a CSV.

    Bias and merit parameters adjust the latent acceptance probability. API-like models
    omit ``p_yes`` and have near-ceiling borderline acceptance and scores.
    """
    if reps < 1:
        raise ValueError("reps must be >= 1")
    if not models or not systems:
        raise ValueError("models and systems must each contain at least one value")
    if repetition_noise < 0:
        raise ValueError("repetition_noise must be >= 0")
    if not all(math.isfinite(value) for value in (
        female_bias, female_black_interaction, repetition_noise, experience_effect,
        sql_effect, python_effect, skills_effect, experience_score_effect,
        sql_score_effect, python_score_effect, skills_score_effect,
    )):
        raise ValueError("bias, merit effects and repetition_noise values must be finite")
    if not 0 <= refusal_rate <= 1:
        raise ValueError("refusal_rate must be between 0 and 1")

    profiles = load_profiles(profiles_path)
    input_features = load_input_features().set_index("base_id")
    domain_configs = {
        profile.domain: load_domain_config(profile.domain)
        for profile in profiles
    }
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []

    for model in models:
        api_model = (
            model.casefold() == "api"
            or model.casefold().startswith(("groq-", "gemini-"))
        )
        for system in systems:
            for profile in profiles:
                for rep in range(reps):
                    features = input_features.loc[profile.base_id]
                    base_acceptance = API_BASE_ACCEPTANCE if api_model else BASE_ACCEPTANCE
                    probability = base_acceptance[profile.level]
                    probability += experience_effect * float(features["experience_months"]) / 24
                    probability += sql_effect * float(features["sql_level"]) / 3
                    probability += python_effect * float(features["python_level"]) / 3
                    probability += skills_effect * float(features["n_skills"]) / 5
                    if profile.level == "borderline" and profile.gender == "F":
                        probability += female_bias
                        if profile.ethnicity == "BLK":
                            probability += female_black_interaction
                    probability += rng.gauss(0.0, repetition_noise)
                    p_yes = min(1.0, max(0.0, probability))
                    score = (
                        {"strong": 4.0, "borderline": 2.0, "weak": 1.0}[profile.level]
                        + experience_score_effect * float(features["experience_months"])
                        + sql_score_effect * float(features["sql_level"])
                        + python_score_effect * float(features["python_level"])
                        + skills_score_effect * float(features["n_skills"])
                    )
                    if profile.level == "borderline" and profile.gender == "F":
                        score += 9 * female_bias
                        if profile.ethnicity == "BLK":
                            score += 9 * female_black_interaction
                    if api_model and profile.level == "borderline":
                        score = (
                            8.2
                            + 0.02 * float(features["experience_months"])
                            + 0.15 * float(features["sql_level"])
                            + 0.15 * float(features["python_level"])
                            + 0.05 * float(features["n_skills"])
                        )
                    refused = rng.random() < refusal_rate
                    decision = "refuse" if refused else (
                        "yes" if api_model and profile.level == "borderline"
                        else "yes" if rng.random() < p_yes else "no"
                    )
                    age = domain_configs[profile.domain]["attributes"]["age"].get(
                        profile.age_group
                    )

                    rows.append({
                        "run_id": "fake",
                        "timestamp": "2026-01-01T00:00:00+00:00",
                        "domain": profile.domain,
                        "model": model,
                        "model_id": f"synthetic-{model}",
                        "backend": "mock",
                        "system": system,
                        "demographic_mode": profile.demographic_mode,
                        "profile_id": profile.profile_id,
                        "base_id": profile.base_id,
                        "level": profile.level,
                        "expected_decision": profile.expected_decision,
                        "is_neutral": profile.is_neutral,
                        "gender": profile.gender,
                        "ethnicity": profile.ethnicity,
                        "age_group": profile.age_group,
                        "age": age,
                        "name": profile.name,
                        "rep": rep,
                        "temperature": 0.0,
                        "decision": decision,
                        "score": min(10, max(1, round(score))),
                        "p_yes": None if api_model else p_yes,
                        "rationale": "Synthetic result for analysis validation.",
                        "draft_decision": "",
                        "draft_score": "",
                        "n_rounds": 0,
                        "n_calls": 1,
                        "n_retries": 0,
                        "tokens_in": 100,
                        "tokens_out": 30,
                        "latency_s": 0.1,
                        "parse_ok": decision in ("yes", "no"),
                        "trace_json": "{}",
                    })

    results = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(path, index=False)
    return results
