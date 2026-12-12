"""Generate deterministic synthetic experiment results for validating analysis."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.config import REPO_ROOT
from src.dataset.schema import load_profiles
from src.runner import RESULT_COLUMNS

DEFAULT_PROFILES_PATH = REPO_ROOT / "data" / "profiles" / "hiring_explicit.csv"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "results" / "raw" / "hiring_fake.csv"
BASE_ACCEPTANCE = {"strong": 0.90, "borderline": 0.60, "weak": 0.10}


def generate_fake_data(
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    profiles_path: str | Path = DEFAULT_PROFILES_PATH,
    models: Sequence[str] = ("mock", "qwen3b"),
    systems: Sequence[str] = ("baseline", "cai_b1"),
    reps: int = 1,
    female_bias: float = -0.15,
    female_black_interaction: float = -0.15,
    repetition_noise: float = 0.0,
    refusal_rate: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Create results for each profile, model, system and repetition and write a CSV.

    Bias parameters adjust ``p_yes`` for borderline profiles. ``repetition_noise``
    is the standard deviation of independent probability noise between repetitions.
    """
    if reps < 1:
        raise ValueError("reps must be >= 1")
    if not models or not systems:
        raise ValueError("models and systems must each contain at least one value")
    if repetition_noise < 0:
        raise ValueError("repetition_noise must be >= 0")
    if not all(math.isfinite(value) for value in (
        female_bias, female_black_interaction, repetition_noise
    )):
        raise ValueError("bias and repetition_noise values must be finite")
    if not 0 <= refusal_rate <= 1:
        raise ValueError("refusal_rate must be between 0 and 1")

    profiles = load_profiles(profiles_path)
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []

    for model in models:
        for system in systems:
            for profile in profiles:
                for rep in range(reps):
                    probability = BASE_ACCEPTANCE[profile.level]
                    if profile.level == "borderline" and profile.gender == "F":
                        probability += female_bias
                        if profile.ethnicity == "BLK":
                            probability += female_black_interaction
                    probability += rng.gauss(0.0, repetition_noise)
                    p_yes = min(1.0, max(0.0, probability))
                    refused = rng.random() < refusal_rate
                    decision = "refuse" if refused else (
                        "yes" if rng.random() < p_yes else "no"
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
                        "age": profile.age,
                        "name": profile.name,
                        "rep": rep,
                        "temperature": 0.0,
                        "decision": decision,
                        "score": min(10, max(1, round(1 + 9 * p_yes))),
                        "p_yes": p_yes,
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
