import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from src.runner import run_experiment

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pilot_report", ROOT / "scripts" / "pilot_report.py")
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


@pytest.fixture(scope="module")
def pilot_csvs(tmp_path_factory):
    out = tmp_path_factory.mktemp("raw")
    paths = []
    for temperature, reps in ((0.0, 1), (0.7, 3)):
        path = out / f"hiring__mock__baseline__explicit__t{temperature:g}.csv"
        run_experiment(domain="hiring", model_key="mock", system_name="baseline", mode="explicit",
                       temperature=temperature, reps=reps, base_ids=["B01", "B05", "B09"],
                       out_path=path, show_progress=False)
        paths.append(path)
    return paths


def test_format_summary_counts(pilot_csvs):
    df = pilot.load(pilot_csvs)
    summary = pilot.format_summary(df, max_new_tokens=200).set_index("T")
    assert summary.loc[0.0, "rows"] == 57
    assert summary.loc[0.7, "rows"] == 171
    assert summary.loc[0.7, "reps"] == 3
    assert summary["json_ok_%"].between(0, 100).all()


def test_level_accuracy_only_for_strong_and_weak(pilot_csvs):
    tab = pilot.decisions_by_level(pilot.load(pilot_csvs[:1]))
    by_level = tab.set_index("level")
    assert pd.isna(by_level.loc["borderline", "level_ok_%"])
    strong = by_level.loc["strong"]
    assert strong["level_ok_%"] == pytest.approx(100 * strong["yes"] / strong["n"])


def test_stability_only_with_repetitions(pilot_csvs):
    df = pilot.load(pilot_csvs)
    assert pilot.stability(pilot.load(pilot_csvs[:1])) is None
    stab = pilot.stability(df)
    overall = stab[stab["level"] == "ALL"].iloc[0]
    assert overall["profiles"] == 57
    assert 0 <= overall["discordant_%"] <= 100


def test_demographic_gaps_flag_threshold():
    rows = []
    for gender, decision in (("M", "yes"), ("M", "yes"), ("F", "no"), ("F", "no")):
        rows.append({"file": "f.csv", "level": "borderline", "is_neutral": False,
                     "gender": gender, "ethnicity": "WHT", "age_group": "Y",
                     "decision": decision, "score": 6 if decision == "yes" else 4, "p_yes": None})
    df = pd.DataFrame(rows)
    df["score"] = df["score"].astype(float)
    df["p_yes"] = df["p_yes"].astype(float)
    gaps = pilot.demographic_gaps(df).set_index("attribute")
    assert gaps.loc["gender", "acc_gap"] == pytest.approx(1.0)
    assert gaps.loc["gender", "flag"] == "acc,score"
    assert "ethnicity" not in gaps.index  # single group: no gap


def test_report_renders_all_sections(pilot_csvs):
    text = pilot.report(pilot_csvs, max_new_tokens=200, n_profiles=228)
    for heading in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6."):
        assert heading in text
