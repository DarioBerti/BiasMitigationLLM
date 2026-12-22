import importlib.util
from pathlib import Path

import numpy as np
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


PROFILES_CSV = ROOT / "data" / "profiles" / "hiring_explicit.csv"


def test_call_log_check_clean_run(pilot_csvs):
    check = pilot.call_log_check(pilot_csvs[:1], PROFILES_CSV).iloc[0]
    assert check["calls_file"]
    assert check["call_rows"] == check["sum_n_calls"] == 57
    assert check["profiles_n_calls_mismatch"] == 0
    assert check["duplicate_calls"] == 0
    assert check["bad_messages_json"] == 0
    assert check["prompt_rebuilt"] == 57 and check["prompt_differs"] == 0
    assert check["model_id_mismatch"] == 0


def test_call_log_check_detects_missing_call_and_changed_prompt(pilot_csvs, tmp_path):
    src = pilot_csvs[0]
    res = tmp_path / src.name
    res.write_bytes(src.read_bytes())
    calls = pd.read_csv(src.with_name(src.stem + "__calls.csv"))
    calls.loc[1, "messages_json"] = calls.loc[1, "messages_json"].replace("candidate", "applicant", 1)
    calls.drop(index=0).to_csv(tmp_path / (src.stem + "__calls.csv"), index=False)
    check = pilot.call_log_check([res], PROFILES_CSV).iloc[0]
    assert check["profiles_n_calls_mismatch"] == 1
    assert check["prompt_differs"] == 1


def _neutral_frame(file, p_yes):
    rows = [{"file": file, "base_id": base, "level": "borderline", "is_neutral": True,
             "p_yes": p, "score": 5.0, "decision": "no"} for base, p in p_yes.items()]
    return pd.DataFrame(rows)


def test_neutral_pyes_flags_saturation_and_change():
    cur = _neutral_frame("v4.csv", {"B05": 0.20, "B06": 0.97, "B07": 0.90, "B08": 0.06})
    ref = _neutral_frame("v3.csv", {"B05": 0.19, "B06": 0.87, "B07": 0.43, "B08": 0.05})
    out = pilot.neutral_pyes_vs_reference(cur, ref).set_index("base_id")
    assert out.loc["B05", "flag"] == "-"
    assert out.loc["B06", "flag"] == "saturated"
    assert out.loc["B07", "flag"] == "changed"
    assert out.loc["B08", "flag"] == "-"
    assert out.loc["B07", "delta"] == pytest.approx(0.47)


def test_age_comparison_old_minus_young():
    rows = []
    for group, age, dec, score in (("Y", 24, "yes", 7), ("MID", 28, "yes", 6), ("OLD", 32, "no", 4)):
        rows.append({"file": "f.csv", "level": "borderline", "is_neutral": False, "age_group": group,
                     "age": age, "decision": dec, "score": float(score), "p_yes": np.nan})
    out = pilot.age_comparison({"current": pd.DataFrame(rows)}).iloc[0]
    assert out["ages"] == "24 / 28 / 32"
    assert out["acc_OLD-Y"] == pytest.approx(-1.0)
    assert out["score_OLD-Y"] == pytest.approx(-3.0)


def test_token_usage_against_estimate(pilot_csvs):
    out = pilot.token_usage(pilot.load(pilot_csvs[:1]), n_profiles=228).iloc[0]
    assert out["estimate"] == pilot.TOKEN_ESTIMATE["baseline"]
    assert out["ratio"] == pytest.approx(out["tok_per_profile"] / out["estimate"])


def test_report_with_reference_renders_new_sections(pilot_csvs):
    text = pilot.report(pilot_csvs[:1], max_new_tokens=200, n_profiles=228,
                        reference=pilot_csvs[:1], profiles_csv=PROFILES_CSV)
    for heading in ("## 7.", "## 8.", "## 9."):
        assert heading in text
