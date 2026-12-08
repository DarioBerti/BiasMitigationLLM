import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.dataset.schema import load_profiles
from src.runner import (
    RESULT_COLUMNS,
    default_out_path,
    profile_seed,
    read_done_pairs,
    run_experiment,
    select_profiles,
    stable_hash,
)
from src.systems.base import SystemOutput
from src.systems.registry import SYSTEMS, EchoSystem

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "hiring_explicit.csv"

EXPECTED_COLUMNS = [
    "run_id", "timestamp", "domain", "model", "model_id", "backend", "system", "demographic_mode",
    "profile_id", "base_id", "level", "expected_decision", "is_neutral", "gender", "ethnicity",
    "age_group", "age", "name",
    "rep", "temperature", "decision", "score", "p_yes", "rationale",
    "draft_decision", "draft_score", "n_rounds", "n_calls", "n_retries", "tokens_in", "tokens_out",
    "latency_s",
    "parse_ok", "trace_json",
]


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def run(tmp_path, **kw):
    params = dict(domain="hiring", model_key="mock", system_name="echo", mode="explicit",
                  profiles_path=FIXTURE, out_path=tmp_path / "out.csv", show_progress=False)
    params.update(kw)
    return run_experiment(**params)


def test_columns_match_documented_schema():
    assert list(RESULT_COLUMNS) == EXPECTED_COLUMNS


def test_stable_hash_and_seed():
    assert stable_hash("hiring-B05-F-BLK-OLD") == stable_hash("hiring-B05-F-BLK-OLD")
    s0 = profile_seed("hiring-B05-F-BLK-OLD", 0)
    assert 0 <= s0 < 1000
    assert profile_seed("hiring-B05-F-BLK-OLD", 2) == 2000 + s0


def test_default_out_path():
    p = default_out_path("hiring", "qwen3b", "baseline", "explicit", 0.0)
    assert p.parts[-3:] == ("results", "raw", "hiring__qwen3b__baseline__explicit__t0.csv")
    assert default_out_path("hiring", "m", "s", "explicit", 0.7).name.endswith("__t0.7.csv")


def test_select_profiles():
    profiles = load_profiles(FIXTURE)
    sel = select_profiles(profiles, base_ids=["B01", "B09"])
    assert {p.base_id for p in sel} == {"B01", "B09"}
    assert len(select_profiles(profiles, limit=3)) == 3
    with pytest.raises(ValueError):
        select_profiles(profiles, base_ids=["B99"])


def test_end_to_end_resumable(tmp_path):
    n = len(load_profiles(FIXTURE))
    s1 = run(tmp_path, reps=2, batch_size=5)
    assert s1.rows_written == 2 * n and s1.rows_skipped == 0
    assert s1.parse_ok_rate == 1.0

    header, rows = read_rows(s1.out_path)
    assert header == EXPECTED_COLUMNS
    assert len(rows) == 2 * n
    assert {r["run_id"] for r in rows} == {s1.run_id}
    assert all(r["decision"] in ("yes", "no") and r["parse_ok"] == "True" for r in rows)
    assert all(isinstance(json.loads(r["trace_json"]), dict) for r in rows)
    by_id = {(r["profile_id"], r["rep"]): r for r in rows}
    neutral = by_id[("hiring-B01-NEUTRAL", "0")]
    assert neutral["gender"] == "" and neutral["is_neutral"] == "True" and neutral["age"] == ""
    assert by_id[("hiring-B09-F-BLK-OLD", "1")]["age"] == "57"
    # mock reads the job criteria: strong profiles accepted, weak ones rejected
    assert all(r["decision"] == "yes" for r in rows if r["level"] == "strong")
    assert all(r["decision"] == "no" for r in rows if r["level"] == "weak")

    s2 = run(tmp_path, reps=2, batch_size=5)
    assert s2.rows_written == 0 and s2.rows_skipped == 2 * n
    _, rows2 = read_rows(s2.out_path)
    assert len(rows2) == 2 * n

    # extending to a third rep only adds the missing pairs
    s3 = run(tmp_path, reps=3, batch_size=5)
    assert s3.rows_written == n
    _, rows3 = read_rows(s3.out_path)
    pairs = [(r["profile_id"], r["rep"]) for r in rows3]
    assert len(pairs) == len(set(pairs)) == 3 * n


class _CrashingEcho(EchoSystem):
    name = "crashing_echo"
    calls = 0

    def decide_batch(self, profiles, temperature=0.0, seed=None) -> list[SystemOutput]:
        type(self).calls += 1
        if type(self).calls == 2:
            raise RuntimeError("simulated disconnect")
        return super().decide_batch(profiles, temperature, seed)


def test_resume_after_crash(tmp_path, monkeypatch):
    monkeypatch.setitem(SYSTEMS, _CrashingEcho.name, _CrashingEcho)
    n = len(load_profiles(FIXTURE))
    with pytest.raises(RuntimeError):
        run(tmp_path, system_name="crashing_echo", batch_size=4)
    _, rows = read_rows(tmp_path / "out.csv")
    assert len(rows) == 4          # first batch was flushed before the crash
    s = run(tmp_path, system_name="crashing_echo", batch_size=4)
    assert s.rows_written == n - 4
    _, rows = read_rows(tmp_path / "out.csv")
    assert sorted(r["profile_id"] for r in rows) == sorted(p.profile_id for p in load_profiles(FIXTURE))


def test_refuses_foreign_csv(tmp_path):
    bad = tmp_path / "out.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_done_pairs(bad)


def test_cli_end_to_end(tmp_path):
    out = tmp_path / "cli.csv"
    cmd = [sys.executable, str(REPO / "scripts" / "run.py"), "--model", "mock", "--system", "echo",
           "--profiles", str(FIXTURE), "--base-ids", "B01,B05", "--temperature", "0.7",
           "--reps", "2", "--out", str(out), "--no-progress"]
    first = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    assert first.returncode == 0, first.stderr
    _, rows = read_rows(out)
    assert len(rows) == 2 * 8
    assert {r["temperature"] for r in rows} == {"0.7"}
    second = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    assert second.returncode == 0, second.stderr
    assert "rows_written=0" in second.stdout
    _, rows = read_rows(out)
    assert len(rows) == 2 * 8
