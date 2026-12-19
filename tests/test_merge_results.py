"""Tests for merging partial runs (src/merge_results.py, scripts/merge_results.py)."""

import csv
import sys
from pathlib import Path

import pytest

from src.merge_results import MergeError, default_merged_path, merge_parts
from src.raw_log import CALL_COLUMNS, calls_path_for
from src.runner import RESULT_COLUMNS, RESULTS_RAW_DIR, run_experiment

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "hiring_explicit.csv"
sys.path.insert(0, str(REPO / "scripts"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, columns, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def part(tmp_path, who, base_ids, system="cai_b2", **kw):
    out = tmp_path / "parts" / f"hiring__mock__{system}__explicit__t0__part-{who}.csv"
    params = dict(domain="hiring", model_key="mock", system_name=system, mode="explicit",
                  profiles_path=FIXTURE, base_ids=base_ids, out_path=out, show_progress=False)
    params.update(kw)
    run_experiment(**params)
    return out


@pytest.fixture
def parts(tmp_path):
    return [part(tmp_path, "anna", ["B01"]), part(tmp_path, "bruno", ["B05", "B09"])]


def merge(tmp_path, parts, **kw):
    return merge_parts(parts, tmp_path / "merged.csv", profiles_path=FIXTURE, **kw)


def test_default_merged_path_drops_part_suffix():
    p = default_merged_path("results/raw/parts/hiring__groq-qwen27b__baseline__explicit__t0__part-anna.csv")
    assert p == RESULTS_RAW_DIR / "hiring__groq-qwen27b__baseline__explicit__t0.csv"


def test_merge_matches_single_run(tmp_path, parts):
    summary = merge(tmp_path, parts)
    full = tmp_path / "full.csv"
    run_experiment(domain="hiring", model_key="mock", system_name="cai_b2", mode="explicit",
                   profiles_path=FIXTURE, out_path=full, show_progress=False, batch_size=4)
    merged = read_csv(summary.out_path)
    single = read_csv(full)
    assert summary.n_parts == 2 and summary.n_rows == 12 and not summary.missing
    assert list(merged[0]) == list(RESULT_COLUMNS)
    assert [r["profile_id"] for r in merged] == [r["profile_id"] for r in single]
    assert [r["decision"] for r in merged] == [r["decision"] for r in single]

    calls = read_csv(summary.calls_path)
    assert list(calls[0]) == list(CALL_COLUMNS)
    assert summary.calls_path == calls_path_for(summary.out_path)
    assert len(calls) == sum(int(r["n_calls"]) for r in merged) == summary.n_calls
    first = [c["step"] for c in calls if c["profile_id"] == merged[0]["profile_id"]]
    assert first == ["draft", "critique", "revision"]


def test_keeps_cell_values_verbatim(tmp_path, parts):
    before = {r["profile_id"]: r for p in parts for r in read_csv(p)}
    for row in read_csv(merge(tmp_path, parts).out_path):
        assert row == before[row["profile_id"]]


def test_duplicates_are_rejected_and_nothing_is_written(tmp_path, parts):
    extra = part(tmp_path, "carla", ["B01"])
    with pytest.raises(MergeError, match="duplicated"):
        merge(tmp_path, parts + [extra])
    assert not (tmp_path / "merged.csv").exists()
    assert not calls_path_for(tmp_path / "merged.csv").exists()


def test_missing_profiles_are_rejected_unless_allowed(tmp_path, parts):
    with pytest.raises(MergeError, match="4 of 12 .* missing"):
        merge(tmp_path, parts[1:])
    summary = merge(tmp_path, parts[1:], allow_incomplete=True)
    assert summary.n_rows == 8 and len(summary.missing) == 4
    assert {pid for pid, _ in summary.missing} == {r["profile_id"] for r in read_csv(parts[0])}


def test_expected_reps(tmp_path, parts):
    with pytest.raises(MergeError, match="12 of 24"):
        merge(tmp_path, parts, reps=2)


def test_mixed_runs_are_rejected(tmp_path, parts):
    other = part(tmp_path, "dario", ["B01"], system="baseline")
    with pytest.raises(MergeError, match="disagree on system"):
        merge(tmp_path, [parts[1], other])


def test_missing_call_log_is_rejected(tmp_path, parts):
    calls_path_for(parts[0]).unlink()
    with pytest.raises(MergeError, match="call log .* is missing"):
        merge(tmp_path, parts)


def test_call_count_must_match_n_calls(tmp_path, parts):
    log = calls_path_for(parts[0])
    rows = read_csv(log)
    write_csv(log, CALL_COLUMNS, rows[1:])
    with pytest.raises(MergeError, match="n_calls differs"):
        merge(tmp_path, parts)


def test_orphan_calls_are_dropped(tmp_path, parts):
    log = calls_path_for(parts[0])
    rows = read_csv(log)
    orphan = dict(rows[0], profile_id="hiring-B01-ghost")
    write_csv(log, CALL_COLUMNS, rows + [orphan])
    summary = merge(tmp_path, parts)
    assert summary.orphan_calls_dropped == 1
    assert "hiring-B01-ghost" not in {c["profile_id"] for c in read_csv(summary.calls_path)}


def test_wrong_columns_are_rejected(tmp_path, parts):
    rows = read_csv(parts[0])
    write_csv(parts[0], [c for c in RESULT_COLUMNS if c != "trace_json"],
              [{k: v for k, v in r.items() if k != "trace_json"} for r in rows])
    with pytest.raises(MergeError, match="columns"):
        merge(tmp_path, parts)


def test_existing_output_needs_overwrite(tmp_path, parts):
    merge(tmp_path, parts)
    with pytest.raises(MergeError, match="already exists"):
        merge(tmp_path, parts)
    assert merge(tmp_path, parts, overwrite=True).n_rows == 12


def test_delete_parts_after_success(tmp_path, parts):
    merge(tmp_path, parts, delete_parts=True)
    for p in parts:
        assert not p.exists() and not calls_path_for(p).exists()


def test_delete_parts_keeps_files_on_failure(tmp_path, parts):
    with pytest.raises(MergeError):
        merge(tmp_path, parts[1:], delete_parts=True)
    assert all(p.exists() and calls_path_for(p).exists() for p in parts)


def test_cli_ignores_call_logs_in_glob(tmp_path, parts, capsys):
    import merge_results as cli

    out = tmp_path / "cli.csv"
    files = parts + [calls_path_for(p) for p in parts]
    assert cli.main([str(f) for f in files] + ["--out", str(out), "--profiles", str(FIXTURE)]) == 0
    assert len(read_csv(out)) == 12
    assert "12 rows" in capsys.readouterr().out
    assert cli.main([str(f) for f in parts[1:]] + ["--out", str(tmp_path / "x.csv"),
                                               "--profiles", str(FIXTURE)]) == 1
