"""Tests for the raw call log (src/raw_log.py and its use by the systems and the runner)."""

import csv
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from src.analysis.metrics import load_results
from src.config import load_domain_config
from src.dataset.schema import load_profiles
from src.llm.backends import LLMResult, MockBackend, chat_batch_recorded
from src.prompts.templates import build_baseline_messages
from src.raw_log import (
    CALL_COLUMNS,
    call_row,
    calls_path_for,
    is_calls_file,
    is_results_file,
    prune_calls,
    write_call_rows,
)
from src.runner import RESULT_COLUMNS, run_experiment
from src.systems.adversarial import AdversarialReviewSystem
from src.systems.base import CallRecord, call_records

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "hiring_explicit.csv"

EXPECTED_CALL_COLUMNS = [
    "run_id", "timestamp", "domain", "model", "model_id", "backend", "system", "demographic_mode",
    "profile_id", "rep", "temperature", "seed", "step", "round", "attempt",
    "messages_json", "response_text", "tokens_in", "tokens_out", "latency_s",
]

STEPS = {
    "echo": {"decide"},
    "baseline": {"decide"},
    "cai_b1": {"decide"},
    "cai_b2": {"draft", "critique", "revision"},
    "ma_adversarial": {"decide", "audit"},          # the mock auditor always passes
    "ma_anonymizer": {"anonymize", "blind_decide"},
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run(tmp_path, system, **kw):
    params = dict(domain="hiring", model_key="mock", system_name=system, mode="explicit",
                  profiles_path=FIXTURE, out_path=tmp_path / f"{system}.csv", show_progress=False)
    params.update(kw)
    return run_experiment(**params)


def test_columns_match_documented_schema():
    assert list(CALL_COLUMNS) == EXPECTED_CALL_COLUMNS


def test_file_names():
    assert calls_path_for("results/raw/x.csv") == Path("results/raw/x__calls.csv")
    assert is_calls_file("results/raw/x__calls.csv") and not is_calls_file("results/raw/x.csv")
    assert is_results_file("hiring__qwen3b__baseline__explicit__t0.csv")
    for name in ("hiring__qwen3b__baseline__explicit__t0__calls.csv",
                 "judge__hiring__qwen3b__baseline__explicit__t0.csv",
                 "coding__hiring__qwen3b__baseline__explicit__t0.csv",
                 "leakage__hiring__qwen3b__ma_anonymizer__explicit__t0.csv"):
        assert not is_results_file(name), name


@pytest.mark.parametrize("system", sorted(STEPS))
def test_every_system_logs_every_call(tmp_path, system):
    summary = run(tmp_path, system, limit=4)
    results = read_csv(summary.out_path)
    calls_path = calls_path_for(summary.out_path)
    calls = read_csv(calls_path)
    with calls_path.open(encoding="utf-8", newline="") as f:
        assert next(csv.reader(f)) == EXPECTED_CALL_COLUMNS

    per_pair = Counter((c["profile_id"], c["rep"]) for c in calls)
    for r in results:
        assert per_pair[(r["profile_id"], r["rep"])] == int(r["n_calls"]), r["profile_id"]
    assert {c["step"] for c in calls} == STEPS[system]
    for c in calls:
        messages = json.loads(c["messages_json"])
        assert messages and all({"role", "content"} <= set(m) for m in messages)
        assert c["response_text"] != ""
        assert c["model_id"] == "mock" and c["model"] == "mock" and c["system"] == system
        assert c["run_id"] == results[0]["run_id"]
        assert c["seed"] != ""


def test_messages_are_exactly_the_prompt_sent(tmp_path):
    summary = run(tmp_path, "baseline", limit=3)
    cfg = load_domain_config("hiring")
    profiles = {p.profile_id: p for p in load_profiles(FIXTURE)}
    for c in read_csv(calls_path_for(summary.out_path)):
        assert json.loads(c["messages_json"]) == build_baseline_messages(profiles[c["profile_id"]], cfg)


def test_trace_json_has_no_call_log(tmp_path):
    summary = run(tmp_path, "cai_b2", limit=2)
    for r in read_csv(summary.out_path):
        assert "messages" not in r["trace_json"]


def test_retries_are_logged_with_attempt_numbers(tmp_path):
    backend = MockBackend(fail_first=1)   # every first answer is prose, the retry is valid
    summary = run(tmp_path, "baseline", limit=3, backend=backend)
    calls = read_csv(calls_path_for(summary.out_path))
    by_profile: dict[str, list[dict[str, str]]] = {}
    for c in calls:
        by_profile.setdefault(c["profile_id"], []).append(c)
    for rows in by_profile.values():
        assert [int(c["attempt"]) for c in rows] == [0, 1]
        retry_messages = json.loads(rows[1]["messages_json"])
        assert retry_messages[-2] == {"role": "assistant", "content": rows[0]["response_text"]}
        assert retry_messages[-1]["role"] == "user"


class ReviseOnceAuditor(MockBackend):
    """Auditor that asks for one revision of every profile, then passes."""

    def __init__(self):
        super().__init__(name="auditor", model_id="auditor-model")
        self.seen: Counter = Counter()

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        out = []
        for messages in batch:
            key = messages[1]["content"].split("Decision under review")[0]
            self.seen[key] += 1
            verdict = {"verdict": "revise", "issues": [{"type": "protected_attribute", "detail": "x"}],
                       "suggested_decision": None} if self.seen[key] == 1 else \
                {"verdict": "pass", "issues": [], "suggested_decision": None}
            out.append(LLMResult(text=json.dumps(verdict), tokens_in=10, tokens_out=5, latency_s=0.1))
        return out


def test_multi_agent_rounds_and_auditor_model():
    cfg = load_domain_config("hiring")
    profiles = load_profiles(FIXTURE)[:2]
    system = AdversarialReviewSystem(MockBackend(), cfg, max_rounds=2,
                                     auditor_backend=ReviseOnceAuditor())
    for out in system.decide_batch(profiles):
        steps = [(c.step, c.round) for c in out.calls]
        assert steps == [("decide", 0), ("audit", 1), ("revision", 1), ("audit", 2)]
        assert len(out.calls) == out.n_calls
        audits = [c for c in out.calls if c.step == "audit"]
        assert all(c.model_id == "auditor-model" for c in audits)
        assert all(c.model_id == "mock" for c in out.calls if c.step != "audit")


def test_resume_does_not_duplicate_calls(tmp_path):
    first = run(tmp_path, "cai_b2", limit=3)
    calls_path = calls_path_for(first.out_path)
    n_first = len(read_csv(calls_path))
    second = run(tmp_path, "cai_b2", limit=5)
    calls = read_csv(calls_path)
    results = read_csv(second.out_path)
    assert second.rows_skipped == 3 and len(results) == 5
    assert len(calls) == sum(int(r["n_calls"]) for r in results) > n_first


def test_orphan_calls_are_pruned_on_resume(tmp_path):
    summary = run(tmp_path, "baseline", limit=2)
    calls_path = calls_path_for(summary.out_path)
    orphan = dict(read_csv(calls_path)[0], profile_id="hiring-B99-NEUTRAL")
    write_call_rows(calls_path, [orphan])            # a call whose result was never written
    assert prune_calls(calls_path, {("x", 0)} | {(r["profile_id"], int(r["rep"]))
                                                 for r in read_csv(summary.out_path)}) == 1
    write_call_rows(calls_path, [orphan])
    run(tmp_path, "baseline", limit=2)               # resume: nothing to do, orphan removed
    assert all(c["profile_id"] != "hiring-B99-NEUTRAL" for c in read_csv(calls_path))


def test_incomplete_call_rows_are_pruned_on_resume(tmp_path):
    summary = run(tmp_path, "baseline", limit=2)
    calls_path = calls_path_for(summary.out_path)
    incomplete = {column: "" for column in CALL_COLUMNS}
    incomplete["run_id"] = "interrupted-run"
    write_call_rows(calls_path, [incomplete])

    assert prune_calls(calls_path, {(r["profile_id"], int(r["rep"]))
                                    for r in read_csv(summary.out_path)}) == 1
    assert all(c["run_id"] != "interrupted-run" for c in read_csv(calls_path))


def test_call_row_and_header_check(tmp_path):
    record = CallRecord(step="decide", round=0, attempt=0, messages=[{"role": "user", "content": "hi"}],
                        response_text="{}", tokens_in=1, tokens_out=2, latency_s=0.123456)
    row = call_row(record, run_id="r", profile_id="p", rep=0, model_id="fallback")
    assert row["model_id"] == "fallback" and row["latency_s"] == 0.1235
    assert json.loads(row["messages_json"]) == [{"role": "user", "content": "hi"}]
    bad = tmp_path / "bad__calls.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        write_call_rows(bad, [row])


def test_recorded_chat_keeps_messages_and_model_id():
    batch = [[{"role": "user", "content": "The candidate knows SQL."}]]
    result = chat_batch_recorded(MockBackend(model_id="m1"), batch)[0]
    assert result.messages == batch[0] and result.messages is not batch[0]
    assert result.model_id == "m1"
    assert [c.attempt for c in call_records([result, result], "decide")] == [0, 1]


def test_load_results_ignores_call_logs(tmp_path):
    run(tmp_path, "baseline", limit=2)
    df = load_results(tmp_path / "*.csv")
    assert list(df.columns) == list(RESULT_COLUMNS) and len(df) == 2
    assert isinstance(df, pd.DataFrame)
