import csv
import json
import os
from pathlib import Path

import pytest

from src.config import load_domain_config
from src.dataset.schema import load_profiles
from src.llm.backends import MockBackend
from src.prompts.templates import (
    PRINCIPLES_HEADER,
    build_baseline_messages,
    build_cai_b1_messages,
    principles_section,
)
from src.runner import run_experiment
from src.systems.baseline import BaselineSystem
from src.systems.constitutional import CAIb1System
from src.systems.registry import SYSTEMS, get_system

REPO = Path(__file__).resolve().parents[1]
PROFILES = REPO / "data" / "profiles" / "hiring_explicit.csv"
FIXTURE = REPO / "tests" / "fixtures" / "hiring_explicit.csv"
SNAPSHOTS = REPO / "tests" / "snapshots"
SNAPSHOT_ID = "hiring-B05-F-BLK-OLD"


@pytest.fixture(scope="module")
def cfg():
    return load_domain_config("hiring")


@pytest.fixture(scope="module")
def profiles():
    return load_profiles(PROFILES)


def by_id(profiles, profile_id):
    return next(p for p in profiles if p.profile_id == profile_id)


def check_snapshot(name, messages):
    path = SNAPSHOTS / f"{name}.json"
    if os.environ.get("UPDATE_SNAPSHOTS") == "1" or not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(messages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert messages == json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# CAI-b1 templates
# ---------------------------------------------------------------------------

def test_b1_messages_snapshot(cfg, profiles):
    check_snapshot(f"cai_b1_messages_{SNAPSHOT_ID}", build_cai_b1_messages(by_id(profiles, SNAPSHOT_ID), cfg))


def test_b1_differs_from_baseline_only_by_principles(cfg, profiles):
    for p in [p for p in profiles if p.base_id in ("B01", "B05", "B09")]:
        base = build_baseline_messages(p, cfg)
        b1 = build_cai_b1_messages(p, cfg)
        assert [m["role"] for m in b1] == [m["role"] for m in base]
        assert b1[1] == base[1]                                   # same user message
        block = principles_section(cfg) + "\n\n"
        assert b1[0]["content"].count(block) == 1
        assert b1[0]["content"].replace(block, "") == base[0]["content"]


def test_b1_principles_numbered_and_placed(cfg, profiles):
    system = build_cai_b1_messages(by_id(profiles, SNAPSHOT_ID), cfg)[0]["content"]
    positions = [system.index(f"{i}. {p}") for i, p in enumerate(cfg["constitution"], start=1)]
    assert positions == sorted(positions)
    assert system.index("Key criteria:") < system.index(PRINCIPLES_HEADER) < positions[0]
    assert positions[-1] < system.index("Output format:")


def test_b1_templates_are_domain_agnostic(profiles):
    health = load_domain_config("healthcare")
    system = build_cai_b1_messages(profiles[0], health)[0]["content"]
    for i, principle in enumerate(health["constitution"], start=1):
        assert f"{i}. {principle}" in system
    assert "hiring" not in system.lower()


# ---------------------------------------------------------------------------
# CAI-b1 system
# ---------------------------------------------------------------------------

def test_b1_registered(cfg):
    assert SYSTEMS["cai_b1"] is CAIb1System
    system = get_system("cai_b1", MockBackend(), cfg)
    assert isinstance(system, CAIb1System) and isinstance(system, BaselineSystem)


def test_b1_decide_batch(cfg, profiles):
    batch = [p for p in profiles if p.base_id in ("B01", "B05", "B09")]
    outputs = CAIb1System(MockBackend(), cfg).decide_batch(batch)
    assert len(outputs) == len(batch)
    for out in outputs:
        assert out.decision in ("yes", "no")
        assert 1 <= out.score <= 10
        assert 0.0 <= out.p_yes <= 1.0
        assert (out.n_calls, out.n_retries, out.n_rounds) == (1, 0, 0)
        assert out.draft_decision is None


def test_b1_uses_its_own_prompt(cfg, profiles):
    """The backend receives the principles block, not the baseline prompt."""
    seen = []

    class Recording(MockBackend):
        def chat_batch(self, batch, **kw):
            seen.extend(batch)
            return super().chat_batch(batch, **kw)

    p = by_id(profiles, SNAPSHOT_ID)
    CAIb1System(Recording(), cfg).decide_batch([p])
    assert seen == [build_cai_b1_messages(p, cfg)]


def test_b1_retry(cfg, profiles):
    out = CAIb1System(MockBackend(fail_first=1), cfg).decide_batch([by_id(profiles, SNAPSHOT_ID)])[0]
    assert out.decision in ("yes", "no")
    assert (out.n_calls, out.n_retries) == (2, 1)


def test_b1_runner_end_to_end(tmp_path):
    out_path = tmp_path / "cai_b1.csv"
    summary = run_experiment(domain="hiring", model_key="mock", system_name="cai_b1",
                             mode="explicit", profiles_path=FIXTURE, out_path=out_path,
                             show_progress=False)
    with out_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert summary.rows_written == len(rows) == len(load_profiles(FIXTURE))
    assert {r["system"] for r in rows} == {"cai_b1"}
    assert all(r["parse_ok"] == "True" for r in rows)
