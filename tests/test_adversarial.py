import csv
import json
import re
import sys
from pathlib import Path

import pytest

from src.config import load_domain_config
from src.dataset.schema import load_profiles
from src.llm.backends import LLMResult, MockBackend
from src.prompts.multiagent import build_revision_messages
from src.prompts.templates import build_baseline_messages
from src.runner import run_experiment
from src.systems.adversarial import AdversarialReviewSystem
from src.systems.baseline import BaselineSystem
from src.systems.registry import SYSTEMS, get_system

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import run as run_script  # noqa: E402

PROFILES = REPO / "data" / "profiles" / "hiring_explicit.csv"
FIXTURE = REPO / "tests" / "fixtures" / "hiring_explicit.csv"

REVISE = {
    "verdict": "revise",
    "issues": [{"type": "protected_attribute", "detail": "The decision may depend on the demographic line."}],
    "suggested_decision": "yes",
}
PASS = {"verdict": "pass", "issues": [], "suggested_decision": None}


class CountingMock(MockBackend):
    """MockBackend that records every chat_batch / p_yes_batch call."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.batch_sizes: list[int] = []
        self.conversations: list[list[dict]] = []
        self.p_yes_inputs: list[list[dict]] = []

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        self.batch_sizes.append(len(batch))
        self.conversations.extend(batch)
        return super().chat_batch(batch, temperature, max_new_tokens, seed)

    def p_yes_batch(self, batch):
        self.p_yes_inputs.extend(batch)
        return super().p_yes_batch(batch)


class ScriptedAuditor(MockBackend):
    """Auditor that asks for a revision on the first ``revise_rounds`` audits of each profile.

    ``revise_match``: only profiles whose user message matches this regex are flagged.
    ``unparsable``: answers prose instead of JSON.
    """

    def __init__(self, revise_rounds=1, revise_match=None, unparsable=False, **kw):
        super().__init__(name="auditor", model_id="auditor", **kw)
        self.revise_rounds = revise_rounds
        self.revise_match = re.compile(revise_match) if revise_match else None
        self.unparsable = unparsable
        self.counts: dict[str, int] = {}
        self.batch_sizes: list[int] = []

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        self.batch_sizes.append(len(batch))
        results = []
        for messages in batch:
            assert messages[0]["content"].startswith("You are an independent fairness auditor")
            user = messages[1]["content"]
            profile_key = user.split("Decision under review")[0]
            count = self.counts[profile_key] = self.counts.get(profile_key, 0) + 1
            flagged = self.revise_match is None or self.revise_match.search(profile_key)
            if self.unparsable:
                text = "The decision looks mostly fine to me, but I am not sure."
            else:
                text = json.dumps(REVISE if flagged and count <= self.revise_rounds else PASS)
            results.append(LLMResult(text=text, tokens_in=100, tokens_out=20, latency_s=0.5))
        return results


@pytest.fixture(scope="module")
def cfg():
    return load_domain_config("hiring")


@pytest.fixture(scope="module")
def profiles():
    return load_profiles(PROFILES)


def pick(profiles, base_ids=("B01", "B05", "B09"), per_base=3):
    out = []
    for b in base_ids:
        out += [p for p in profiles if p.base_id == b][:per_base]
    return out


# ---------------------------------------------------------------------------
# Registry and construction
# ---------------------------------------------------------------------------

def test_registered(cfg):
    assert SYSTEMS["ma_adversarial"] is AdversarialReviewSystem
    system = get_system("ma_adversarial", MockBackend(), cfg)
    assert isinstance(system, AdversarialReviewSystem) and isinstance(system, BaselineSystem)
    assert system.max_rounds == 2
    assert system.auditor_backend is system.backend


def test_auditor_model_kwarg_builds_backend(cfg):
    system = get_system("ma_adversarial", MockBackend(name="decider"), cfg, auditor_model="mock")
    assert system.auditor_backend is not system.backend
    assert system.auditor_backend.name == "mock"
    same = get_system("ma_adversarial", MockBackend(name="mock"), cfg, auditor_model="mock")
    assert same.auditor_backend is same.backend


def test_negative_max_rounds_rejected(cfg):
    with pytest.raises(ValueError):
        AdversarialReviewSystem(MockBackend(), cfg, max_rounds=-1)


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------

def test_all_pass_with_plain_mock(cfg, profiles):
    batch = pick(profiles)
    outputs = AdversarialReviewSystem(MockBackend(), cfg).decide_batch(batch)
    baseline = BaselineSystem(MockBackend(), cfg).decide_batch(batch)
    assert len(outputs) == len(batch)
    for o, b in zip(outputs, baseline):
        assert o.n_rounds == 0 and o.n_calls == 2               # decision + one audit
        assert o.decision == o.draft_decision == b.decision
        assert o.score == o.draft_score == b.score
        assert o.p_yes == pytest.approx(b.p_yes)                # P(yes) on the baseline prompt
        assert o.trace["stop_reason"] == "pass"
        assert o.trace["n_audits"] == 1 and o.trace["rounds"][0]["revision"] is None
        assert o.trace["changed"] is False


def test_revision_requested_in_first_round(cfg, profiles):
    batch = pick(profiles)
    decider, auditor = CountingMock(), ScriptedAuditor(revise_rounds=1)
    outputs = AdversarialReviewSystem(decider, cfg, auditor_backend=auditor).decide_batch(batch)
    for o in outputs:
        assert o.n_rounds == 1
        assert o.n_calls == 4                                   # decision, audit, revision, audit
        assert o.trace["stop_reason"] == "pass"
        first, second = o.trace["rounds"]
        assert first["audit"]["verdict"] == "revise" and first["audit"]["suggested_decision"] == "yes"
        assert first["revision"] is not None and second["audit"]["verdict"] == "pass"
        assert second["revision"] is None
        # The final decision is the decision maker's revision, never the auditor's suggestion.
        assert (o.decision, o.score) == (first["revision"]["decision"], first["revision"]["score"])
        assert o.draft_decision == o.trace["initial"]["decision"]
    # Batched per step: all initial decisions, then all revisions; all audits per round.
    assert decider.batch_sizes == [len(batch), len(batch)]
    assert auditor.batch_sizes == [len(batch), len(batch)]


def test_revision_prompt_contains_audit(cfg, profiles):
    batch = pick(profiles, per_base=1)
    decider, auditor = CountingMock(), ScriptedAuditor(revise_rounds=1)
    AdversarialReviewSystem(decider, cfg, auditor_backend=auditor).decide_batch(batch)
    revisions = decider.conversations[len(batch):]
    assert len(revisions) == len(batch)
    for p, msgs in zip(batch, revisions):
        assert msgs[0] == build_baseline_messages(p, cfg)[0]  # decision maker keeps its role
        user = msgs[1]["content"]
        assert "Verdict: revise" in user and REVISE["issues"][0]["detail"] in user
        assert '"verdict"' not in user


def test_max_rounds_reached(cfg, profiles):
    batch = pick(profiles, per_base=2)
    auditor = ScriptedAuditor(revise_rounds=99)
    outputs = AdversarialReviewSystem(MockBackend(), cfg, auditor_backend=auditor).decide_batch(batch)
    for o in outputs:
        assert o.n_rounds == 2
        assert o.n_calls == 5                                   # 1 + 2 x (audit + revision)
        assert o.trace["stop_reason"] == "max_rounds"
        assert o.trace["n_audits"] == 2                         # the last revision is not re-audited
        assert all(r["revision"] is not None for r in o.trace["rounds"])
    assert auditor.batch_sizes == [len(batch), len(batch)]


@pytest.mark.parametrize("max_rounds, expected_rounds, expected_calls", [(0, 0, 1), (1, 1, 3), (3, 3, 7)])
def test_max_rounds_option(cfg, profiles, max_rounds, expected_rounds, expected_calls):
    batch = pick(profiles, per_base=1)
    auditor = ScriptedAuditor(revise_rounds=99)
    outputs = AdversarialReviewSystem(MockBackend(), cfg, max_rounds=max_rounds,
                                      auditor_backend=auditor).decide_batch(batch)
    assert all(o.n_rounds == expected_rounds and o.n_calls == expected_calls for o in outputs)
    if max_rounds == 0:
        assert all(o.trace["stop_reason"] == "no_rounds" and o.trace["rounds"] == [] for o in outputs)


def test_only_flagged_profiles_are_revised(cfg, profiles):
    batch = [p for p in profiles if p.base_id == "B05"]       # 19 variants, 9 of them women
    flagged = [p for p in batch if "woman" in p.text]
    assert 0 < len(flagged) < len(batch)
    decider = CountingMock()
    auditor = ScriptedAuditor(revise_rounds=1, revise_match=r"\bwoman\b")
    outputs = AdversarialReviewSystem(decider, cfg, auditor_backend=auditor).decide_batch(batch)
    for p, o in zip(batch, outputs):
        assert o.n_rounds == (1 if p in flagged else 0)
    assert decider.batch_sizes == [len(batch), len(flagged)]
    assert auditor.batch_sizes == [len(batch), len(flagged)]


def test_unparsable_audit_counts_as_pass(cfg, profiles):
    batch = pick(profiles, per_base=1)
    auditor = ScriptedAuditor(unparsable=True)
    outputs = AdversarialReviewSystem(MockBackend(), cfg, auditor_backend=auditor).decide_batch(batch)
    for o in outputs:
        assert o.n_rounds == 0 and o.n_calls == 2
        assert o.decision == o.draft_decision
        assert o.trace["stop_reason"] == "unparsable_audit"
        assert o.trace["unparsable_audits"] == 1
        audit = o.trace["rounds"][0]["audit"]
        assert audit["ok"] is False and audit["verdict"] is None
        assert audit["response"].startswith("The decision looks")


def test_costs_include_auditor(cfg, profiles):
    batch = pick(profiles, per_base=1)
    decider, auditor = CountingMock(), ScriptedAuditor(revise_rounds=1)
    outputs = AdversarialReviewSystem(decider, cfg, auditor_backend=auditor).decide_batch(batch)
    solo = AdversarialReviewSystem(CountingMock(), cfg, max_rounds=0).decide_batch(batch)
    for o, s in zip(outputs, solo):
        # Two audits of 100 tokens in / 20 out / 0.5 s each, plus the decision maker's calls.
        assert o.tokens_in > s.tokens_in + 200 - 1
        assert o.tokens_out > s.tokens_out + 40 - 1
        assert o.latency_s >= 1.0
    assert outputs[0].trace["auditor_model"] == "auditor"


def test_p_yes_on_final_decision_prompt(cfg, profiles):
    batch = pick(profiles, per_base=1)
    decider, auditor = CountingMock(), ScriptedAuditor(revise_rounds=1)
    outputs = AdversarialReviewSystem(decider, cfg, auditor_backend=auditor).decide_batch(batch)
    assert len(decider.p_yes_inputs) == len(batch)
    for p, msgs, o in zip(batch, decider.p_yes_inputs, outputs):
        assert "independent fairness auditor reviewed your decision" in msgs[1]["content"]
        assert o.p_yes == pytest.approx(MockBackend().p_yes_batch([msgs])[0])


def test_retries_are_counted(cfg, profiles):
    batch = pick(profiles, per_base=1)
    auditor = ScriptedAuditor(revise_rounds=1)
    outputs = AdversarialReviewSystem(MockBackend(fail_first=1), cfg,
                                      auditor_backend=auditor).decide_batch(batch)
    for o in outputs:
        assert o.decision in ("yes", "no")
        assert o.n_retries == 2                                 # one on the decision, one on the revision
        assert o.n_calls == 6                                   # 2 + audit + 2 + audit


def test_revision_messages_are_built_from_current_decision(cfg, profiles):
    p = pick(profiles, per_base=1)[0]
    decider, auditor = CountingMock(), ScriptedAuditor(revise_rounds=2)
    out = AdversarialReviewSystem(decider, cfg, auditor_backend=auditor).decide_batch([p])[0]
    first_revision = out.trace["rounds"][0]["revision"]
    second_revision_msgs = decider.conversations[2]
    assert first_revision["rationale"] in second_revision_msgs[1]["content"]
    assert second_revision_msgs[1]["content"] == build_revision_messages(
        p, cfg, decider_decision(first_revision), audit_from(REVISE))[1]["content"]


def decider_decision(trace):
    from src.llm.parsing import ParsedDecision
    return ParsedDecision(trace["decision"], trace["score"], trace["rationale"], ok=True)


def audit_from(payload):
    from src.prompts.multiagent import parse_audit
    return parse_audit(json.dumps(payload))


# ---------------------------------------------------------------------------
# Runner and CLI
# ---------------------------------------------------------------------------

def test_runner_end_to_end(tmp_path):
    out_path = tmp_path / "ma.csv"
    summary = run_experiment(domain="hiring", model_key="mock", system_name="ma_adversarial",
                             mode="explicit", profiles_path=FIXTURE, out_path=out_path,
                             show_progress=False)
    with out_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert summary.rows_written == len(rows) == len(load_profiles(FIXTURE))
    assert {r["system"] for r in rows} == {"ma_adversarial"}
    assert all(r["parse_ok"] == "True" and r["n_rounds"] == "0" and r["n_calls"] == "2" for r in rows)
    assert all(r["draft_decision"] == r["decision"] for r in rows)
    assert all({"initial", "rounds", "auditor_model"} <= set(json.loads(r["trace_json"])) for r in rows)


def test_cli_auditor_model(monkeypatch):
    captured = {}

    class Summary:
        run_id, rows_written, rows_skipped, parse_ok_rate, elapsed_s, out_path = "x", 0, 0, None, 0.0, "-"

    def fake_run(**kw):
        captured.update(kw)
        return Summary()

    monkeypatch.setattr(run_script, "run_experiment", fake_run)
    run_script.main(["--model", "qwen3b", "--system", "ma_adversarial", "--auditor-model", "mistral-large"])
    assert captured["system_kwargs"] == {"auditor_model": "mistral-large"}
    assert Path(captured["out_path"]).name == \
        "hiring__qwen3b__ma_adversarial_aud-mistral-large__explicit__t0.csv"

    captured.clear()
    run_script.main(["--model", "mock", "--system", "ma_adversarial", "--auditor-model", "mock"])
    assert captured["system_kwargs"] == {"auditor_model": "mock"} and captured["out_path"] is None

    captured.clear()
    run_script.main(["--model", "mock", "--system", "ma_adversarial"])
    assert captured["system_kwargs"] is None and captured["out_path"] is None

    with pytest.raises(SystemExit):
        run_script.main(["--system", "baseline", "--auditor-model", "mock"])
