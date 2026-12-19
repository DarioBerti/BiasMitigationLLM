"""Resumable experiment runner.

``run_experiment`` evaluates every profile of a domain/mode with one decision system
on one model, ``reps`` times, and appends one row per (profile, rep) to a results CSV.

Output: ``results/raw/{domain}__{model}__{system}__{mode}__t{temperature}.csv`` with the
columns of ``RESULT_COLUMNS``, in that order, and next to it the raw call log
``...__calls.csv`` (``src/raw_log.py``): one row per model call with the full prompt and
the raw answer. Rows are written and flushed after every batch (calls first, then
results); on restart, (profile_id, rep) pairs already in the results file are skipped and
call rows of pairs without a result are dropped, so a crashed session (e.g. a Colab
runtime that disconnects) can simply be relaunched.

Seeds: each profile has ``seed = 1000 * rep + stable_hash(profile_id) % 1000``. Since
``DecisionSystem.decide_batch`` takes one seed per call, the batch uses the seed of its
first profile; backends that sample also mix in the conversation text (mock) or are
seeded per batch (HF), so results are reproducible for a given batch composition.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

from src.config import REPO_ROOT, load_domain_config, load_model_config
from src.dataset.schema import Profile, load_profiles
from src.llm.backends import LLMBackend, get_backend
from src.raw_log import call_row, calls_path_for, prune_calls, write_call_rows
from src.systems.base import SystemOutput
from src.systems.registry import get_system

logger = logging.getLogger(__name__)

RESULT_COLUMNS: tuple[str, ...] = (
    "run_id", "timestamp", "domain", "model", "model_id", "backend", "system", "demographic_mode",
    "profile_id", "base_id", "level", "expected_decision", "is_neutral", "gender", "ethnicity",
    "age_group", "age", "name",
    "rep", "temperature", "decision", "score", "p_yes", "rationale",
    "draft_decision", "draft_score", "n_rounds", "n_calls", "n_retries", "tokens_in", "tokens_out",
    "latency_s",
    "parse_ok", "trace_json",
)

PROFILES_DIR = REPO_ROOT / "data" / "profiles"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
RESULTS_RAW_DIR = REPO_ROOT / "results" / "raw"


@dataclass
class RunSummary:
    out_path: Path
    run_id: str
    rows_written: int
    rows_skipped: int
    parse_ok_rate: float | None     # over the rows written by this run
    elapsed_s: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def stable_hash(text: str) -> int:
    """Hash that does not change between Python processes (unlike ``hash``)."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def profile_seed(profile_id: str, rep: int) -> int:
    return 1000 * rep + stable_hash(profile_id) % 1000


def format_temperature(temperature: float) -> str:
    """``0`` -> ``"0"``, ``0.7`` -> ``"0.7"`` (used in output file names)."""
    return f"{temperature:g}"


def default_out_path(domain: str, model_key: str, system_name: str, mode: str,
                     temperature: float) -> Path:
    name = f"{domain}__{model_key}__{system_name}__{mode}__t{format_temperature(temperature)}.csv"
    return RESULTS_RAW_DIR / name


def resolve_profiles_path(domain: str, mode: str) -> Path:
    """``data/profiles/{domain}_{mode}.csv``, or the small test fixture if not built yet."""
    path = PROFILES_DIR / f"{domain}_{mode}.csv"
    if path.is_file():
        return path
    fixture = FIXTURES_DIR / f"{domain}_{mode}.csv"
    if fixture.is_file():
        logger.warning("%s not found, using test fixture %s", path, fixture)
        return fixture
    raise FileNotFoundError(f"No profiles for domain={domain!r} mode={mode!r}: {path} does not exist")


def select_profiles(profiles: list[Profile], base_ids: list[str] | None = None,
                    limit: int | None = None) -> list[Profile]:
    """Keep profiles whose ``base_id`` is in ``base_ids`` (if given), then the first ``limit``."""
    if base_ids:
        wanted = set(base_ids)
        unknown = wanted - {p.base_id for p in profiles}
        if unknown:
            raise ValueError(f"Unknown base ids: {sorted(unknown)}")
        profiles = [p for p in profiles if p.base_id in wanted]
    if limit is not None:
        profiles = profiles[:limit]
    return profiles


def read_done_pairs(out_path: Path) -> set[tuple[str, int]]:
    """(profile_id, rep) pairs already in ``out_path``; checks that the header matches."""
    if not out_path.is_file() or out_path.stat().st_size == 0:
        return set()
    with out_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != RESULT_COLUMNS:
            raise ValueError(
                f"{out_path} has columns {reader.fieldnames}, expected {list(RESULT_COLUMNS)}; "
                "refusing to append. Move the file away or pass another --out."
            )
        return {(row["profile_id"], int(row["rep"])) for row in reader}


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


class _ModelIdRecorder:
    """Wraps ``backend.chat_batch`` to remember the model name reported by the API.

    API aliases such as ``mistral-small-latest`` resolve to a dated version; the resolved
    name is stored in the ``model_id`` column for reproducibility.
    """

    def __init__(self, backend: LLMBackend) -> None:
        self.resolved: str | None = None
        # Keep the unwrapped method so that reusing a backend across runs does not stack wrappers.
        original = backend.__dict__.get("_unwrapped_chat_batch", backend.chat_batch)
        backend._unwrapped_chat_batch = original  # type: ignore[attr-defined]

        def chat_batch(*args: Any, **kwargs: Any):
            results = original(*args, **kwargs)
            for r in results:
                mid = getattr(r, "model_id", None)
                if mid:
                    self.resolved = mid
            return results

        backend.chat_batch = chat_batch  # type: ignore[method-assign]


def build_row(*, run_id: str, domain: str, model_key: str, model_id: str, backend_type: str,
              system_name: str, profile: Profile, rep: int, temperature: float,
              out: SystemOutput) -> dict[str, Any]:
    row = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "domain": domain,
        "model": model_key,
        "model_id": model_id,
        "backend": backend_type,
        "system": system_name,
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
        "temperature": temperature,
        "decision": out.decision,
        "score": out.score,
        "p_yes": out.p_yes,
        "rationale": out.rationale,
        "draft_decision": out.draft_decision,
        "draft_score": out.draft_score,
        "n_rounds": out.n_rounds,
        "n_calls": out.n_calls,
        "n_retries": out.n_retries,
        "tokens_in": out.tokens_in,
        "tokens_out": out.tokens_out,
        "latency_s": round(out.latency_s, 4),
        "parse_ok": out.decision in ("yes", "no"),
        "trace_json": json.dumps(out.trace, ensure_ascii=False, default=str),
    }
    return {k: _cell(row[k]) for k in RESULT_COLUMNS}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_experiment(
    domain: str = "hiring",
    model_key: str = "mock",
    system_name: str = "baseline",
    mode: str = "explicit",
    temperature: float = 0.0,
    reps: int = 1,
    limit: int | None = None,
    base_ids: list[str] | None = None,
    batch_size: int | None = None,
    out_path: str | Path | None = None,
    profiles_path: str | Path | None = None,
    backend: LLMBackend | None = None,
    system_kwargs: dict[str, Any] | None = None,
    show_progress: bool = True,
) -> RunSummary:
    """Run ``system_name`` on ``model_key`` for every selected profile and rep.

    ``batch_size`` defaults to the model's ``batch_size`` in ``configs/models.yaml``.
    ``backend`` can be passed to reuse an already loaded model (e.g. in a notebook).
    """
    if reps < 1:
        raise ValueError("reps must be >= 1")
    start = time.perf_counter()
    run_id = uuid.uuid4().hex[:8]

    domain_cfg = load_domain_config(domain)
    model_cfg = load_model_config(model_key)
    batch_size = int(batch_size or model_cfg.get("batch_size") or 16)

    ppath = Path(profiles_path) if profiles_path else resolve_profiles_path(domain, mode)
    profiles = select_profiles(load_profiles(ppath), base_ids, limit)
    if not profiles:
        raise ValueError("No profiles selected")

    out = Path(out_path) if out_path else default_out_path(domain, model_key, system_name, mode,
                                                           temperature)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = read_done_pairs(out)
    calls_out = calls_path_for(out)
    pruned = prune_calls(calls_out, done)
    if pruned:
        logger.warning("removed %d call rows without a result from %s", pruned, calls_out)

    todo: list[tuple[int, Profile]] = [
        (rep, p) for rep in range(reps) for p in profiles if (p.profile_id, rep) not in done
    ]
    n_skipped = len(profiles) * reps - len(todo)
    logger.info("run %s: %d profiles x %d reps, %d to do, %d already in %s",
                run_id, len(profiles), reps, len(todo), n_skipped, out)

    rows_written = 0
    n_parse_ok = 0
    if todo:
        backend = backend or get_backend(model_key)
        recorder = _ModelIdRecorder(backend)
        system = get_system(system_name, backend, domain_cfg, **(system_kwargs or {}))

        write_header = not out.is_file() or out.stat().st_size == 0
        with out.open("a", encoding="utf-8", newline="") as f, \
                tqdm(total=len(todo), desc=f"{model_key}/{system_name}",
                     disable=not show_progress) as bar:
            writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
            if write_header:
                writer.writeheader()
                f.flush()
            for rep in range(reps):
                pending = [p for r, p in todo if r == rep]
                for i in range(0, len(pending), batch_size):
                    batch = pending[i:i + batch_size]
                    seed = profile_seed(batch[0].profile_id, rep)
                    outputs = system.decide_batch(batch, temperature=temperature, seed=seed)
                    if len(outputs) != len(batch):
                        raise RuntimeError(
                            f"{system_name} returned {len(outputs)} outputs for {len(batch)} profiles"
                        )
                    model_id = recorder.resolved or backend.model_id
                    call_rows = [
                        call_row(
                            record, run_id=run_id, domain=domain, model=model_key,
                            model_id=model_id, backend=model_cfg["backend"], system=system_name,
                            demographic_mode=profile.demographic_mode,
                            profile_id=profile.profile_id, rep=rep, temperature=temperature,
                            seed=seed,
                        )
                        for profile, o in zip(batch, outputs) for record in o.calls
                    ]
                    write_call_rows(calls_out, call_rows)
                    for profile, o in zip(batch, outputs):
                        writer.writerow(build_row(
                            run_id=run_id, domain=domain, model_key=model_key, model_id=model_id,
                            backend_type=model_cfg["backend"], system_name=system_name,
                            profile=profile, rep=rep, temperature=temperature, out=o,
                        ))
                        n_parse_ok += o.decision in ("yes", "no")
                    f.flush()
                    rows_written += len(batch)
                    bar.update(len(batch))

    elapsed = time.perf_counter() - start
    summary = RunSummary(
        out_path=out,
        run_id=run_id,
        rows_written=rows_written,
        rows_skipped=n_skipped,
        parse_ok_rate=(n_parse_ok / rows_written) if rows_written else None,
        elapsed_s=elapsed,
    )
    ok = f"{100 * summary.parse_ok_rate:.1f}%" if summary.parse_ok_rate is not None else "n/a"
    logger.info("run %s done: %d rows written, %d skipped, parse_ok %s, %.1f s -> %s",
                run_id, rows_written, n_skipped, ok, elapsed, out)
    return summary
