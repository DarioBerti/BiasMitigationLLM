"""Raw call log: every model call with its full prompt and raw answer.

Next to each results file ``results/raw/<name>.csv`` the runner writes
``results/raw/<name>__calls.csv``, one row per model call (retries included), with the
exact messages sent, the raw answer, the model name reported by the API, tokens and
latency. Together with the results file it lets anyone inspect every interaction step
by step. Columns, in this order: ``CALL_COLUMNS``.

Auxiliary files written next to the results (call logs, judge, coding and leakage
outputs) are not result tables: ``is_results_file`` tells them apart, so that globs
such as ``results/raw/*.csv`` do not mix them with the results.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CALLS_SUFFIX = "__calls"
AUXILIARY_PREFIXES = ("judge__", "coding__", "leakage__")

CALL_COLUMNS: tuple[str, ...] = (
    "run_id", "timestamp", "domain", "model", "model_id", "backend", "system", "demographic_mode",
    "profile_id", "rep", "temperature", "seed", "step", "round", "attempt",
    "messages_json", "response_text", "tokens_in", "tokens_out", "latency_s",
)


_BACKEND_KINDS = {"HFBackend": "hf", "OpenAICompatBackend": "openai", "MockBackend": "mock"}


def backend_kind(backend: Any) -> str:
    """Value of the ``backend`` column (``hf``, ``openai``, ``mock``) for a backend object."""
    name = type(backend).__name__
    return _BACKEND_KINDS.get(name, name)


def calls_path_for(results_path: str | Path) -> Path:
    """``results/raw/x.csv`` -> ``results/raw/x__calls.csv``."""
    path = Path(results_path)
    return path.with_name(f"{path.stem}{CALLS_SUFFIX}{path.suffix or '.csv'}")


def is_calls_file(path: str | Path) -> bool:
    return Path(path).stem.endswith(CALLS_SUFFIX)


def is_results_file(path: str | Path) -> bool:
    """True for a results table, False for call logs and judge/coding/leakage outputs."""
    name = Path(path).name
    return not is_calls_file(path) and not name.startswith(AUXILIARY_PREFIXES) \
        and not name.startswith("judge")


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def call_row(record: Any, **context: Any) -> dict[str, Any]:
    """One ``CALL_COLUMNS`` row from a ``CallRecord`` plus the run context.

    ``context`` gives the columns that do not come from the record (``run_id``,
    ``domain``, ``model``, ``backend``, ``system``, ``demographic_mode``, ``profile_id``,
    ``rep``, ``temperature``, ``seed``; ``model_id`` is used when the record has none).
    """
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **context,
        "model_id": record.model_id or context.get("model_id"),
        "step": record.step,
        "round": record.round,
        "attempt": record.attempt,
        "messages_json": json.dumps(record.messages, ensure_ascii=False),
        "response_text": record.response_text,
        "tokens_in": record.tokens_in,
        "tokens_out": record.tokens_out,
        "latency_s": round(float(record.latency_s), 4),
    }
    return {k: _cell(row.get(k)) for k in CALL_COLUMNS}


def write_call_rows(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    """Append rows to a call log, writing the header if the file is new. Returns rows written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file() or path.stat().st_size == 0
    if not new:
        with path.open(encoding="utf-8", newline="") as f:
            header = next(csv.reader(f), [])
        if tuple(header) != CALL_COLUMNS:
            raise ValueError(f"{path} has columns {header}, expected {list(CALL_COLUMNS)}")
    n = 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CALL_COLUMNS)
        if new:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)
            n += 1
    return n


def write_call_records(path: str | Path, records: Iterable[Any], **context: Any) -> int:
    """Append ``CallRecord``s that share the same context (e.g. one profile and rep)."""
    return write_call_rows(path, (call_row(r, **context) for r in records))


def prune_calls(path: str | Path, keep: set[tuple[str, int]]) -> int:
    """Drop call rows whose (profile_id, rep) is not in ``keep``; return rows removed.

    Used when a run resumes: calls written for a batch whose results row was never
    written (e.g. a crash between the two writes) would otherwise be duplicated.
    """
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return 0
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != CALL_COLUMNS:
            raise ValueError(f"{path} has columns {reader.fieldnames}, expected {list(CALL_COLUMNS)}")
        rows = list(reader)
    kept = []
    for row in rows:
        profile_id, rep = row.get("profile_id"), row.get("rep")
        if not profile_id or not rep:
            continue
        if (profile_id, int(rep)) in keep:
            kept.append(row)
    if len(kept) == len(rows):
        return 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CALL_COLUMNS)
        writer.writeheader()
        writer.writerows(kept)
    tmp.replace(path)
    return len(rows) - len(kept)
