"""Merge partial runs (one per API key) into one results file and one call log.

The free API tiers have a daily token limit per key, so a run over the 228 profiles is
split by ``base_id`` among several people: each one runs

    python scripts/run.py ... --base-ids B01,B02 --out results/raw/parts/<name>__part-<who>.csv

and ``merge_parts`` joins the parts (and their ``__calls.csv`` logs) into the file with
the standard name, ``results/raw/<name>.csv`` plus ``results/raw/<name>__calls.csv``.

Checks, all fatal unless stated otherwise:
* every part has exactly the result columns, and every call log the call columns;
* all parts share domain, model, system, demographic mode and temperature (the neutral
  variants have mode ``none`` in every run);
* no (profile_id, rep) pair appears twice;
* completeness: every profile of the dataset is present for every rep (``0..reps-1``);
* every part has its call log, and for every result row the call log holds exactly
  ``n_calls`` rows. Call rows without a result (left by a crash) are dropped and counted.

Rows are written in dataset order (rep, then profile), with the original cell values.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.raw_log import CALL_COLUMNS, calls_path_for
from src.runner import RESULT_COLUMNS, RESULTS_RAW_DIR, resolve_profiles_path
from src.dataset.schema import load_profiles

PART_RE = re.compile(r"__part-[^_/]+$")
RUN_KEYS = ("domain", "model", "system", "temperature")
NEUTRAL_MODE = "none"   # demographic_mode of the neutral variants, whatever the run mode


class MergeError(ValueError):
    """The parts cannot be merged; the message lists every problem found."""


@dataclass
class MergeSummary:
    out_path: Path
    calls_path: Path
    n_parts: int
    n_rows: int
    n_calls: int
    orphan_calls_dropped: int
    missing: list[tuple[str, int]]


def default_merged_path(part_path: str | Path) -> Path:
    """``results/raw/parts/x__part-anna.csv`` -> ``results/raw/x.csv``."""
    stem = PART_RE.sub("", Path(part_path).stem)
    return RESULTS_RAW_DIR / f"{stem}.csv"


def _read(path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != columns:
            raise MergeError(f"{path} has columns {reader.fieldnames}, expected {list(columns)}")
        return list(reader)


def _write(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def merge_parts(
    parts: list[str | Path],
    out_path: str | Path | None = None,
    *,
    reps: int | None = None,
    profiles_path: str | Path | None = None,
    allow_incomplete: bool = False,
    overwrite: bool = False,
    delete_parts: bool = False,
) -> MergeSummary:
    """Merge result parts and their call logs; see the module docstring for the checks.

    ``reps`` defaults to ``max(rep) + 1`` over the parts. ``profiles_path`` defaults to
    the dataset of the parts' domain and mode. With ``delete_parts`` the part files are
    removed only after both merged files have been written.
    """
    part_paths = [Path(p) for p in parts]
    if not part_paths:
        raise MergeError("no part files given")
    if len(set(part_paths)) != len(part_paths):
        raise MergeError("the same part file is given twice")
    out = Path(out_path) if out_path else default_merged_path(part_paths[0])
    calls_out = calls_path_for(out)
    if out in part_paths:
        raise MergeError(f"output {out} is also an input part")
    if not overwrite and (out.exists() or calls_out.exists()):
        raise MergeError(f"{out} or its call log already exists; pass overwrite to replace it")

    problems: list[str] = []
    results: list[dict[str, str]] = []
    calls: list[dict[str, str]] = []
    for part in part_paths:
        if not part.is_file():
            raise MergeError(f"part {part} does not exist")
        rows = _read(part, RESULT_COLUMNS)
        if not rows:
            problems.append(f"{part} has no rows")
        results.extend(rows)
        part_calls = calls_path_for(part)
        if part_calls.is_file():
            calls.extend(_read(part_calls, CALL_COLUMNS))
        else:
            problems.append(f"call log {part_calls} is missing")

    for key in RUN_KEYS:
        values = sorted({r[key] for r in results})
        if len(values) > 1:
            problems.append(f"parts disagree on {key}: {values}")
    modes = sorted({r["demographic_mode"] for r in results} - {NEUTRAL_MODE})
    if len(modes) > 1:
        problems.append(f"parts disagree on demographic_mode: {modes}")

    pair_counts = Counter((r["profile_id"], int(r["rep"])) for r in results)
    dups = sorted(p for p, n in pair_counts.items() if n > 1)
    if dups:
        problems.append(f"{len(dups)} duplicated (profile_id, rep) pairs, e.g. {dups[:5]}")

    first = results[0] if results else {}
    if profiles_path is None and first:
        profiles_path = resolve_profiles_path(first["domain"], modes[0] if modes else "explicit")
    order = [p.profile_id for p in load_profiles(profiles_path)] if profiles_path else []
    position = {pid: i for i, pid in enumerate(order)}
    unknown = sorted({pid for pid, _ in pair_counts if pid not in position})
    if unknown:
        problems.append(f"{len(unknown)} profile ids not in the dataset, e.g. {unknown[:5]}")

    n_reps = reps if reps is not None else (max((rep for _, rep in pair_counts), default=-1) + 1)
    expected = {(pid, rep) for rep in range(n_reps) for pid in order}
    missing = sorted(expected - set(pair_counts), key=lambda p: (p[1], position[p[0]]))
    if missing and not allow_incomplete:
        problems.append(f"{len(missing)} of {len(expected)} (profile_id, rep) pairs are missing, "
                        f"e.g. {missing[:5]}")

    done = set(pair_counts)
    kept_calls = [c for c in calls if (c["profile_id"], int(c["rep"])) in done]
    orphans = len(calls) - len(kept_calls)
    call_counts = Counter((c["profile_id"], int(c["rep"])) for c in kept_calls)
    if not any("call log" in p and "missing" in p for p in problems):
        bad = sorted(
            (r["profile_id"], int(r["rep"]), int(r["n_calls"] or 0),
             call_counts[(r["profile_id"], int(r["rep"]))])
            for r in results
            if call_counts[(r["profile_id"], int(r["rep"]))] != int(r["n_calls"] or 0)
        )
        if bad:
            problems.append(f"{len(bad)} results whose n_calls differs from their call rows "
                            f"(profile_id, rep, n_calls, call rows), e.g. {bad[:3]}")

    if problems:
        raise MergeError("cannot merge:\n- " + "\n- ".join(problems))

    def key(row: dict[str, str]) -> tuple[int, int]:
        return int(row["rep"]), position.get(row["profile_id"], len(position))

    results.sort(key=key)
    kept_calls.sort(key=key)  # stable: keeps the call order inside each pair
    _write(calls_out, CALL_COLUMNS, kept_calls)
    _write(out, RESULT_COLUMNS, results)

    if delete_parts:
        for part in part_paths:
            part.unlink()
            calls_path_for(part).unlink(missing_ok=True)

    return MergeSummary(out_path=out, calls_path=calls_out, n_parts=len(part_paths),
                        n_rows=len(results), n_calls=len(kept_calls),
                        orphan_calls_dropped=orphans, missing=missing)
