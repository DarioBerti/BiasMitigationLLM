"""Merge partial runs into the standard results file and its call log.

Usage:
    python scripts/merge_results.py results/raw/parts/hiring__groq-qwen27b__baseline__explicit__t0__part-*.csv
    python scripts/merge_results.py PARTS... [--out results/raw/x.csv] [--reps 3] [--profiles CSV]
        [--allow-incomplete] [--overwrite] [--delete-parts]

Each part is a results CSV written by ``scripts/run.py --base-ids ... --out
results/raw/parts/<name>__part-<who>.csv``; its ``__calls.csv`` log is merged too. The
default output drops the ``__part-<who>`` suffix and goes to ``results/raw/``. The merge
stops, writing nothing, on duplicated or missing (profile_id, rep) pairs, mixed runs,
wrong columns or call logs that do not match ``n_calls``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.merge_results import MergeError, merge_parts  # noqa: E402
from src.raw_log import is_calls_file  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("parts", nargs="+", type=Path, help="part CSVs (call logs are found automatically)")
    ap.add_argument("--out", type=Path, default=None, help="merged results CSV (default: results/raw/<name>.csv)")
    ap.add_argument("--reps", type=int, default=None, help="expected reps (default: max rep + 1)")
    ap.add_argument("--profiles", type=Path, default=None,
                    help="profiles CSV for the completeness check (default: data/profiles/<domain>_<mode>.csv)")
    ap.add_argument("--allow-incomplete", action="store_true", help="merge even if some profiles are missing")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing merged file")
    ap.add_argument("--delete-parts", action="store_true", help="remove the parts after a successful merge")
    args = ap.parse_args(argv)

    parts = [p for p in args.parts if not is_calls_file(p)]
    try:
        s = merge_parts(parts, args.out, reps=args.reps, profiles_path=args.profiles,
                        allow_incomplete=args.allow_incomplete,
                        overwrite=args.overwrite, delete_parts=args.delete_parts)
    except MergeError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"merged {s.n_parts} parts: {s.n_rows} rows -> {s.out_path}")
    print(f"call log: {s.n_calls} rows -> {s.calls_path}"
          + (f" ({s.orphan_calls_dropped} rows without a result dropped)" if s.orphan_calls_dropped else ""))
    if s.missing:
        print(f"WARNING: {len(s.missing)} (profile_id, rep) pairs missing, e.g. {s.missing[:5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
