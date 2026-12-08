"""Build the counterfactual profile dataset of a domain.

Example:
    python scripts/build_dataset.py --domain hiring
    -> data/profiles/hiring_explicit.csv
    python scripts/build_dataset.py --domain hiring --mode implicit
    -> data/profiles/hiring_implicit.csv (names instead of gender/ethnicity)
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.counterfactual import MODES, build_dataset  # noqa: E402
from src.dataset.schema import load_profiles  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain", required=True, help="domain name (configs/<domain>.yaml)")
    parser.add_argument("--mode", default="explicit", choices=list(MODES), help="demographic mode")
    parser.add_argument("--out", type=Path, default=None, help="output CSV (default: data/profiles/<domain>_<mode>.csv)")
    args = parser.parse_args(argv)

    path = build_dataset(args.domain, args.mode, args.out)
    profiles = load_profiles(path)
    levels = Counter(p.level for p in profiles)
    n_neutral = sum(p.is_neutral for p in profiles)
    print(f"Wrote {len(profiles)} profiles to {path}")
    print(f"  base profiles: {len({p.base_id for p in profiles})}, neutral variants: {n_neutral}")
    print("  per level: " + ", ".join(f"{k}={v}" for k, v in levels.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
