"""Code the reasons given in the rationales of one or more results files.

For each input ``results/raw/<name>.csv`` writes ``results/raw/coding__<name>.csv`` with
one row per (profile_id, rep): one column per reason category from the keyword detector
(``kw_*``) and from the LLM judge (``judge_*``), with 1 = reason in favour, -1 = reason
against, 0 = not mentioned, plus the judge's answer on demographic references. The judge
calls (full prompt, raw answer) go to ``results/raw/coding__<name>__calls.csv``. One call
codes 10 rationales. Resumable: relaunching sends only the rationales not yet judged.

Examples:
    python scripts/code_rationales.py results/raw/hiring__qwen3b__baseline__explicit__t0.csv
    python scripts/code_rationales.py results/raw/hiring__*.csv --keywords-only
    python scripts/code_rationales.py --validate                    # agreement on the gold set
    python scripts/code_rationales.py --validate --keywords-only    # same, without judge calls
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.rationale_coding import (  # noqa: E402
    CODES_GOLD_PATH,
    CODING_PREFIX,
    DEFAULT_BATCH_SIZE,
    agreement_table,
    categories,
    code_file,
    coding_output_path,
    load_codes_gold,
)
from src.config import REPO_ROOT, load_domain_config  # noqa: E402
from src.llm.backends import get_backend  # noqa: E402
from src.raw_log import is_results_file  # noqa: E402

CHECKS_DIR = REPO_ROOT / "results" / "checks"


def load_env() -> None:
    """Load API keys from ``.env`` if python-dotenv is available."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(REPO_ROOT / ".env")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", type=Path, help="results CSV files (results/raw/...)")
    ap.add_argument("--domain", default="hiring", help="domain config with rationale_categories (default: hiring)")
    ap.add_argument("--judge", default="groq-gptoss120b", help="judge model key in configs/models.yaml")
    ap.add_argument("--keywords-only", action="store_true", help="skip the LLM judge")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="rationales per judge call (default: 10)")
    ap.add_argument("--limit", type=int, default=None, help="send at most N new distinct rationales per file")
    ap.add_argument("--out-dir", type=Path, default=None, help="output folder (default: next to each input)")
    ap.add_argument("--validate", action="store_true", help="code the gold set and print the agreement")
    ap.add_argument("--gold", type=Path, default=CODES_GOLD_PATH, help="hand-coded rationales CSV")
    args = ap.parse_args(argv)
    if args.batch_size < 1:
        ap.error("--batch-size must be at least 1")
    return args


def _print_agreement(coding_path: Path, cats: list[str], gold=None) -> None:
    with coding_path.open(encoding="utf-8", newline="") as f:
        table = agreement_table(list(csv.DictReader(f)), cats, gold)
    if not table.empty:
        print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.inputs and not args.validate:
        print("Nothing to do: give results files and/or --validate", file=sys.stderr)
        return 2
    cfg = load_domain_config(args.domain)
    cats = categories(cfg)
    backend = None
    if not args.keywords_only:
        load_env()
        backend = get_backend(args.judge)
    options = {"batch_size": args.batch_size, "limit": args.limit}

    if args.validate:
        out = (args.out_dir or CHECKS_DIR) / f"{CODING_PREFIX}gold.csv"
        code_file(args.gold, cfg, backend, out_path=out, **options)
        gold = load_codes_gold(cats, args.gold)
        print(f"gold set: {len(gold)} hand-coded rationales -> {out}")
        _print_agreement(out, cats, gold)

    for path in args.inputs:
        if not is_results_file(path):
            print(f"skip {path} (not a results file)")
            continue
        out = code_file(path, cfg, backend, out_path=coding_output_path(path, args.out_dir), **options)
        print(f"{path} -> {out}")
        _print_agreement(out, cats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
