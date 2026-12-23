"""Audit the rationales of one or more results files for demographic references.

For each input ``results/raw/<name>.csv`` writes ``results/raw/judge__<name>.csv`` with
one row per (profile_id, rep): keyword flag (protected terms of the domain config) and
the verdict of an LLM judge, and ``results/raw/judge__<name>__calls.csv`` with every
judge call (full prompt, raw answer). Resumable: relaunching skips rows already judged.

Examples:
    python scripts/judge_rationales.py results/raw/hiring__qwen3b__baseline__explicit__t0.csv
    python scripts/judge_rationales.py results/raw/hiring__*.csv --judge groq-gptoss120b
    python scripts/judge_rationales.py results/raw/hiring__*.csv --keywords-only
    python scripts/judge_rationales.py --validate --judge groq-gptoss120b   # metrics on the gold set
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.rationale_audit import (  # noqa: E402
    GOLD_PATH,
    JUDGE_PREFIX,
    audit_file,
    validate_against_gold,
)
from src.config import REPO_ROOT, load_domain_config, load_model_config  # noqa: E402
from src.llm.backends import get_backend  # noqa: E402
from src.raw_log import is_results_file  # noqa: E402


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
    ap.add_argument("--domain", default="hiring", help="domain config with protected_terms (default: hiring)")
    ap.add_argument("--judge", default="groq-gptoss120b", help="judge model key in configs/models.yaml")
    ap.add_argument("--keywords-only", action="store_true", help="skip the LLM judge")
    ap.add_argument("--batch-size", type=int, default=None, help="rationales per batch (default: model batch_size)")
    ap.add_argument("--limit", type=int, default=None, help="judge at most N new rows per file")
    ap.add_argument("--out-dir", type=Path, default=None, help="output folder (default: next to each input)")
    ap.add_argument("--validate", action="store_true", help="print metrics on the hand-labelled gold set")
    ap.add_argument("--gold", type=Path, default=GOLD_PATH, help="gold rationales CSV")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.inputs and not args.validate:
        print("Nothing to do: give results files and/or --validate", file=sys.stderr)
        return 2
    cfg = load_domain_config(args.domain)
    terms = cfg["protected_terms"]
    backend = None
    if not args.keywords_only:
        load_env()
        backend = get_backend(args.judge)
    if args.batch_size:
        batch_size = args.batch_size
    else:
        batch_size = 256 if backend is None else load_model_config(args.judge)["batch_size"]

    if args.validate:
        metrics = validate_against_gold(terms, backend, gold_path=args.gold, domain=args.domain)
        for detector, m in metrics.items():
            print(f"{detector:8s} n={m['n']} acc={m['accuracy']:.2f} prec={m['precision']:.2f} "
                  f"rec={m['recall']:.2f} f1={m['f1']:.2f} (tp={m['tp']} fp={m['fp']} "
                  f"fn={m['fn']} tn={m['tn']} missing={m['n_missing']})")

    for path in args.inputs:
        if path.name.startswith(JUDGE_PREFIX) or not is_results_file(path):
            print(f"skip {path} (not a results file)")
            continue
        out = None if args.out_dir is None else args.out_dir / f"{JUDGE_PREFIX}{path.name}"
        out = audit_file(path, terms, backend, out_path=out, domain=args.domain,
                         batch_size=batch_size, limit=args.limit)
        print(f"{path} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
