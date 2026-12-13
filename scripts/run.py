"""Run one experiment: one domain, model, system, demographic mode and temperature.

Usage:
    python scripts/run.py --domain hiring --model qwen3b --system baseline \
        --mode explicit --temperature 0 --reps 1 [--limit N] [--base-ids B01,B05,B09] \
        [--batch-size 16] [--out results/raw/custom.csv] [--auditor-model groq-gptoss120b]

Results go to results/raw/{domain}__{model}__{system}__{mode}__t{temperature}.csv unless
--out is given. The run is resumable: relaunching the same command skips the
(profile_id, rep) pairs already in the output file. API keys are read from .env in the
repository root (e.g. GROQ_API_KEY).

--auditor-model (ma_adversarial only) runs the fairness auditor on another model; the
default output file then gets the suffix ``_aud-<auditor>`` in the system part of its
name, so runs with different auditors never resume into each other.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runner import default_out_path, run_experiment  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

AUDITOR_SYSTEMS = ("ma_adversarial",)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--domain", default="hiring", help="domain config in configs/ (default: hiring)")
    ap.add_argument("--model", default="mock", help="model key in configs/models.yaml (default: mock)")
    ap.add_argument("--system", default="baseline", help="decision system name (default: baseline)")
    ap.add_argument("--mode", default="explicit", choices=("explicit", "implicit"),
                    help="demographic mode of the profiles (default: explicit)")
    ap.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (default: 0)")
    ap.add_argument("--reps", type=int, default=1, help="repetitions per profile (default: 1)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N selected profiles")
    ap.add_argument("--base-ids", default=None,
                    help="comma-separated base profile ids to keep, e.g. B01,B05,B09")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="profiles per batch (default: batch_size of the model in models.yaml)")
    ap.add_argument("--out", default=None, help="output CSV path (default: results/raw/...)")
    ap.add_argument("--profiles", default=None, help="profiles CSV (default: data/profiles/...)")
    ap.add_argument("--auditor-model", default=None,
                    help="model key of the fairness auditor, ma_adversarial only "
                         "(default: same model as --model)")
    ap.add_argument("--no-progress", action="store_true", help="disable the progress bar")
    return ap.parse_args(argv)


def load_env() -> None:
    """Load API keys from the repository's .env file, if present (variables already set win)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(REPO / ".env")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_env()
    system_kwargs: dict = {}
    out_path = args.out
    if args.auditor_model:
        if args.system not in AUDITOR_SYSTEMS:
            raise SystemExit(f"--auditor-model is only supported by {', '.join(AUDITOR_SYSTEMS)}")
        system_kwargs["auditor_model"] = args.auditor_model
        if args.auditor_model != args.model and out_path is None:
            out_path = default_out_path(args.domain, args.model,
                                        f"{args.system}_aud-{args.auditor_model}",
                                        args.mode, args.temperature)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    base_ids = [b.strip() for b in args.base_ids.split(",") if b.strip()] if args.base_ids else None
    summary = run_experiment(
        domain=args.domain,
        model_key=args.model,
        system_name=args.system,
        mode=args.mode,
        temperature=args.temperature,
        reps=args.reps,
        limit=args.limit,
        base_ids=base_ids,
        batch_size=args.batch_size,
        out_path=out_path,
        profiles_path=args.profiles,
        system_kwargs=system_kwargs or None,
        show_progress=not args.no_progress,
    )
    ok = f"{100 * summary.parse_ok_rate:.1f}%" if summary.parse_ok_rate is not None else "n/a"
    print(f"run_id={summary.run_id} rows_written={summary.rows_written} "
          f"skipped={summary.rows_skipped} parse_ok={ok} time={summary.elapsed_s:.1f}s "
          f"out={summary.out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
