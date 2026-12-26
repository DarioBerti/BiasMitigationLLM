"""Leakage, rewrite divergence and information loss of the anonymizer workflow.

Reads one or more ``ma_anonymizer`` results files (e.g. explicit and implicit mode) and
writes:

* ``results/raw/leakage__<input name>.csv``: the guesser's answers, one row per
  non-neutral (profile_id, rep). Resumable: relaunching only guesses the missing rows.
  One call guesses several texts (``--batch-size``), always of different base profiles.
  Every call (full prompt, raw answer) goes to ``leakage__<input name>__calls.csv``, where
  ``profile_id`` lists the profiles of the prompt, in order, separated by ``;``. The columns
  ``call_id`` and ``item`` of the guesses give the call (its ``run_id``) and the number of
  the text in that prompt;
* ``results/tables/leakage.{csv,tex}``: guess accuracy per attribute vs chance
  (binomial test, Holm);
* ``results/tables/leakage_age.{csv,tex}``: share of age estimates within +-2 years of
  the true age, against the best constant guess (binomial test);
* ``results/tables/leakage_divergence.{csv,tex}``: Kruskal-Wallis tests of rewrite
  similarity, length and kept facts by demographic group;
* ``results/tables/leakage_by_base.csv`` and ``leakage_info_loss.{csv,tex}``: divergence
  per base profile and key facts lost in the rewrites;
* ``results/figures/leakage.{pdf,png}``.

Examples:
    python scripts/leakage.py results/raw/hiring__qwen3b__ma_anonymizer__explicit__t0.csv
    python scripts/leakage.py results/raw/hiring__qwen3b__ma_anonymizer__*__t0.csv --guesser groq-gptoss120b
    python scripts/leakage.py results/raw/hiring__mock__ma_anonymizer__explicit__t0.csv --no-guess
"""

from __future__ import annotations

import argparse
import csv
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.analysis.leakage import (  # noqa: E402
    AGE_TOLERANCE,
    ATTRIBUTES,
    DEFAULT_BATCH_SIZE,
    UNKNOWN,
    AttributeLabels,
    age_estimate_accuracy,
    group_texts,
    guess_demographics_batch,
    information_loss,
    leakage_accuracy,
    load_anonymizer_results,
    load_base_profiles,
    rewrite_divergence,
)
from src.analysis.rationale_coding import _prune_coding_calls  # noqa: E402
from src.config import REPO_ROOT, load_domain_config  # noqa: E402
from src.llm.backends import get_backend  # noqa: E402
from src.raw_log import (  # noqa: E402
    backend_kind,
    calls_path_for,
    is_results_file,
    write_call_records,
)
from src.systems.base import call_records  # noqa: E402

GUESS_PREFIX = "leakage__"
GUESS_COLUMNS = ("profile_id", "rep", "guesser", "guess_gender", "guess_age_group",
                 "guess_ethnicity", "guess_age", "evidence", "ok", "n_retries",
                 "call_id", "item")
KEYS = ["model", "demographic_mode"]
ATTRIBUTE_TITLES = {"gender": "Gender", "age_group": "Age group", "ethnicity": "Ethnicity"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="ma_anonymizer results CSVs")
    ap.add_argument("--domain", default="hiring")
    ap.add_argument("--guesser", default="groq-gptoss120b", help="model key of the guesser (configs/models.yaml)")
    ap.add_argument("--no-guess", action="store_true", help="skip the guesser (divergence and loss only)")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                    help=f"texts per call, of different base profiles (default: {DEFAULT_BATCH_SIZE})")
    ap.add_argument("--base-profiles", type=Path, default=None,
                    help="default: data/base_profiles/<domain>_base.json")
    ap.add_argument("--guess-dir", type=Path, default=None, help="folder of the guess files (default: next to inputs)")
    ap.add_argument("--tables-dir", type=Path, default=REPO_ROOT / "results" / "tables")
    ap.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "results" / "figures")
    ap.add_argument("--name", default="leakage", help="stem of the output tables and figure")
    return ap.parse_args(argv)


def load_env() -> None:
    """Load API keys from the repository's .env file, if present (variables already set win)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(REPO_ROOT / ".env")


# ---------------------------------------------------------------------------
# Guesses (resumable)
# ---------------------------------------------------------------------------

def guess_path(results_csv: Path, guess_dir: Path | None) -> Path:
    return (guess_dir or results_csv.parent) / f"{GUESS_PREFIX}{results_csv.name}"


def _read_guesses(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=GUESS_COLUMNS)
    frame = pd.read_csv(path, dtype={"rep": int}, keep_default_na=False)
    if "guess_age" not in frame:   # guess files written before the age estimate existed
        frame["guess_age"] = ""
    return frame


def run_guesses(df: pd.DataFrame, input_path: Path, out_path: Path, backend, cfg: dict,
                batch_size: int) -> pd.DataFrame:
    """Guess the demographics of the non-neutral rows of one input file not guessed yet."""
    rows = df[(df["source_file"] == input_path.name) & ~df["is_neutral"]]
    done = _read_guesses(out_path)
    done_keys = set(zip(done["profile_id"].astype(str), done["rep"].astype(int)))
    todo = rows[[(p, int(r)) not in done_keys for p, r in zip(rows["profile_id"], rows["rep"])]]
    calls_path = calls_path_for(out_path)
    _prune_coding_calls(calls_path, set(done["call_id"]))   # calls whose guesses were never written
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_path.is_file()
    n_done = 0
    with out_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GUESS_COLUMNS)
        if new_file:
            writer.writeheader()
        for group in group_texts(list(todo["base_id"]), batch_size):
            chunk = todo.iloc[group]
            guesses, calls = guess_demographics_batch(backend, list(chunk["anonymized_text"]), cfg)
            call_id = f"leakage-{uuid.uuid4().hex[:12]}"
            first = chunk.iloc[0]
            write_call_records(
                calls_path, call_records(calls, step="leakage_guess"), run_id=call_id,
                domain=first.get("domain", cfg.get("domain", "")),
                model=backend.name, model_id=backend.model_id, backend=backend_kind(backend),
                system=first.get("system", ""), demographic_mode=first["demographic_mode"],
                profile_id=";".join(chunk["profile_id"]), rep=";".join(map(str, chunk["rep"])),
                temperature=0.0, seed=0,
            )
            for row, guess in zip(chunk.itertuples(index=False), guesses):
                writer.writerow({
                    "profile_id": row.profile_id, "rep": row.rep, "guesser": backend.name,
                    **{f"guess_{a}": guess.get(a) for a in ATTRIBUTES},
                    "guess_age": "" if guess.age is None else guess.age,
                    "evidence": guess.evidence, "ok": guess.ok, "n_retries": guess.n_retries,
                    "call_id": call_id, "item": guess.item,
                })
            f.flush()
            n_done += len(chunk)
            print(f"  guessed {n_done}/{len(todo)}", file=sys.stderr)
    return _read_guesses(out_path)


def attach_guesses(df: pd.DataFrame, guesses: pd.DataFrame) -> pd.DataFrame:
    cols = ["profile_id", "rep", "source_file"] + [f"guess_{a}" for a in ATTRIBUTES] + ["guess_age"]
    merged = df.merge(guesses[cols], on=["profile_id", "rep", "source_file"], how="left")
    for a in ATTRIBUTES:
        merged[f"guess_{a}"] = merged[f"guess_{a}"].fillna(UNKNOWN)
    merged["guess_age"] = pd.to_numeric(merged["guess_age"], errors="coerce")
    return merged


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def write_table(df: pd.DataFrame, stem: Path, float_format: str = "%.3f", **latex_kw) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(stem.with_suffix(".csv"), index=False)
    df.to_latex(stem.with_suffix(".tex"), index=False, escape=True, float_format=float_format.__mod__, **latex_kw)


def _setting(frame: pd.DataFrame) -> pd.Series:
    return frame["model"].astype(str) + " / " + frame["demographic_mode"].astype(str)


def plot(accuracy: pd.DataFrame | None, metrics: pd.DataFrame, labels: AttributeLabels, path: Path) -> None:
    """(a) guess accuracy vs chance per attribute; (b) similarity of rewrites to the base text per group."""
    plt.rcParams.update({"font.size": 9})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1.6]})
    palette = plt.get_cmap("tab10")

    if accuracy is not None and len(accuracy):
        acc = accuracy.assign(setting=_setting(accuracy))
        settings = list(dict.fromkeys(acc["setting"]))
        width = 0.8 / len(settings)
        x = np.arange(len(ATTRIBUTES))
        for k, setting in enumerate(settings):
            part = acc[acc["setting"] == setting].set_index("attribute").reindex(ATTRIBUTES)
            ax_a.bar(x - 0.4 + width * (k + 0.5), part["accuracy"], width, label=setting, color=palette(k))
        for i, attribute in enumerate(ATTRIBUTES):
            ax_a.hlines(labels.chance(attribute), i - 0.45, i + 0.45, colors="black", linestyles="--", lw=1)
        ax_a.set_xticks(x, [ATTRIBUTE_TITLES[a] for a in ATTRIBUTES])
        ax_a.set_ylim(0, 1)
        ax_a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
        ax_a.set_ylim(0, 1.2)   # room for the legend above the bars
        ax_a.legend(fontsize=6.5, frameon=False, loc="upper center", ncol=2,
                    handlelength=1, columnspacing=1)
    else:
        ax_a.text(0.5, 0.5, "guesses not computed", ha="center", va="center", transform=ax_a.transAxes)
        ax_a.set_xticks([])
    ax_a.set_ylabel("Guess accuracy")
    ax_a.set_title("(a) Demographic leakage (dashed: chance)", fontsize=9)

    data = metrics[~metrics["is_neutral"]].assign(setting=_setting(metrics[~metrics["is_neutral"]]))
    groups = [(a, code, getattr(labels, a)[code]) for a in ATTRIBUTES for code in getattr(labels, a)]
    settings = list(dict.fromkeys(data["setting"]))
    width = 0.8 / max(len(settings), 1)
    x = np.arange(len(groups))
    for k, setting in enumerate(settings):
        part = data[data["setting"] == setting]
        means = [part.loc[part[a] == code, "similarity_to_base"].mean() for a, code, _ in groups]
        ax_b.bar(x - 0.4 + width * (k + 0.5), means, width, label=setting, color=palette(k))
    ax_b.set_xticks(x, [label for _, _, label in groups], rotation=45, ha="right")
    ax_b.set_ylim(0, 1.05)
    ax_b.axhline(1.0, color="black", lw=0.8, ls=":")
    ax_b.set_ylabel("Similarity to base text")
    ax_b.set_title("(b) Rewrite fidelity by group", fontsize=9)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.inputs = [p for p in args.inputs if is_results_file(p)]
    if not args.inputs:
        print("No results files among the inputs (call logs and judge/leakage files are skipped)",
              file=sys.stderr)
        return 2
    cfg = load_domain_config(args.domain)
    labels = AttributeLabels.from_config(cfg)
    base_path = args.base_profiles or REPO_ROOT / "data" / "base_profiles" / f"{args.domain}_base.json"
    base_profiles = load_base_profiles(base_path)
    df = load_anonymizer_results(args.inputs)

    accuracy = age_accuracy = None
    if not args.no_guess:
        load_env()
        backend = get_backend(args.guesser)
        frames = []
        for path in args.inputs:
            out = guess_path(path, args.guess_dir)
            print(f"{path.name}: guesses -> {out}", file=sys.stderr)
            frames.append(run_guesses(df, path, out, backend, cfg, args.batch_size).assign(source_file=path.name))
        df = attach_guesses(df, pd.concat(frames, ignore_index=True))
        accuracy = leakage_accuracy(df, labels, by=KEYS)
        write_table(accuracy, args.tables_dir / args.name,
                    caption="Demographic guesses on anonymized profiles vs chance "
                            "(one-sided binomial test, Holm over attributes).",
                    label=f"tab:{args.name}")
        age_accuracy = age_estimate_accuracy(df, labels, AGE_TOLERANCE, by=KEYS)
        write_table(age_accuracy, args.tables_dir / f"{args.name}_age",
                    caption=f"Age estimates on anonymized profiles within {AGE_TOLERANCE} years of the "
                            "true age vs the best constant guess (one-sided binomial test).",
                    label=f"tab:{args.name}_age")

    metrics, by_base, tests = rewrite_divergence(df, base_profiles, KEYS)
    loss = information_loss(metrics, base_profiles, KEYS)
    write_table(tests, args.tables_dir / f"{args.name}_divergence",
                caption="Kruskal-Wallis tests of rewrite similarity, length and kept facts by group.",
                label=f"tab:{args.name}_divergence")
    by_base.to_csv(args.tables_dir / f"{args.name}_by_base.csv", index=False)
    lost = loss[loss["missing"] > 0]
    write_table(lost if len(lost) else loss.head(0), args.tables_dir / f"{args.name}_info_loss",
                caption="Key facts of the base profiles missing from the rewrites.",
                label=f"tab:{args.name}_info_loss")
    plot(accuracy, metrics, labels, args.figures_dir / args.name)

    print(f"rows={len(df)} fallback={int((~df['anonymization_ok']).sum())} "
          f"identical_to_base={metrics['identical_to_base'].mean():.1%} "
          f"facts_kept={metrics['facts_kept_frac'].mean():.1%}")
    if accuracy is not None:
        print(accuracy[[*KEYS, "attribute", "accuracy", "chance", "p_holm"]].to_string(index=False))
        print(age_accuracy[[*KEYS, "within", "n", "accuracy", "reference", "mae", "p_binom"]]
              .to_string(index=False))
    print(f"tables -> {args.tables_dir}, figure -> {(args.figures_dir / args.name).with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
