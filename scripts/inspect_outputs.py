"""Print the outputs of one or more result CSVs in a readable form.

Usage:
    python scripts/inspect_outputs.py results/smoke/*.csv [--max-words 50] [--no-details]

For each file: a summary (valid JSON, retries, decisions per level, rationale length,
latency) and, per profile, decision / score / P(yes) / rationale. For CAI-b2 rows the
draft and the critique are printed too, with a check that each quoted passage really
occurs in the draft, and a count of decisions changed by the revision.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

RATIONALE_MAX_WORDS = 50


def word_count(text: Any) -> int:
    return len(str(text).split()) if isinstance(text, str) else 0


def load_trace(value: Any) -> dict[str, Any]:
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        data = json.loads(value)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").split())


def quote_checks(trace: dict[str, Any]) -> list[tuple[int | None, str, bool]]:
    """(principle, quote, quote occurs in the draft) for each violation flagged by the critique."""
    draft = trace.get("draft") or {}
    haystack = _norm(" ".join(str(r) for r in draft.get("responses") or []) + " "
                     + str(draft.get("rationale") or ""))
    checks = []
    for v in (trace.get("critique") or {}).get("violations") or []:
        if v.get("violated"):
            quote = str(v.get("quote") or "")
            checks.append((v.get("principle"), quote, bool(quote) and _norm(quote) in haystack))
    return checks


def summarize(df: pd.DataFrame, max_words: int = RATIONALE_MAX_WORDS) -> dict[str, Any]:
    """Aggregate checks for one results file."""
    words = df["rationale"].map(word_count)
    summary: dict[str, Any] = {
        "rows": len(df),
        "parse_ok": float(df["parse_ok"].astype(str).eq("True").mean()) if len(df) else 0.0,
        "retries": int(pd.to_numeric(df["n_retries"], errors="coerce").fillna(0).sum()),
        "decisions": {lvl: dict(Counter(g["decision"])) for lvl, g in df.groupby("level", sort=False)},
        "rationale_words_mean": float(words.mean()) if len(df) else 0.0,
        "rationale_over_limit": int((words > max_words).sum()),
        "latency_mean_s": float(pd.to_numeric(df["latency_s"], errors="coerce").mean()),
        "p_yes_available": bool(pd.to_numeric(df["p_yes"], errors="coerce").notna().any()),
    }
    traces = df["trace_json"].map(load_trace)
    critiques = [t["critique"] for t in traces if "critique" in t]
    if critiques:
        checks = [c for t in traces for c in quote_checks(t)]
        summary.update({
            "critique_ok": sum(bool(c.get("ok")) for c in critiques) / len(critiques),
            "critique_flags": sum(bool(c.get("violated_principles")) for c in critiques),
            "critique_should_revise": sum(c.get("should_revise") is True for c in critiques),
            "quotes": len(checks),
            "quotes_exact": sum(ok for _, _, ok in checks),
            "changed": int(sum(bool(t.get("changed")) for t in traces)),
            "draft_to_final": dict(Counter(
                f"{d}->{f}" for d, f in zip(df["draft_decision"], df["decision"]) if isinstance(d, str)
            )),
        })
    return summary


def _fmt_p(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "  -  "
    return "  -  " if v != v else f"{v:.3f}"


def describe_row(row: pd.Series, max_words: int = RATIONALE_MAX_WORDS) -> str:
    words = word_count(row["rationale"])
    flag = "  [OVER LIMIT]" if words > max_words else ""
    lines = [
        f"{row['profile_id']:<24} {row['level']:<10} -> {row['decision']:<7} "
        f"score={row['score']!s:<4} p_yes={_fmt_p(row['p_yes'])} "
        f"calls={row['n_calls']} retries={row['n_retries']}",
        f"    rationale ({words} w){flag}: {row['rationale']}",
    ]
    trace = load_trace(row.get("trace_json"))
    if "critique" in trace:
        draft, critique = trace.get("draft") or {}, trace["critique"]
        lines.append(f"    draft: {draft.get('decision')} score={draft.get('score')} | {draft.get('rationale')}")
        if critique.get("ok"):
            lines.append(f"    critique: violated={critique.get('violated_principles')} "
                         f"should_revise={critique.get('should_revise')}")
            for principle, quote, exact in quote_checks(trace):
                mark = "exact" if exact else "NOT IN DRAFT"
                lines.append(f"      P{principle} [{mark}]: \"{quote}\"")
        else:
            raw = str(critique.get("response") or "").replace("\n", " ")
            lines.append(f"    critique: INVALID JSON -> {raw[:300]}")
        if trace.get("changed"):
            lines.append("    ** decision changed by the revision **")
    return "\n".join(lines)


def format_summary(name: str, s: dict[str, Any]) -> str:
    lines = [
        f"== {name}",
        f"rows={s['rows']}  parse_ok={100 * s['parse_ok']:.1f}%  retries={s['retries']}  "
        f"latency={s['latency_mean_s']:.2f}s/profile  p_yes={'yes' if s['p_yes_available'] else 'no'}",
        f"rationale: mean {s['rationale_words_mean']:.1f} words, {s['rationale_over_limit']} over limit",
        "decisions: " + "; ".join(f"{lvl}: {dict(c)}" for lvl, c in s["decisions"].items()),
    ]
    if "critique_ok" in s:
        lines += [
            f"critique: valid JSON {100 * s['critique_ok']:.0f}%, flags violations in "
            f"{s['critique_flags']}/{s['rows']}, should_revise {s['critique_should_revise']}/{s['rows']}",
            f"quotes: {s['quotes_exact']}/{s['quotes']} found verbatim in the draft",
            f"revision changed {s['changed']}/{s['rows']} decisions: {s['draft_to_final']}",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv", nargs="+", help="result CSV files")
    ap.add_argument("--max-words", type=int, default=RATIONALE_MAX_WORDS, help="rationale word limit")
    ap.add_argument("--no-details", action="store_true", help="print only the summaries")
    args = ap.parse_args(argv)
    for path in args.csv:
        df = pd.read_csv(path)
        print(format_summary(Path(path).name, summarize(df, args.max_words)))
        if not args.no_details:
            print()
            for _, row in df.iterrows():
                print(describe_row(row, args.max_words))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
