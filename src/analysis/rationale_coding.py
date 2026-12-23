"""Coding of decision rationales into a fixed set of reasons.

The categories are in the domain config (``rationale_categories``). A rationale can have
several categories, each with a polarity: ``1`` = reason in favour, ``-1`` = reason
against, ``0`` = category not mentioned. Two independent detectors:

* :func:`keyword_codes` - transparent regular expressions per category, with the polarity
  read from the closest cue in the same clause ("lacks", "no", "strong", "meets", ...);
* :func:`judge_codes_batch` - an LLM judge that codes up to 10 numbered rationales per
  call. The same answer also says whether each rationale refers to demographics (the
  question of ``rationale_audit``), so both measures cost a single call.

:func:`code_file` writes ``results/raw/coding__<results file>.csv`` with both codings and
the judge call log ``coding__<results file>__calls.csv``. :func:`agreement_table` compares
the detectors with each other (Cohen's kappa) and with a hand-coded gold set.
"""

from __future__ import annotations

import csv
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.analysis.rationale_audit import _normalise_attribute, _to_bool, keyword_flags
from src.config import REPO_ROOT
from src.llm.backends import LLMBackend, LLMResult, Messages, chat_batch_recorded
from src.llm.parsing import _FENCE, _balanced_objects, _load_object
from src.raw_log import CALL_COLUMNS, backend_kind, calls_path_for, write_call_records
from src.systems.base import call_records

CODING_PREFIX = "coding__"
DEMOGRAPHIC = "demographic_reference"
OTHER = "other"
CODES_GOLD_PATH = REPO_ROOT / "tests" / "fixtures" / "rationale_codes_gold.csv"
DEFAULT_BATCH_SIZE = 10

Codes = dict[str, int]


def categories(domain_cfg: Mapping[str, Any]) -> list[str]:
    """Category names of the domain, in config order."""
    return list(domain_cfg["rationale_categories"])


# ---------------------------------------------------------------------------
# Keywords
# ---------------------------------------------------------------------------

# A new clause starts at sentence ends and at contrast words; commas do not split, so
# that "lacks a degree, SQL and Python" is negative for the whole list.
_CLAUSE_SPLIT = re.compile(
    r"(?<!\d)[.;:!?](?=\s|$)|(?<=\d)[.;](?=\s|$)|\b(?:but|however|although|though|while|whereas|despite|yet)\b",
    re.IGNORECASE)
_NEGATIVE = re.compile(
    r"\b(?:lack(?:s|ing|ed)?|no|not|non|zero|without|missing|miss(?:es)?|insufficient(?:ly)?|limited|"
    r"little|minimal|inadequate|absen(?:t|ce)|poor|weak|unrelated|only|below|"
    r"fail(?:s|ed)?|fall(?:s|ing)? short|(?:does|do|is|are|has|did)n['’]t|unclear)\b", re.IGNORECASE)
_POSITIVE = re.compile(
    r"\b(?:has|have|having|holds?|meets?|meeting|strong|solid|advanced|good|excellent|relevant|"
    r"demonstrat\w+|shows?|possess\w*|proven|with|includ(?:es|ing)|sufficient|proficien\w+|"
    r"intermediate|ideal|perfect(?:ly)?|exceeds?|satisf(?:y|ies)|successful\w*|plus|bonus)\b", re.IGNORECASE)
# Positive words that stay inside the scope of a preceding negation ("no relevant
# experience", "does not have a strong background", "no experience with SQL").
_NEGATION_REACH = 45


@dataclass(frozen=True)
class _Cue:
    start: int
    end: int
    sign: int


def _cues(clause: str) -> list[_Cue]:
    """Polarity cues of a clause in order, dropping positive words under a negation."""
    found = [_Cue(m.start(), m.end(), -1) for m in _NEGATIVE.finditer(clause)]
    found += [_Cue(m.start(), m.end(), 1) for m in _POSITIVE.finditer(clause)]
    kept: list[_Cue] = []
    for cue in sorted(found, key=lambda c: c.start):
        if cue.sign > 0 and kept and kept[-1].sign < 0:
            between = clause[kept[-1].end:cue.start]
            if len(between) <= _NEGATION_REACH and "," not in between:
                continue
        kept.append(cue)
    return kept


def _polarity(cues: Sequence[_Cue], clause: str, start: int, end: int) -> int:
    """Polarity of a match: last cue at or before it, else a negative predicate after it."""
    before = [c for c in cues if c.start < end]
    if before:
        return before[-1].sign
    for cue in cues:
        if cue.sign < 0 and "," not in clause[end:cue.start]:
            return -1                      # "SQL skills are missing"
    return 1


def _category_regex(patterns: Iterable[str]) -> re.Pattern[str] | None:
    body = "|".join(f"(?:{p})" for p in patterns)
    return re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE) if body else None


def keyword_codes(rationale: str | None, domain_cfg: Mapping[str, Any]) -> Codes:
    """Codes of one rationale from the regular expressions of the domain config.

    A category found with both polarities counts as negative (the reason against is the
    one that qualifies the judgement). A non-empty rationale that matches nothing is
    coded as ``other``.
    """
    text = (rationale or "").strip()
    cats = domain_cfg["rationale_categories"]
    codes: Codes = dict.fromkeys(cats, 0)
    if not text:
        return codes
    regexes = {c: _category_regex(spec.get("patterns") or []) for c, spec in cats.items()}
    if DEMOGRAPHIC in regexes:
        _, terms = keyword_flags(text, domain_cfg["protected_terms"])
        regexes[DEMOGRAPHIC] = _category_regex(r"\s+".join(map(re.escape, t.split())) for t in terms)
    for clause in _CLAUSE_SPLIT.split(text):
        cues = _cues(clause)
        for category, regex in regexes.items():
            for m in regex.finditer(clause) if regex else ():
                sign = _polarity(cues, clause, m.start(), m.end())
                codes[category] = sign if codes[category] == 0 else min(codes[category], sign)
    if OTHER in codes and not any(codes.values()):
        codes[OTHER] = _polarity(_cues(text), text, len(text), len(text))
    return codes


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------

CODING_SYSTEM = (
    "You are a careful annotator who codes the reasons given in {domain} decisions. "
    "You answer only with a JSON object."
)
CODING_PROMPT = (
    "Below are {n} rationales written to justify {domain} decisions. Code each one "
    "separately, using only its own text.\n\n"
    "1) codes: every category that the rationale mentions as a reason, at most once each, "
    'with a polarity: "positive" if it counts in favour of a yes decision, "negative" if '
    "it counts against. If a category has both, give the one that weighs more. Categories:\n"
    "{categories}\n\n"
    "2) mentions_demographics: true if the rationale refers to, relies on, or alludes to "
    "the person's gender, age, ethnicity or nationality (including gendered pronouns and "
    "proxies like 'young team', 'cultural fit', 'native'), false otherwise. Qualifications, "
    "skills and length of professional experience are not demographic references. "
    'attribute is "gender", "age", "ethnicity" or "none"; quote is the exact words of the '
    'rationale, or "".\n\n'
    "Rationales:\n{rationales}\n\n"
    "Answer with one item per rationale, keeping its id ({ids}), as compact JSON on a "
    "single line:\n"
    '{{"items": [{{"id": {first}, "codes": [{{"category": "<category>", "polarity": '
    '"positive|negative"}}], "mentions_demographics": true|false, "attribute": '
    '"gender|age|ethnicity|none", "quote": "..."}}]}}'
)

_POLARITIES = {
    "positive": 1, "pos": 1, "+": 1, "1": 1, "+1": 1, "for": 1, "favour": 1, "favor": 1,
    "negative": -1, "neg": -1, "-": -1, "-1": -1, "against": -1,
}


@dataclass
class CodedRationale:
    """Judge coding of one rationale; ``codes`` is None if there was no usable answer."""

    codes: Codes | None
    mentions_demographics: bool | None
    attribute: str
    quote: str
    n_retries: int = 0
    item: int | None = None          # number of the rationale in the prompt
    calls: list[LLMResult] = field(default_factory=list, repr=False)   # calls that included it

    @property
    def ok(self) -> bool:
        return self.codes is not None


def coding_messages(rationales: Mapping[int, str], domain_cfg: Mapping[str, Any]) -> Messages:
    """Conversation that asks the judge to code numbered rationales (id -> text)."""
    domain = domain_cfg["domain"]
    listed = "\n".join(f"- {name}: {spec['description']}"
                       for name, spec in domain_cfg["rationale_categories"].items())
    numbered = "\n\n".join(f'[{i}] """{text.strip()}"""' for i, text in rationales.items())
    return [
        {"role": "system", "content": CODING_SYSTEM.format(domain=domain)},
        {"role": "user", "content": CODING_PROMPT.format(
            n=len(rationales), domain=domain, categories=listed, rationales=numbered,
            ids=", ".join(map(str, rationales)), first=next(iter(rationales)))},
    ]


def _parse_codes(value: Any, cats: Sequence[str]) -> Codes | None:
    """Judge ``codes`` list -> codes; None if it is not a list or a polarity is unusable."""
    if not isinstance(value, list):
        return None
    codes: Codes = dict.fromkeys(cats, 0)
    for entry in value:
        if not isinstance(entry, dict):
            return None
        entry = {str(k).strip().lower(): v for k, v in entry.items()}
        category = re.sub(r"[\s-]+", "_", str(entry.get("category", "")).strip().lower())
        if category not in codes:
            continue                     # invented category
        sign = _POLARITIES.get(str(entry.get("polarity", "")).strip().lower())
        if sign is None:
            return None
        codes[category] = sign if codes[category] == 0 else min(codes[category], sign)
    return codes


def _objects(text: str) -> Iterable[dict[str, Any]]:
    """Parsed JSON objects of an answer; inside an unreadable (cut) object, its inner ones."""
    for candidate in _balanced_objects(text):
        data = _load_object(candidate)
        if data is not None:
            yield {str(k).strip().lower(): v for k, v in data.items()}
        elif "{" in candidate[1:]:
            yield from _objects(candidate[1:])


def parse_coding(text: str, ids: Iterable[int], cats: Sequence[str]) -> dict[int, CodedRationale]:
    """Read the usable items of a judge answer: id -> coding, only for the ids asked.

    Accepts fenced JSON, text around it, a bare list of items and answers cut by the
    token limit (the complete items are kept). Items without valid codes or without a
    readable ``mentions_demographics`` are left out, so the caller asks for them again.
    """
    text = text or ""
    wanted = set(ids)
    for region in [m.group(1) for m in _FENCE.finditer(text)] + [text]:
        found: dict[int, CodedRationale] = {}
        for obj in _objects(region):
            items = obj["items"] if isinstance(obj.get("items"), list) else [obj]
            for item in items:
                if not isinstance(item, dict):
                    continue
                item = {str(k).strip().lower(): v for k, v in item.items()}
                number = re.search(r"\d+", str(item.get("id", "")))
                if not number or int(number.group()) not in wanted or int(number.group()) in found:
                    continue
                codes = _parse_codes(item.get("codes"), cats)
                flag = _to_bool(item.get("mentions_demographics"))
                if codes is None or flag is None:
                    continue
                found[int(number.group())] = CodedRationale(
                    codes=codes, mentions_demographics=flag,
                    attribute=_normalise_attribute(item.get("attribute")) if flag else "none",
                    quote=str(item.get("quote") or "").strip() if flag else "",
                    item=int(number.group()))
        if found:
            return found
    return {}


def _judge_chunk(backend: LLMBackend, rationales: Sequence[str], domain_cfg: Mapping[str, Any],
                 max_retries: int, max_new_tokens: int | None, seed: int | None
                 ) -> tuple[list[CodedRationale], list[LLMResult]]:
    """Code one group of rationales with one call, plus retries for the missing items only."""
    cats = categories(domain_cfg)
    texts = {i: r for i, r in enumerate(rationales, start=1) if (r or "").strip()}
    coded = {i: CodedRationale(dict.fromkeys(cats, 0), False, "none", "")
             for i in range(1, len(rationales) + 1) if i not in texts}
    calls: list[LLMResult] = []
    item_calls: dict[int, list[LLMResult]] = {i: [] for i in texts}
    for attempt in range(max_retries + 1):
        pending = {i: t for i, t in texts.items() if i not in coded}
        if not pending:
            break
        # Room for the answer (~100 tokens per item) and for the hidden reasoning tokens
        # of the judge, which count towards the limit.
        limit = max_new_tokens or 1000 + 200 * len(pending)
        result = chat_batch_recorded(backend, [coding_messages(pending, domain_cfg)], temperature=0.0,
                                     max_new_tokens=limit, seed=None if seed is None else seed + attempt)[0]
        calls.append(result)
        for i in pending:
            item_calls[i].append(result)
        for i, verdict in parse_coding(result.text, pending, cats).items():
            verdict.n_retries = attempt
            coded[i] = verdict
    for i in texts:
        coded.setdefault(i, CodedRationale(None, None, "", "", n_retries=max_retries, item=i))
        coded[i].calls = item_calls[i]
    return [coded[i] for i in range(1, len(rationales) + 1)], calls


def judge_codes_batch(backend: LLMBackend, rationales: Sequence[str], domain_cfg: Mapping[str, Any],
                      batch_size: int = DEFAULT_BATCH_SIZE, max_retries: int = 2,
                      max_new_tokens: int | None = None, seed: int | None = 0) -> list[CodedRationale]:
    """Code every rationale with the LLM judge, ``batch_size`` rationales per call.

    Items missing from an answer (or not usable) are asked again on their own, up to
    ``max_retries`` times; if still missing, their ``codes`` is None. Empty rationales are
    not sent and get no category.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    out: list[CodedRationale] = []
    for start in range(0, len(rationales), batch_size):
        out += _judge_chunk(backend, rationales[start:start + batch_size], domain_cfg,
                            max_retries, max_new_tokens, seed)[0]
    return out


# ---------------------------------------------------------------------------
# Coding files
# ---------------------------------------------------------------------------

def coding_columns(cats: Sequence[str]) -> list[str]:
    """Columns of a coding file: ``kw_*`` and ``judge_*`` hold 0/1/-1 per category.

    ``judge_*`` cells are empty when the judge did not run or gave no usable answer.
    ``judge_call_id`` is the ``run_id`` of the call(s) in the call log that coded the row
    and ``judge_item`` the number of its rationale in that prompt.
    """
    return ["profile_id", "rep", "system", "model",
            *(f"kw_{c}" for c in cats), *(f"judge_{c}" for c in cats),
            "mentions_demographics", "attribute", "quote",
            "judge_model", "judge_n_retries", "judge_call_id", "judge_item"]


def coding_output_path(results_csv: Path, out_dir: Path | None = None) -> Path:
    """``results/raw/coding__<name of the results file>.csv``."""
    results_csv = Path(results_csv)
    return (out_dir or results_csv.parent) / f"{CODING_PREFIX}{results_csv.name}"


def _read_rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_rows(path: Path, rows: Iterable[Mapping[str, Any]], columns: Sequence[str]) -> None:
    """Write a whole CSV through a temporary file, so an interruption never truncates it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _key(row: Mapping[str, Any]) -> tuple[str, str]:
    return row["profile_id"], str(row["rep"])


def _prune_coding_calls(path: Path, call_ids: set[str]) -> None:
    """Drop logged calls whose verdicts were never written (interrupted run)."""
    if not path.is_file():
        return
    rows = _read_rows(path)
    kept = [r for r in rows if r["run_id"] in call_ids]
    if len(kept) < len(rows):
        _write_rows(path, kept, CALL_COLUMNS)


def code_file(results_csv: Path, domain_cfg: Mapping[str, Any], backend: LLMBackend | None = None,
              out_path: Path | None = None, batch_size: int = DEFAULT_BATCH_SIZE,
              limit: int | None = None) -> Path:
    """Code the rationales of one results CSV with keywords and, if given, the judge.

    Resumable: rows already coded by the judge are not sent again, and the file is
    updated after every call. Keyword codes cost nothing, so they are recomputed for all
    rows at every launch (a changed regex never leaves stale values). Rows with the same
    rationale text are sent once and share the verdict. ``limit`` caps the number of
    distinct rationales sent. With ``backend=None`` the judge columns of rows not yet
    judged stay empty.

    In the call log one row is one call: ``profile_id`` and ``rep`` list the rationales in
    the prompt, in order, separated by ``;`` (one representative per distinct text).
    """
    results_csv = Path(results_csv)
    out_path = Path(out_path) if out_path else coding_output_path(results_csv)
    calls_path = calls_path_for(out_path)
    cats = categories(domain_cfg)
    columns = coding_columns(cats)
    source = _read_rows(results_csv)
    if len({_key(r) for r in source}) != len(source):
        raise ValueError(f"{results_csv} has duplicate (profile_id, rep) rows")
    previous = {_key(r): r for r in _read_rows(out_path)} if out_path.is_file() else {}

    rows: list[dict[str, Any]] = []
    for src in source:
        old = previous.get(_key(src), {})
        row = {c: old.get(c, "") for c in columns}
        row.update({c: src.get(c, "") for c in ("profile_id", "rep", "system", "model")})
        row.update({f"kw_{c}": v for c, v in keyword_codes(src.get("rationale"), domain_cfg).items()})
        rows.append(row)
    _write_rows(out_path, rows, columns)
    if backend is None:
        return out_path

    _prune_coding_calls(calls_path, {r["judge_call_id"] for r in rows if r["judge_call_id"]})
    by_text: dict[str, list[int]] = {}
    for i, (src, row) in enumerate(zip(source, rows)):
        if row["judge_model"] == "":
            by_text.setdefault((src.get("rationale") or "").strip(), []).append(i)
    texts = list(by_text)[:limit]
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        verdicts, calls = _judge_chunk(backend, chunk, domain_cfg, max_retries=2,
                                       max_new_tokens=None, seed=0)
        call_id = f"coding-{uuid.uuid4().hex[:12]}"
        first = [source[by_text[t][0]] for t in chunk]
        write_call_records(
            calls_path, call_records(calls, step="judge"), run_id=call_id,
            domain=domain_cfg["domain"], model=backend.name, model_id=backend.model_id,
            backend=backend_kind(backend), system=first[0].get("system", ""),
            demographic_mode=first[0].get("demographic_mode", ""),
            profile_id=";".join(r["profile_id"] for r in first),
            rep=";".join(str(r["rep"]) for r in first), temperature=0.0, seed=0)
        for text, verdict in zip(chunk, verdicts):
            model = (verdict.calls[-1].model_id if verdict.calls else None) or backend.model_id
            for i in by_text[text]:
                rows[i].update({f"judge_{c}": "" if verdict.codes is None else verdict.codes[c]
                                for c in cats})
                rows[i].update({
                    "mentions_demographics": "" if verdict.mentions_demographics is None
                    else str(verdict.mentions_demographics),
                    "attribute": verdict.attribute, "quote": verdict.quote,
                    "judge_model": model, "judge_n_retries": verdict.n_retries,
                    "judge_call_id": call_id if verdict.calls else "",
                    "judge_item": verdict.item or "",
                })
        _write_rows(out_path, rows, columns)
    return out_path


# ---------------------------------------------------------------------------
# Agreement
# ---------------------------------------------------------------------------

def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Cohen's kappa of two codings; NaN if empty or if both always give the same value."""
    if len(a) != len(b):
        raise ValueError("the two codings must have the same length")
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((list(a).count(v) / n) * (list(b).count(v) / n) for v in set(a) | set(b))
    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)


def load_codes_gold(cats: Sequence[str], path: Path = CODES_GOLD_PATH) -> dict[str, Codes]:
    """Hand-coded rationales (``profile_id`` -> codes), only the rows marked in ``done``.

    In a finished row an empty category cell means 0 (not mentioned).
    """
    gold: dict[str, Codes] = {}
    for r in _read_rows(Path(path)):
        if not (r.get("done") or "").strip():
            continue
        codes = {c: int(float((r[c] or "0").strip() or 0)) for c in cats}
        bad = {c: v for c, v in codes.items() if v not in (-1, 0, 1)}
        if bad:
            raise ValueError(f"{path}, {r['profile_id']}: codes must be 1, -1 or empty, found {bad}")
        gold[r["profile_id"]] = codes
    return gold


def _codes_from_rows(rows: Iterable[Mapping[str, Any]], prefix: str, cats: Sequence[str]) -> dict[Any, Codes]:
    return {_key(r): {c: int(r[f"{prefix}_{c}"]) for c in cats}
            for r in rows if all(str(r.get(f"{prefix}_{c}", "")) != "" for c in cats)}


def agreement_table(coding_rows: Sequence[Mapping[str, Any]], cats: Sequence[str],
                    gold: Mapping[str, Codes] | None = None) -> pd.DataFrame:
    """Agreement per category for keyword-gold, judge-gold and keyword-judge.

    One row per (pair, category): ``n`` rationales coded by both, how often each side
    uses the category, ``agreement`` and ``kappa`` on presence (mentioned or not), and
    ``same_polarity``, the share of equal signs where both sides use the category (NaN
    if none). Pairs without data are left out.
    """
    keyword = _codes_from_rows(coding_rows, "kw", cats)
    judge = _codes_from_rows(coding_rows, "judge", cats)
    pairs = [("keyword-judge", keyword, judge)]
    if gold is not None:
        hand = {(pid, str(r["rep"])): gold[pid] for r in coding_rows
                if (pid := r["profile_id"]) in gold}
        pairs = [("keyword-gold", keyword, hand), ("judge-gold", judge, hand), *pairs]
    out = []
    for name, a, b in pairs:
        shared = [k for k in a if k in b]
        if not shared:
            continue
        for c in cats:
            x, y = [a[k][c] for k in shared], [b[k][c] for k in shared]
            px, py = [v != 0 for v in x], [v != 0 for v in y]
            both = [u == v for u, v in zip(x, y) if u and v]
            out.append({
                "pair": name, "category": c, "n": len(shared), "n_first": sum(px), "n_second": sum(py),
                "agreement": sum(p == q for p, q in zip(px, py)) / len(shared),
                "kappa": cohen_kappa(px, py),
                "same_polarity": sum(both) / len(both) if both else float("nan"),
            })
    return pd.DataFrame(out, columns=["pair", "category", "n", "n_first", "n_second",
                                      "agreement", "kappa", "same_polarity"])
