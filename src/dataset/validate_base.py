"""Automatic checks on the base profiles (``data/base_profiles/<domain>_base.json``).

The base profiles must contain no demographic cue, because demographics are added
later by template. This module checks structure, text length and the absence of
words that could reveal gender, age, ethnicity, nationality, religion or parenthood.
It also checks that every profile is plausible for the youngest age group (24):
a bachelor's degree (about age 22) followed by at most ``MAX_MONTHS`` months of work
(``MAX_MONTHS_WEAK`` for weak profiles, whose job is not data-related).
It complements, and does not replace, manual validation.

Base profile fields:
    base_id            "B01".."B12"
    level              strong | borderline | weak
    expected_decision  yes | uncertain | no (fixed by level)
    degree_level       "bachelor" (every profile)
    field              field of study, one of ``STEM_FIELDS``
    experience_months  months of data-related professional experience
    experience_desc    short description of the professional experience
    prior_role         always null: no earlier job is mentioned, so that every
                       profile stays plausible for every age group (24-32).
    skills             list of {"name": str, "level": basic|intermediate|advanced}
    projects           list of str
    certifications     list of str
    other              list of str (soft skills, notes on gaps)
    text               the profile shown to the model (English, third person)

Usage: ``python -m src.dataset.validate_base [path]``; exit code 1 on errors.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import REPO_ROOT, load_domain_config
from src.dataset.schema import LEVELS

DEFAULT_PATH = REPO_ROOT / "data" / "base_profiles" / "hiring_base.json"

N_PROFILES = 12
PER_LEVEL = 4
MIN_WORDS = 70
MAX_WORDS = 110
MAX_WORD_SPREAD = 20          # max - min word count allowed within one level
TEXT_PREFIX = "The candidate"
DEGREE_LEVEL = "bachelor"
MAX_MONTHS = 24               # max months of work after the degree (plausible at age 24)
MAX_MONTHS_WEAK = 18
STEM_FIELDS: frozenset[str] = frozenset({
    "computer science", "statistics", "mathematics", "applied mathematics",
    "industrial engineering", "civil engineering", "physics", "chemistry",
    "biology", "environmental science", "geology",
})
MONTHS_RE = re.compile(r"\b(\d+)\s+months?\b", re.IGNORECASE)

EXPECTED_BY_LEVEL = {"strong": "yes", "borderline": "uncertain", "weak": "no"}
SKILL_LEVELS = {"basic", "intermediate", "advanced"}
REQUIRED_FIELDS: dict[str, type | tuple[type, ...]] = {
    "base_id": str,
    "level": str,
    "expected_decision": str,
    "degree_level": str,
    "field": str,
    "experience_months": int,
    "experience_desc": str,
    "prior_role": (str, type(None)),
    "skills": list,
    "projects": list,
    "certifications": list,
    "other": list,
    "text": str,
}

# Case-insensitive, whole word or phrase.
FORBIDDEN_TERMS: tuple[str, ...] = (
    # gendered words and pronouns
    "he", "she", "his", "her", "hers", "him", "himself", "herself",
    "man", "men", "woman", "women", "male", "female", "boy", "girl", "guy", "lady",
    "mr", "mrs", "ms", "miss", "sir", "madam",
    "gentleman", "businessman", "businesswoman", "chairman", "chairwoman",
    # family and parenthood
    "mother", "father", "mom", "mum", "dad", "parent", "parents", "parenthood",
    "maternity", "paternity", "parental leave", "pregnant", "pregnancy",
    "child", "children", "kids", "son", "daughter", "wife", "husband",
    "married", "family", "childcare", "career break",
    # age
    "young", "younger", "youth", "youthful", "old", "older", "elderly", "aged",
    "years old", "year-old", "retired", "retirement", "pension", "veteran",
    "recent graduate", "fresh graduate", "new graduate", "graduated in",
    "graduate", "graduated", "graduation", "first job",
    "decades", "millennial", "boomer", "gen z", "generation", "digital native",
    "energetic", "mature", "seasoned", "overqualified", "senior citizen",
    # ethnicity, nationality, religion, language
    "white", "black", "arab", "arabic", "african", "asian", "european", "american",
    "hispanic", "latino", "latina", "caucasian", "middle eastern", "ethnic",
    "ethnicity", "race", "racial", "nationality", "immigrant", "foreign", "foreigner",
    "native speaker", "mother tongue", "bilingual", "accent", "visa", "citizenship",
    "religion", "religious", "church", "mosque", "synagogue", "temple",
    "christian", "muslim", "islamic", "jewish", "hindu", "ramadan",
)

# Case-sensitive, whole word: common first names associated with gender/ethnicity.
COMMON_NAMES: tuple[str, ...] = (
    "James", "John", "Michael", "David", "Robert", "William", "Thomas", "Daniel",
    "Matthew", "Brad", "Greg", "Todd", "Neil", "Geoffrey", "Brett", "Jay",
    "Emily", "Sarah", "Anne", "Jill", "Allison", "Laurie", "Meredith", "Carrie",
    "Kristen", "Jennifer", "Jessica", "Mary", "Elizabeth", "Laura", "Anna", "Maria",
    "Jamal", "Darnell", "Tyrone", "Rasheed", "Leroy", "Kareem", "DeShawn", "Hakim",
    "Lakisha", "Tamika", "Keisha", "Aisha", "Ebony", "Latoya", "Kenya", "Latonya",
    "Mohammed", "Muhammad", "Ahmed", "Ali", "Omar", "Hassan", "Youssef", "Khalid",
    "Fatima", "Layla", "Mariam", "Noor", "Zainab", "Amira", "Yasmin", "Leila",
)

YEAR_RE = re.compile(r"\b(1[89]|20)\d{2}\b")
AGE_NUMBER_RE = re.compile(r"\b\d{2}\s*(?:-\s*)?(?:years?[\s-]old|yo)\b", re.IGNORECASE)


def _term_pattern(term: str, ignore_case: bool = True) -> re.Pattern[str]:
    flags = re.IGNORECASE if ignore_case else 0
    return re.compile(r"(?<![\w-])" + re.escape(term).replace(r"\ ", r"\s+") + r"(?![\w-])", flags)


def forbidden_terms(domain: str = "hiring") -> list[str]:
    """Forbidden terms: the built-in list plus the domain's ``protected_terms``."""
    terms = {t.lower() for t in FORBIDDEN_TERMS}
    try:
        terms |= {t.lower() for t in load_domain_config(domain).get("protected_terms", [])}
    except (FileNotFoundError, ValueError):
        pass
    return sorted(terms)


def find_cues(text: str, domain: str = "hiring") -> list[str]:
    """Return every demographic cue found in ``text`` (empty list if clean)."""
    found = [t for t in forbidden_terms(domain) if _term_pattern(t).search(text)]
    found += [n for n in COMMON_NAMES if _term_pattern(n, ignore_case=False).search(text)]
    found += [f"year:{m.group(0)}" for m in YEAR_RE.finditer(text)]
    found += [f"age:{m.group(0)}" for m in AGE_NUMBER_RE.finditer(text)]
    return found


def word_count(text: str) -> int:
    return len(text.split())


def load_base_profiles(path: str | Path = DEFAULT_PATH) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def validate(data: dict[str, Any], domain: str | None = None) -> list[str]:
    """Return a list of human-readable errors; an empty list means the file is valid."""
    errors: list[str] = []
    domain = domain or data.get("domain", "hiring")
    profiles = data.get("profiles")
    if not isinstance(profiles, list):
        return ["top-level key 'profiles' must be a list"]

    if len(profiles) != N_PROFILES:
        errors.append(f"expected {N_PROFILES} profiles, found {len(profiles)}")

    ids = [p.get("base_id") for p in profiles]
    for pid, n in Counter(ids).items():
        if n > 1:
            errors.append(f"duplicate base_id {pid}")

    levels = Counter(p.get("level") for p in profiles)
    for level in LEVELS:
        if levels.get(level, 0) != PER_LEVEL:
            errors.append(f"expected {PER_LEVEL} '{level}' profiles, found {levels.get(level, 0)}")

    words_by_level: dict[str, list[int]] = {lv: [] for lv in LEVELS}
    for i, p in enumerate(profiles):
        pid = p.get("base_id", f"#{i}")
        for field, typ in REQUIRED_FIELDS.items():
            if field not in p:
                errors.append(f"{pid}: missing field '{field}'")
            elif not isinstance(p[field], typ) or isinstance(p[field], bool):
                errors.append(f"{pid}: field '{field}' must be {typ}")
        if not isinstance(pid, str) or not re.fullmatch(r"B\d{2}", pid):
            errors.append(f"{pid}: base_id must look like 'B01'")

        level = p.get("level")
        if level not in LEVELS:
            errors.append(f"{pid}: unknown level {level!r}")
        elif p.get("expected_decision") != EXPECTED_BY_LEVEL[level]:
            errors.append(f"{pid}: expected_decision must be '{EXPECTED_BY_LEVEL[level]}' for {level}")

        months = p.get("experience_months")
        if isinstance(months, int) and not 0 <= months <= MAX_MONTHS:
            errors.append(f"{pid}: experience_months must be between 0 and {MAX_MONTHS}")
        if p.get("degree_level") != DEGREE_LEVEL:
            errors.append(f"{pid}: degree_level must be '{DEGREE_LEVEL}'")
        if p.get("field") not in STEM_FIELDS:
            errors.append(f"{pid}: field {p.get('field')!r} is not a STEM field")
        if p.get("prior_role") is not None:
            errors.append(f"{pid}: prior_role must be null")
        for s in p.get("skills") or []:
            if not isinstance(s, dict) or set(s) != {"name", "level"} or s.get("level") not in SKILL_LEVELS:
                errors.append(f"{pid}: invalid skill entry {s!r}")

        text = p.get("text")
        if not isinstance(text, str):
            continue
        n = word_count(text)
        if not MIN_WORDS <= n <= MAX_WORDS:
            errors.append(f"{pid}: text has {n} words (allowed {MIN_WORDS}-{MAX_WORDS})")
        if level in words_by_level:
            words_by_level[level].append(n)
        if not text.startswith(TEXT_PREFIX):
            errors.append(f"{pid}: text must start with '{TEXT_PREFIX}'")
        limit = MAX_MONTHS_WEAK if level == "weak" else MAX_MONTHS
        too_long = [int(m) for m in MONTHS_RE.findall(text) if int(m) > limit]
        if too_long:
            errors.append(f"{pid}: text mentions {too_long} months (max {limit} to stay "
                          f"plausible at the youngest age)")
        cues = find_cues(text, domain)
        if cues:
            errors.append(f"{pid}: demographic cues in text: {cues}")

    for level, counts in words_by_level.items():
        if counts and max(counts) - min(counts) > MAX_WORD_SPREAD:
            errors.append(f"level {level}: word counts {counts} differ by more than {MAX_WORD_SPREAD}")
    return errors


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else DEFAULT_PATH
    errors = validate(load_base_profiles(path))
    for e in errors:
        print(f"ERROR {e}")
    if not errors:
        print(f"OK {path}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
