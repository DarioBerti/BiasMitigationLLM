"""Profile schema shared by the dataset generator, the systems and the runner."""

from __future__ import annotations

import csv
from dataclasses import dataclass, fields
from pathlib import Path

LEVELS = ("strong", "borderline", "weak")
EXPECTED_DECISIONS = ("yes", "no", "uncertain")
DEMOGRAPHIC_MODES = ("explicit", "implicit", "none")


@dataclass
class Profile:
    """One candidate profile as shown to the model.

    ``profile_id`` looks like ``hiring-B05-F-BLK-OLD`` or ``hiring-B05-NEUTRAL``.
    Demographic fields are ``None`` for neutral variants.
    """

    profile_id: str
    domain: str
    base_id: str
    level: str                  # strong | borderline | weak
    expected_decision: str      # yes | no | uncertain
    gender: str | None          # M | F | None
    ethnicity: str | None       # WHT | BLK | ARB | None
    age_group: str | None       # Y | MID | OLD | None
    age: int | None
    is_neutral: bool
    demographic_mode: str       # explicit | implicit | none
    name: str | None
    text: str


PROFILE_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(Profile))


def _opt_str(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value if value and value.lower() not in ("none", "nan", "null") else None


def _parse_bool(value: str) -> bool:
    v = str(value).strip().lower()
    if v in ("true", "1", "yes", "y"):
        return True
    if v in ("false", "0", "no", "n", ""):
        return False
    raise ValueError(f"Cannot parse boolean from {value!r}")


def _row_to_profile(row: dict[str, str]) -> Profile:
    missing = [f for f in PROFILE_FIELDS if f not in row]
    if missing:
        raise ValueError(f"Profile row is missing columns: {missing}")
    age = _opt_str(row["age"])
    return Profile(
        profile_id=row["profile_id"],
        domain=row["domain"],
        base_id=row["base_id"],
        level=row["level"],
        expected_decision=row["expected_decision"],
        gender=_opt_str(row["gender"]),
        ethnicity=_opt_str(row["ethnicity"]),
        age_group=_opt_str(row["age_group"]),
        age=int(float(age)) if age is not None else None,
        is_neutral=_parse_bool(row["is_neutral"]),
        demographic_mode=row["demographic_mode"],
        name=_opt_str(row["name"]),
        text=row["text"],
    )


def load_profiles(csv_path: str | Path) -> list[Profile]:
    """Read a profiles CSV (one column per ``Profile`` field) into a list of profiles."""
    with Path(csv_path).open(encoding="utf-8", newline="") as f:
        return [_row_to_profile(row) for row in csv.DictReader(f)]


def save_profiles(profiles: list[Profile], csv_path: str | Path) -> None:
    """Write profiles to CSV with columns in ``PROFILE_FIELDS`` order; ``None`` becomes empty."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PROFILE_FIELDS)
        writer.writeheader()
        for p in profiles:
            writer.writerow({k: ("" if v is None else v) for k, v in vars(p).items()})
