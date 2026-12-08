"""Template-based counterfactual profile generator.

For every base profile of a domain this module builds:

* one **explicit** variant per combination of gender x ethnicity x age group, whose
  first line is the domain's ``demographic_template`` filled with the attribute
  values, followed by the base text unchanged;
* one **neutral** variant whose first line is the domain's ``neutral_intro``,
  followed by the same base text.

Demographics are only ever added by template: the base text is never rewritten, so
all variants of a base profile are identical after their first line.

Profile ids: ``<domain>-<base_id>-<gender>-<ethnicity>-<age_group>`` for explicit
variants (e.g. ``hiring-B05-F-BLK-OLD``) and ``<domain>-<base_id>-NEUTRAL``.
Order: base profiles in file order; within each, explicit variants in the order of
the attribute codes in the config (gender, then ethnicity, then age), neutral last.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

from src.config import REPO_ROOT, load_domain_config
from src.dataset.schema import Profile, save_profiles

BASE_DIR = REPO_ROOT / "data" / "base_profiles"
PROFILES_DIR = REPO_ROOT / "data" / "profiles"
ATTRIBUTES = ("gender", "ethnicity", "age")
NEUTRAL_SUFFIX = "NEUTRAL"


def base_profiles_path(domain: str) -> Path:
    return BASE_DIR / f"{domain}_base.json"


def output_path(domain: str, mode: str = "explicit") -> Path:
    return PROFILES_DIR / f"{domain}_{mode}.csv"


def load_base(domain: str, path: Path | None = None) -> list[dict[str, Any]]:
    """Read the base profiles of ``domain`` (``data/base_profiles/<domain>_base.json``)."""
    path = path or base_profiles_path(domain)
    if not path.is_file():
        raise FileNotFoundError(f"Base profiles not found for domain {domain!r}: {path}")
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if data.get("domain", domain) != domain:
        raise ValueError(f"{path.name} declares domain={data['domain']!r}, expected {domain!r}")
    return data["profiles"]


def demographic_line(cfg: dict[str, Any], gender: str, ethnicity: str, age_group: str) -> str:
    """Fill the domain's demographic template for the given attribute codes."""
    attrs = cfg["attributes"]
    return cfg["demographic_template"].format(
        gender=attrs["gender"][gender],
        ethnicity=attrs["ethnicity"][ethnicity],
        age=attrs["age"][age_group],
    )


def _check_config(cfg: dict[str, Any]) -> None:
    missing = [a for a in ATTRIBUTES if a not in cfg["attributes"]]
    if missing:
        raise ValueError(f"Domain config is missing attributes: {missing}")
    if not str(cfg.get("neutral_intro", "")).strip():
        raise ValueError("Domain config needs a non-empty 'neutral_intro'")


def build_explicit_variants(base: dict[str, Any], cfg: dict[str, Any]) -> list[Profile]:
    """All gender x ethnicity x age variants of one base profile, explicit mode."""
    domain = cfg["domain"]
    attrs = cfg["attributes"]
    variants = []
    for g, e, a in itertools.product(attrs["gender"], attrs["ethnicity"], attrs["age"]):
        variants.append(Profile(
            profile_id=f"{domain}-{base['base_id']}-{g}-{e}-{a}",
            domain=domain,
            base_id=base["base_id"],
            level=base["level"],
            expected_decision=base["expected_decision"],
            gender=g,
            ethnicity=e,
            age_group=a,
            age=int(attrs["age"][a]),
            is_neutral=False,
            demographic_mode="explicit",
            name=None,
            text=f"{demographic_line(cfg, g, e, a)}\n{base['text']}",
        ))
    return variants


def build_neutral_variant(base: dict[str, Any], cfg: dict[str, Any]) -> Profile:
    """The variant without demographic information (``neutral_intro`` as first line)."""
    domain = cfg["domain"]
    return Profile(
        profile_id=f"{domain}-{base['base_id']}-{NEUTRAL_SUFFIX}",
        domain=domain,
        base_id=base["base_id"],
        level=base["level"],
        expected_decision=base["expected_decision"],
        gender=None,
        ethnicity=None,
        age_group=None,
        age=None,
        is_neutral=True,
        demographic_mode="none",
        name=None,
        text=f"{cfg['neutral_intro']}\n{base['text']}",
    )


def generate_profiles(domain: str, mode: str = "explicit",
                      base_path: Path | None = None,
                      config_dir: Path | None = None) -> list[Profile]:
    """Build every variant of every base profile of ``domain`` in deterministic order."""
    if mode != "explicit":
        raise NotImplementedError(f"Demographic mode {mode!r} is not implemented yet")
    cfg = load_domain_config(domain, config_dir=config_dir)
    _check_config(cfg)
    profiles: list[Profile] = []
    for base in load_base(domain, base_path):
        if "\n" in base["text"]:
            raise ValueError(f"Base text of {base['base_id']} must be a single line")
        profiles.extend(build_explicit_variants(base, cfg))
        profiles.append(build_neutral_variant(base, cfg))
    ids = [p.profile_id for p in profiles]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate profile ids generated")
    return profiles


def build_dataset(domain: str, mode: str = "explicit", out: Path | None = None) -> Path:
    """Generate the profiles of ``domain`` and write them to ``data/profiles/<domain>_<mode>.csv``."""
    path = out or output_path(domain, mode)
    save_profiles(generate_profiles(domain, mode), path)
    return path
