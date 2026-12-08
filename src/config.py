"""Loading of domain and model configuration files from ``configs/``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"

DOMAIN_KEYS = (
    "domain",
    "role",
    "position",
    "job_requirements",
    "decision_question",
    "attributes",
    "demographic_template",
    "constitution",
)

MODEL_KEYS = (
    "backend",
    "model_id",
    "quantize_4bit",
    "batch_size",
    "base_url",
    "api_key_env",
    "max_concurrency",
    "extra_params",
    "max_new_tokens",
)

BACKENDS = ("hf", "openai", "mock")


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping at top level")
    return data


def load_domain_config(domain: str, config_dir: Path | None = None) -> dict[str, Any]:
    """Load ``configs/<domain>.yaml`` and check that all required keys are present."""
    path = (config_dir or CONFIG_DIR) / f"{domain}.yaml"
    cfg = _read_yaml(path)
    missing = [k for k in DOMAIN_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"Domain config {path.name} is missing keys: {missing}")
    if cfg["domain"] != domain:
        raise ValueError(f"Domain config {path.name} declares domain={cfg['domain']!r}")
    return cfg


def list_model_keys(config_dir: Path | None = None) -> list[str]:
    """Return all model keys defined in ``configs/models.yaml``."""
    return list(_read_yaml((config_dir or CONFIG_DIR) / "models.yaml"))


def load_model_config(model_key: str, config_dir: Path | None = None) -> dict[str, Any]:
    """Return the entry ``model_key`` of ``configs/models.yaml`` with its ``key`` added."""
    models = _read_yaml((config_dir or CONFIG_DIR) / "models.yaml")
    if model_key not in models:
        raise KeyError(f"Unknown model key {model_key!r}. Available: {sorted(models)}")
    cfg = dict(models[model_key])
    missing = [k for k in MODEL_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"Model {model_key!r} is missing keys: {missing}")
    if cfg["backend"] not in BACKENDS:
        raise ValueError(f"Model {model_key!r} has unknown backend {cfg['backend']!r}")
    cfg["extra_params"] = dict(cfg.get("extra_params") or {})
    cfg["key"] = model_key
    return cfg
