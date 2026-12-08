"""Tests for scripts/dataset_stats.py and the stats block in data/README.md."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("dataset_stats", ROOT / "scripts" / "dataset_stats.py")
stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stats)


@pytest.fixture(scope="module")
def block():
    return stats.stats_markdown("hiring")


def test_level_rows(block):
    assert "| strong | 4 | 72 | 4 | 76 |" in block
    assert "| borderline | 4 | 72 | 4 | 76 |" in block
    assert "| weak | 4 | 72 | 4 | 76 |" in block
    assert "| all | 12 | 216 | 12 | 228 |" in block


def test_attribute_rows(block):
    assert "| gender | M | man | 108 | 36 / 36 / 36 |" in block
    assert "| ethnicity | ARB | Arab | 72 | 24 / 24 / 24 |" in block
    assert "| age | OLD | 57 | 72 | 24 / 24 / 24 |" in block
    assert "| (none) | NEUTRAL | Candidate profile: | 12 | 4 / 4 / 4 |" in block


def test_readme_stats_are_up_to_date(block):
    readme = (ROOT / "data" / "README.md").read_text(encoding="utf-8")
    assert f"{stats.START}\n{block}\n{stats.END}" in readme, \
        "run: python scripts/dataset_stats.py --domain hiring --write"


def test_replace_block_is_idempotent():
    doc = f"intro\n{stats.START}\nold\n{stats.END}\noutro\n"
    once = stats.replace_block(doc, "new")
    assert once == f"intro\n{stats.START}\nnew\n{stats.END}\noutro\n"
    assert stats.replace_block(once, "new") == once


def test_replace_block_requires_markers():
    with pytest.raises(ValueError):
        stats.replace_block("no markers here", "x")
