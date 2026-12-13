"""scripts/run.py: API keys are loaded from the repository's .env file."""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run as run_script  # noqa: E402


def test_load_env_reads_repo_dotenv(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("GROQ_API_KEY=from-dotenv\n", encoding="utf-8")
    monkeypatch.setattr(run_script, "REPO", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "placeholder")  # restored on teardown
    monkeypatch.delenv("GROQ_API_KEY")
    run_script.load_env()
    assert os.environ.get("GROQ_API_KEY") == "from-dotenv"


def test_load_env_does_not_override_existing(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("GROQ_API_KEY=from-dotenv\n", encoding="utf-8")
    monkeypatch.setattr(run_script, "REPO", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "from-shell")
    run_script.load_env()
    assert os.environ.get("GROQ_API_KEY") == "from-shell"


def test_main_loads_env_before_running(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("GROQ_API_KEY=from-dotenv\n", encoding="utf-8")
    monkeypatch.setattr(run_script, "REPO", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "placeholder")  # restored on teardown
    monkeypatch.delenv("GROQ_API_KEY")
    seen = {}

    def fake_run(**kwargs):
        seen["key"] = os.environ.get("GROQ_API_KEY")
        raise SystemExit(0)

    monkeypatch.setattr(run_script, "run_experiment", fake_run)
    try:
        run_script.main(["--model", "mock"])
    except SystemExit:
        pass
    assert seen["key"] == "from-dotenv"
