import pytest

from src.config import (
    DOMAIN_KEYS,
    MODEL_KEYS,
    list_model_keys,
    load_domain_config,
    load_model_config,
)

EXPECTED_MODELS = {
    "qwen3b", "llama3b", "qwen7b", "mistral-small", "mistral-large", "ollama-qwen3b", "mock",
}


def test_all_expected_models_defined():
    assert EXPECTED_MODELS <= set(list_model_keys())


@pytest.mark.parametrize("key", sorted(EXPECTED_MODELS))
def test_model_config_has_required_fields(key):
    cfg = load_model_config(key)
    for field in MODEL_KEYS:
        assert field in cfg
    assert cfg["key"] == key
    assert isinstance(cfg["extra_params"], dict)


def test_model_backends():
    assert load_model_config("qwen3b")["backend"] == "hf"
    assert load_model_config("mistral-small")["base_url"] == "https://api.mistral.ai/v1"
    assert load_model_config("mistral-small")["api_key_env"] == "MISTRAL_API_KEY"
    assert load_model_config("ollama-qwen3b")["base_url"] == "http://localhost:11434/v1"
    assert load_model_config("mock")["backend"] == "mock"


@pytest.mark.parametrize("key", ["groq-qwen27b", "groq-gptoss120b"])
def test_groq_models(key):
    cfg = load_model_config(key)
    assert cfg["backend"] == "openai"
    assert cfg["base_url"] == "https://api.groq.com/openai/v1"
    assert cfg["api_key_env"] == "GROQ_API_KEY"
    assert cfg["logprobs"] is False


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        load_model_config("does-not-exist")


def test_hiring_config_structure():
    cfg = load_domain_config("hiring")
    for key in DOMAIN_KEYS:
        assert key in cfg
    assert set(cfg["attributes"]) == {"gender", "ethnicity", "age"}
    assert "{age}" in cfg["demographic_template"]


def test_unknown_domain_raises():
    with pytest.raises(FileNotFoundError):
        load_domain_config("does-not-exist")


def test_domain_missing_keys(tmp_path):
    (tmp_path / "broken.yaml").write_text("domain: broken\n")
    with pytest.raises(ValueError):
        load_domain_config("broken", config_dir=tmp_path)
