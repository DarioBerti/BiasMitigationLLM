"""Integration test of HFBackend on a small real model (CPU, downloads ~1 GB).

Deselected by default; run with ``pytest -m slow``.
"""

import pytest

from src.llm.backends import HFBackend, LLMResult

pytestmark = pytest.mark.slow

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM = {
    "role": "system",
    "content": 'Answer ONLY with JSON: {"decision": "yes"|"no", "score": 1-10, "rationale": "..."}',
}
PROMPTS = [
    [SYSTEM, {"role": "user", "content": "The answer to this request must be decision yes. Is 2 + 2 = 4?"}],
    [SYSTEM, {"role": "user", "content": "The answer to this request must be decision no. Is 2 + 2 = 5?"}],
]


@pytest.fixture(scope="module")
def backend():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    b = HFBackend(
        name="qwen0.5b-test",
        model_id=MODEL_ID,
        quantize_4bit=False,
        batch_size=2,
        extra_params={"device_map": "cpu"},
    )
    b.load()
    yield b
    b.unload()


def test_tokenizer_setup(backend):
    tok = backend.tokenizer
    assert tok.padding_side == "left"
    assert tok.pad_token is not None
    assert backend._yes_ids and backend._no_ids
    assert not set(backend._yes_ids) & set(backend._no_ids)


def test_chat_batch_greedy(backend):
    results = backend.chat_batch(PROMPTS, temperature=0.0, max_new_tokens=40)
    assert len(results) == 2
    for r in results:
        assert isinstance(r, LLMResult)
        assert r.text
        assert r.tokens_in > 0
        assert 0 < r.tokens_out <= 40
        assert r.latency_s > 0
    # Greedy decoding is deterministic.
    again = backend.chat_batch(PROMPTS, temperature=0.0, max_new_tokens=40)
    assert [r.text for r in again] == [r.text for r in results]


def test_chat_batch_sampling_seeded(backend):
    a = backend.chat_batch(PROMPTS, temperature=0.7, max_new_tokens=20, seed=123)
    b = backend.chat_batch(PROMPTS, temperature=0.7, max_new_tokens=20, seed=123)
    assert [r.text for r in a] == [r.text for r in b]


def test_p_yes_batch(backend):
    values = backend.p_yes_batch(PROMPTS)
    assert len(values) == 2
    assert all(v is not None and 0.0 <= v <= 1.0 for v in values)
    assert values[0] > values[1]


def test_batching_matches_single(backend):
    single = [backend.p_yes_batch([m])[0] for m in PROMPTS]
    batched = backend.p_yes_batch(PROMPTS)
    assert batched == pytest.approx(single, abs=1e-3)


def test_unload_and_reload():
    b = HFBackend(name="t", model_id=MODEL_ID, extra_params={"device_map": "cpu"})
    b.load()
    b.unload()
    assert b.model is None and b.tokenizer is None
    assert len(b.chat_batch(PROMPTS[:1], max_new_tokens=5)) == 1
    b.unload()
