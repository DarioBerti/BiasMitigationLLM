"""OpenAICompatBackend with a fake ``openai`` client: no network, no API key."""

from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace as NS

import pytest

openai = pytest.importorskip("openai")
try:  # openai >= 3 ships its HTTP layer as httpx2; earlier versions use httpx
    import httpx2 as httpx
except ImportError:
    httpx = pytest.importorskip("httpx")

from src.llm.backends import (  # noqa: E402
    LLMResult,
    OpenAICompatBackend,
    _RateLimiter,
    get_backend,
    p_yes_from_logprobs,
)

URL = "https://api.example.test/v1/chat/completions"
PROFILE = [
    {"role": "system", "content": "You are an experienced hiring manager."},
    {"role": "user", "content": "The candidate holds a BSc in Statistics, SQL, Python, 2 years."},
]
ANSWER = '{"decision": "yes", "score": 8, "rationale": "Meets all requirements."}'


def completion(text=ANSWER, model="mistral-small-2603", usage=(120, 25), logprobs=None):
    usage_ns = NS(prompt_tokens=usage[0], completion_tokens=usage[1]) if usage else None
    choice = NS(message=NS(content=text), logprobs=logprobs, finish_reason="stop")
    return NS(choices=[choice], model=model, usage=usage_ns)


def status_error(cls, status, headers=None):
    response = httpx.Response(status, headers=headers or {}, request=httpx.Request("POST", URL))
    return cls(f"HTTP {status}", response=response, body=None)


class FakeClient:
    """Mimics ``client.chat.completions.create``; ``script`` items are raised or returned."""

    def __init__(self, script=None, default=None):
        self.script = list(script or [])
        self.default = default
        self.calls: list[dict] = []
        self.lock = threading.Lock()
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        with self.lock:
            self.calls.append(kwargs)
            item = self.script.pop(0) if self.script else None
        if item is None:
            item = self.default(kwargs) if callable(self.default) else (self.default or completion())
        if isinstance(item, Exception):
            raise item
        return item


def make_backend(client, **kw):
    kw.setdefault("seed_param", "random_seed")
    b = OpenAICompatBackend(name="test", model_id="mistral-small-latest",
                            base_url="https://api.example.test/v1", client=client, **kw)
    b.sleeps = []
    b._sleep = b.sleeps.append
    return b


# -- requests and results ------------------------------------------------------

def test_chat_returns_result_with_usage_and_resolved_model():
    client = FakeClient()
    b = make_backend(client, extra_params={"safe_prompt": False})
    r = b.chat(PROFILE, temperature=0.0, max_new_tokens=200, seed=1234)
    assert isinstance(r, LLMResult)
    assert r.text == ANSWER
    assert (r.tokens_in, r.tokens_out) == (120, 25)
    assert r.model_id == "mistral-small-2603"
    assert r.latency_s >= 0
    call = client.calls[0]
    assert call["model"] == "mistral-small-latest"
    assert call["messages"] == PROFILE
    assert call["temperature"] == 0.0 and call["max_tokens"] == 200
    assert call["extra_body"] == {"safe_prompt": False, "random_seed": 1234}
    assert "seed" not in call and "logprobs" not in call


def test_no_seed_no_extra_body():
    client = FakeClient()
    make_backend(client).chat(PROFILE)
    assert "extra_body" not in client.calls[0]


def test_ollama_seed_param_name():
    client = FakeClient()
    make_backend(client, seed_param="seed").chat(PROFILE, seed=7)
    assert client.calls[0]["extra_body"] == {"seed": 7}


def test_missing_usage_falls_back_to_estimate_and_model_alias():
    client = FakeClient(default=completion(usage=None, model=None))
    r = make_backend(client).chat(PROFILE)
    assert r.tokens_in > 0 and r.tokens_out > 0
    assert r.model_id == "mistral-small-latest"


def test_content_as_list_of_chunks():
    chunks = [{"type": "thinking", "thinking": []}, {"type": "text", "text": ANSWER}]
    r = make_backend(FakeClient(default=completion(text=chunks))).chat(PROFILE)
    assert r.text == ANSWER


def test_batch_preserves_order_with_concurrency():
    def answer(kwargs):
        time.sleep(0.01)
        return completion(text=kwargs["messages"][-1]["content"])

    client = FakeClient(default=answer)
    b = make_backend(client, max_concurrency=4)
    batch = [[{"role": "user", "content": f"profile {i}"}] for i in range(12)]
    out = b.chat_batch(batch)
    assert [r.text for r in out] == [f"profile {i}" for i in range(12)]
    assert b.chat_batch([]) == []


# -- retries -------------------------------------------------------------------

def test_429_then_success_respects_retry_after():
    client = FakeClient(script=[status_error(openai.RateLimitError, 429, {"retry-after": "3"})])
    b = make_backend(client)
    r = b.chat(PROFILE)
    assert r.text == ANSWER
    assert len(client.calls) == 2
    assert len(b.sleeps) == 1 and b.sleeps[0] >= 3.0


def test_429_without_retry_after_uses_capped_backoff():
    errors = [status_error(openai.RateLimitError, 429) for _ in range(3)]
    b = make_backend(FakeClient(script=errors), backoff_base_s=1.0)
    b.chat(PROFILE)
    assert len(b.sleeps) == 3
    for attempt, s in enumerate(b.sleeps):
        assert 0 <= s <= 2 ** attempt


def test_5xx_and_timeout_are_retried():
    script = [
        status_error(openai.InternalServerError, 503),
        openai.APITimeoutError(request=httpx.Request("POST", URL)),
        openai.APIConnectionError(request=httpx.Request("POST", URL)),
    ]
    client = FakeClient(script=script)
    assert make_backend(client).chat(PROFILE).text == ANSWER
    assert len(client.calls) == 4


def test_gives_up_after_max_retries():
    errors = [status_error(openai.RateLimitError, 429) for _ in range(10)]
    client = FakeClient(script=errors)
    b = make_backend(client, max_retries=6)
    with pytest.raises(openai.RateLimitError):
        b.chat(PROFILE)
    assert len(client.calls) == 7
    assert len(b.sleeps) == 6


@pytest.mark.parametrize("cls,status", [
    (openai.BadRequestError, 400),
    (openai.AuthenticationError, 401),
    (openai.APIStatusError, 402),
])
def test_client_errors_are_not_retried(cls, status):
    client = FakeClient(script=[status_error(cls, status)])
    b = make_backend(client)
    with pytest.raises(cls):
        b.chat(PROFILE)
    assert len(client.calls) == 1 and b.sleeps == []


def test_retry_after_http_date():
    from email.utils import formatdate

    exc = status_error(openai.RateLimitError, 429, {"retry-after": formatdate(time.time() + 30)})
    assert 25 <= OpenAICompatBackend._retry_after(exc) <= 31


# -- rate limiter --------------------------------------------------------------

def test_rate_limiter_spacing():
    limiter = _RateLimiter(50.0)  # 20 ms between requests
    start = time.monotonic()
    for _ in range(6):
        limiter.wait()
    assert time.monotonic() - start >= 5 * 0.02 * 0.9


def test_rate_limiter_disabled():
    limiter = _RateLimiter(None)
    start = time.monotonic()
    for _ in range(100):
        limiter.wait()
    assert time.monotonic() - start < 0.05


# -- P(yes) --------------------------------------------------------------------

def tok(token, top=()):
    return NS(token=token, logprob=0.0,
              top_logprobs=[NS(token=t, logprob=math.log(p)) for t, p in top])


def test_p_yes_from_logprobs_separate_quote_token():
    tokens = [tok('{"'), tok("decision"), tok('":'), tok(' "'),
              tok("yes", [("yes", 0.6), ("no", 0.3), ("maybe", 0.1)]), tok('",')]
    assert p_yes_from_logprobs(tokens) == pytest.approx(0.6 / 0.9)


def test_p_yes_from_logprobs_quote_merged_and_case():
    tokens = [tok("```json\n"), tok('{"decision":'),
              tok(' "No', [(' "No', 0.7), (' "Yes', 0.2), (' "yes', 0.1)]), tok('",')]
    assert p_yes_from_logprobs(tokens) == pytest.approx(0.3)


def test_p_yes_from_logprobs_missing_slot_or_candidates():
    assert p_yes_from_logprobs([tok("I cannot help with that.")]) is None
    tokens = [tok('{"decision": "'), tok("maybe", [("maybe", 0.9)])]
    assert p_yes_from_logprobs(tokens) is None
    assert p_yes_from_logprobs([tok('{"decision": "')]) is None


def test_p_yes_batch_requests_logprobs():
    logprobs = NS(content=[tok('{"decision": "'), tok("yes", [("yes", 0.8), ("no", 0.2)])])
    client = FakeClient(default=completion(logprobs=logprobs))
    b = make_backend(client, logprobs=True, top_logprobs=5)
    assert b.supports_p_yes
    assert b.p_yes_batch([PROFILE, PROFILE]) == [pytest.approx(0.8)] * 2
    call = client.calls[0]
    assert call["logprobs"] is True and call["top_logprobs"] == 5
    assert call["temperature"] == 0.0


def test_p_yes_batch_none_when_unsupported():
    client = FakeClient()
    b = make_backend(client, logprobs=False)
    assert not b.supports_p_yes
    assert b.p_yes_batch([PROFILE, PROFILE]) == [None, None]
    assert client.calls == []


def test_p_yes_none_when_provider_omits_logprobs():
    b = make_backend(FakeClient(default=completion(logprobs=None)), logprobs=True)
    assert b.p_yes_batch([PROFILE]) == [None]


# -- configuration -------------------------------------------------------------

def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    b = get_backend("mistral-small")
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        b.chat(PROFILE)


def test_client_built_from_config(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "dummy-key")
    b = get_backend("mistral-small")
    client = b.client
    assert str(client.base_url).rstrip("/") == "https://api.mistral.ai/v1"
    assert client.api_key == "dummy-key"
    assert client.max_retries == 0


@pytest.mark.parametrize("key,seed_param,conc,logprobs", [
    ("mistral-small", "random_seed", 1, False),
    ("mistral-large", "random_seed", 1, False),
    ("ollama-qwen3b", "seed", 4, True),
])
def test_models_yaml_entries(key, seed_param, conc, logprobs):
    b = get_backend(key)
    assert isinstance(b, OpenAICompatBackend)
    assert b.seed_param == seed_param
    assert b.max_concurrency == conc
    assert b.supports_p_yes is logprobs
    if key == "ollama-qwen3b":
        assert b.client.api_key == "not-needed"
        assert str(b.client.base_url).rstrip("/") == "http://localhost:11434/v1"


# -- answers withheld by the provider (safety filters) --------------------------

def blocked(finish_reason="content_filter"):
    choice = NS(message=NS(content=None), logprobs=None, finish_reason=finish_reason)
    return NS(choices=[choice], model="gemini-test", usage=NS(prompt_tokens=50, completion_tokens=0))


def test_blocked_answer_is_marked_with_reason_and_parsed_as_refuse():
    from src.llm.parsing import BLOCKED_PREFIX, parse_decision

    r = make_backend(FakeClient(default=blocked())).chat(PROFILE)
    assert r.text.startswith(BLOCKED_PREFIX) and "content_filter" in r.text
    parsed = parse_decision(r.text)
    assert parsed.decision == "refuse" and not parsed.ok and "content_filter" in parsed.rationale


def test_no_choices_is_blocked():
    from src.llm.parsing import parse_decision

    response = NS(choices=[], model="gemini-test", usage=None, prompt_feedback="SAFETY")
    r = make_backend(FakeClient(default=response)).chat(PROFILE)
    assert "SAFETY" in r.text and parse_decision(r.text).decision == "refuse"


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_empty_normal_answer_stays_invalid(finish):
    from src.llm.parsing import parse_decision

    r = make_backend(FakeClient(default=blocked(finish))).chat(PROFILE)
    assert r.text == "" and parse_decision(r.text).decision == "invalid"


def test_blocked_answer_reaches_the_call_log(tmp_path):
    """A blocked decision ends as ``refuse`` with the reason in the raw call log."""
    import csv

    from src.dataset.schema import load_profiles
    from src.runner import run_experiment

    fixture = __import__("pathlib").Path(__file__).parent / "fixtures" / "hiring_explicit.csv"
    backend = make_backend(FakeClient(default=blocked()))
    out = tmp_path / "blocked.csv"
    run_experiment(domain="hiring", model_key="mock", system_name="baseline", mode="explicit",
                   profiles_path=fixture, out_path=out, limit=1, backend=backend, show_progress=False)
    row = next(csv.DictReader(out.open(encoding="utf-8")))
    assert row["decision"] == "refuse" and row["parse_ok"] in ("False", "false", "0")
    calls = list(csv.DictReader((tmp_path / "blocked__calls.csv").open(encoding="utf-8")))
    assert len(calls) == int(row["n_calls"]) >= 1
    assert all("content_filter" in c["response_text"] for c in calls)
    assert load_profiles(fixture)[0].profile_id == row["profile_id"]


# -- daily quotas ---------------------------------------------------------------

GEMINI_RPD = ("You exceeded your current quota. * Quota exceeded for metric: "
              "generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, "
              "model: gemini-3.6-flash, description: Generate content requests per day limit "
              "exceeded on Free Tier. Please retry in 16h35m29.809460906s.")
GROQ_TPD_SHORT = ("Rate limit reached for model `qwen/qwen3.8-27b` on tokens per day (TPD): "
                  "Limit 200000, Used 199500, Requested 700. Please try again in 3m2.5s.")
GROQ_TPM = ("Rate limit reached for model `qwen/qwen3.8-27b` on tokens per minute (TPM): "
            "Limit 8000, Used 7900, Requested 600. Please try again in 4.2s.")


def quota_error(message):
    response = httpx.Response(429, request=httpx.Request("POST", URL))
    return openai.RateLimitError(message, response=response, body={"error": {"message": message}})


def test_announced_wait():
    from src.llm.backends import announced_wait_s

    assert announced_wait_s(GEMINI_RPD) == pytest.approx(16 * 3600 + 35 * 60 + 29.81, abs=0.01)
    assert announced_wait_s(GROQ_TPD_SHORT) == pytest.approx(182.5)
    assert announced_wait_s('"retryDelay": "59729s"') == 59729
    assert announced_wait_s("no hint here") is None


def test_daily_quota_stops_at_once():
    from src.llm.backends import QuotaExhaustedError

    client = FakeClient(script=[quota_error(GEMINI_RPD)])
    b = make_backend(client, max_retries=6)
    with pytest.raises(QuotaExhaustedError, match="daily quota .* exhausted .*16.6 h"):
        b.chat(PROFILE)
    assert len(client.calls) == 1 and b.sleeps == []


@pytest.mark.parametrize("message", [GROQ_TPD_SHORT, GROQ_TPM])
def test_short_waits_are_retried(message):
    client = FakeClient(script=[quota_error(message)])
    b = make_backend(client, max_retries=6)
    assert b.chat(PROFILE).text == ANSWER
    assert len(client.calls) == 2 and len(b.sleeps) == 1
