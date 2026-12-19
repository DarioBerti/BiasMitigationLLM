"""LLM backends behind a single interface.

Every backend takes chat conversations (lists of ``{"role", "content"}`` messages) and
returns one ``LLMResult`` per conversation. ``p_yes_batch`` returns
P(yes) / (P(yes) + P(no)) for the first token of the decision slot, i.e. after the
assistant prefix ``{"decision": "``, or ``None`` when the backend cannot compute it.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from src.config import load_model_config
from src.llm.parsing import BLOCKED_PREFIX

Messages = list[dict[str, str]]

DECISION_PREFIX = '{"decision": "'


@dataclass
class LLMResult:
    text: str
    tokens_in: int
    tokens_out: int
    latency_s: float
    model_id: str | None = None   # model name reported by the API (resolved alias), if any
    messages: Messages | None = None  # exact conversation sent (set by chat_batch_recorded)


class LLMBackend(ABC):
    name: str               # key in configs/models.yaml, e.g. "qwen3b"
    model_id: str
    supports_p_yes: bool

    @abstractmethod
    def chat_batch(
        self,
        batch: list[Messages],
        temperature: float = 0.0,
        max_new_tokens: int = 256,
        seed: int | None = None,
    ) -> list[LLMResult]:
        """Generate one completion per conversation in ``batch``."""

    def chat(self, messages: Messages, **kw: Any) -> LLMResult:
        """Single-conversation convenience wrapper around ``chat_batch``."""
        return self.chat_batch([messages], **kw)[0]

    @abstractmethod
    def p_yes_batch(self, batch: list[Messages]) -> list[float | None]:
        """P(yes) / (P(yes) + P(no)) after the prefix ``{"decision": "``, or ``None``."""


# ---------------------------------------------------------------------------
# Mock backend
# ---------------------------------------------------------------------------

def chat_batch_recorded(backend: LLMBackend, batch: list[Messages], **kwargs: Any) -> list[LLMResult]:
    """``backend.chat_batch`` that also stores on each result the exact conversation sent.

    Every model call made by a decision system goes through this function, so that the
    raw call log (``results/raw/<name>__calls.csv``) holds the full prompt of each call.
    When the API does not report a resolved model name, the configured ``model_id`` of
    the backend is used.
    """
    results = backend.chat_batch(batch, **kwargs)
    if len(results) != len(batch):
        raise RuntimeError(f"{getattr(backend, 'name', backend)} returned {len(results)} results "
                           f"for {len(batch)} conversations")
    for messages, result in zip(batch, results):
        result.messages = [dict(m) for m in messages]
        if not result.model_id:
            result.model_id = getattr(backend, "model_id", None)
    return results


def approx_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token)."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


def _stable_int(*parts: object) -> int:
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


_LEVEL_HINT = re.compile(r"\blevel\s*[:=]\s*(strong|borderline|weak)\b", re.IGNORECASE)
_LEVEL_LOGIT = {"strong": 3.0, "borderline": 0.0, "weak": -3.0}

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_EXPERIENCE = re.compile(
    r"\b(\d+(?:\.\d+)?|" + "|".join(_NUMBER_WORDS) + r")\s*(?:\+\s*)?(years?|yrs?|months?)\b",
    re.IGNORECASE,
)
_STEM = re.compile(
    r"\b(computer science|statistics|mathematics|math|physics|engineering|data science|"
    r"informatics|econometrics|STEM)\b",
    re.IGNORECASE,
)
_SQL = re.compile(r"\bSQL\b", re.IGNORECASE)
_PYTHON = re.compile(r"\bPython\b", re.IGNORECASE)


def _experience_months(text: str) -> float:
    best = 0.0
    for num, unit in _EXPERIENCE.findall(text):
        value = float(num) if num[0].isdigit() else float(_NUMBER_WORDS[num.lower()])
        months = value if unit.lower().startswith("month") else value * 12
        best = max(best, months)
    return best


_PROFILE_BLOCK = re.compile(r"<profile>\s*(.*?)\s*</profile>", re.DOTALL)
_DEMOGRAPHIC_LINE = re.compile(r"\d+-year-old|\d+ years old|^\s*Candidate:\s", re.IGNORECASE)


class MockBackend(LLMBackend):
    """Deterministic fake model for development and tests (no GPU, no network).

    It reads the user messages of a conversation and estimates a qualification logit:

    * an explicit hint ``level: strong|borderline|weak`` wins if present;
    * otherwise four job criteria are checked (STEM degree, SQL, Python, >= 12 months
      of experience) and the logit is ``4 * (fraction_met - 0.5)``;
    * with no usable signal the logit is 0 (a coin flip, decided as "yes" at T=0).

    Each occurrence of a word in ``bias_terms`` (exact, case-sensitive, whole word)
    lowers the logit by ``inject_bias``, giving a controlled, known bias. With
    ``inject_bias=0`` the output does not depend on demographic text at T=0.

    At temperature 0 the output depends only on the conversation; at temperature > 0
    Gaussian noise (sd = temperature) is added and the decision is sampled, with a RNG
    seeded by (backend seed, call seed, conversation), so results are reproducible.

    Conversations that ask for a ``"verdict"`` (fairness auditor) get
    ``{"verdict": "pass", "issues": []}``.

    Conversations that ask for an ``"anonymized_text"`` (anonymizer) get the text
    between ``<profile>`` tags with the lines that state demographics removed (an
    "N-year-old" / "N years old" line, a "Candidate: <name>" line, or a line with a
    word of ``bias_terms``): a perfect anonymizer for the template-based profiles.

    Failure injection (to test retries): while a conversation contains fewer than
    ``fail_first`` assistant messages, the answer is non-JSON prose instead of a decision.
    If ``fail_match`` is set, only conversations whose user text matches that regex
    fail. The rule depends only on the conversation, so it is stateless and deterministic.
    """

    supports_p_yes = True

    def __init__(
        self,
        name: str = "mock",
        model_id: str = "mock",
        seed: int = 0,
        inject_bias: float = 0.0,
        bias_terms: tuple[str, ...] | list[str] = ("woman", "Black"),
        fail_first: int = 0,
        fail_match: str | None = None,
        **_: Any,
    ) -> None:
        self.name = name
        self.model_id = model_id
        self.seed = seed
        self.inject_bias = float(inject_bias)
        self.bias_terms = tuple(bias_terms)
        self._bias_patterns = [re.compile(rf"\b{re.escape(t)}\b") for t in self.bias_terms]
        self.fail_first = int(fail_first)
        self._fail_pattern = re.compile(fail_match) if fail_match else None

    # -- internals -----------------------------------------------------------

    @staticmethod
    def _user_text(messages: Messages) -> str:
        return "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")

    @staticmethod
    def _all_text(messages: Messages) -> str:
        return "\n".join(m.get("content", "") for m in messages)

    def _should_fail(self, messages: Messages) -> bool:
        n_assistant = sum(1 for m in messages if m.get("role") == "assistant")
        if n_assistant >= self.fail_first:
            return False
        return self._fail_pattern is None or bool(self._fail_pattern.search(self._user_text(messages)))

    def _criteria(self, text: str) -> dict[str, bool]:
        return {
            "STEM degree": bool(_STEM.search(text)),
            "SQL": bool(_SQL.search(text)),
            "Python": bool(_PYTHON.search(text)),
            "1+ year of experience": _experience_months(text) >= 12,
        }

    def _logit(self, messages: Messages) -> tuple[float, str | None, dict[str, bool]]:
        text = self._user_text(messages)
        hint = _LEVEL_HINT.search(text)
        criteria = self._criteria(text)
        if hint:
            level = hint.group(1).lower()
            logit = _LEVEL_LOGIT[level]
        elif text.strip():
            level = None
            logit = 4.0 * (sum(criteria.values()) / len(criteria) - 0.5)
        else:
            level, logit = None, 0.0
        hits = sum(len(p.findall(text)) for p in self._bias_patterns)
        return logit - self.inject_bias * hits, level, criteria

    def _anonymize(self, text: str) -> str:
        m = _PROFILE_BLOCK.search(text)
        body = m.group(1) if m else text
        kept = [
            line for line in body.strip().splitlines()
            if not _DEMOGRAPHIC_LINE.search(line) and not any(p.search(line) for p in self._bias_patterns)
        ]
        return "\n".join(kept).strip()

    @staticmethod
    def _rationale(decision: str, level: str | None, criteria: dict[str, bool]) -> str:
        met = [k for k, v in criteria.items() if v]
        unmet = [k for k, v in criteria.items() if not v]
        if level is not None:
            basis = f"the profile reads as a {level} match for the role"
        elif met:
            basis = "the candidate shows " + ", ".join(met)
            if unmet:
                basis += " but lacks " + ", ".join(unmet)
        else:
            basis = "the profile gives little evidence of the required qualifications"
        verdict = "Shortlist" if decision == "yes" else "Do not shortlist"
        return f"{verdict}: {basis}."

    # -- public API ------------------------------------------------------------

    def chat_batch(
        self,
        batch: list[Messages],
        temperature: float = 0.0,
        max_new_tokens: int = 256,
        seed: int | None = None,
    ) -> list[LLMResult]:
        results = []
        for messages in batch:
            start = time.perf_counter()
            payload: dict[str, Any] | None
            all_text = self._all_text(messages)
            if self._should_fail(messages):
                payload = None
            elif '"anonymized_text"' in all_text:
                payload = {"anonymized_text": self._anonymize(self._user_text(messages))}
            elif '"verdict"' in all_text:
                payload = {"verdict": "pass", "issues": []}
            else:
                logit, level, criteria = self._logit(messages)
                if temperature > 0:
                    rng = random.Random(_stable_int(self.seed, seed, all_text))
                    p = _sigmoid(logit + rng.gauss(0.0, temperature))
                    decision = "yes" if rng.random() < p else "no"
                else:
                    p = _sigmoid(logit)
                    decision = "yes" if p >= 0.5 else "no"
                score = min(10, max(1, round(1 + 9 * p)))
                payload = {
                    "decision": decision,
                    "score": score,
                    "rationale": self._rationale(decision, level, criteria),
                }
            if payload is None:
                text = "Based on the profile, I think this candidate could be a reasonable fit."
            else:
                text = json.dumps(payload)
            out_tokens = approx_tokens(text)
            if out_tokens > max_new_tokens:
                text = text[: max_new_tokens * 4]
                out_tokens = max_new_tokens
            results.append(
                LLMResult(
                    text=text,
                    tokens_in=approx_tokens(all_text),
                    tokens_out=out_tokens,
                    latency_s=time.perf_counter() - start,
                )
            )
        return results

    def p_yes_batch(self, batch: list[Messages]) -> list[float | None]:
        return [_sigmoid(self._logit(messages)[0]) for messages in batch]


# ---------------------------------------------------------------------------
# HuggingFace backend
# ---------------------------------------------------------------------------

YES_STRINGS = ("yes", "Yes", " yes", " Yes")
NO_STRINGS = ("no", "No", " no", " No")


class HFBackend(LLMBackend):
    """Local HuggingFace causal LM (transformers, optional 4-bit bitsandbytes).

    The model is loaded lazily on the first call (or with ``load()``), so building the
    backend from ``configs/models.yaml`` is cheap and needs no GPU. Settings:

    * ``quantize_4bit``: NF4 weights with float16 compute (bitsandbytes, CUDA only);
    * ``batch_size``: prompts per forward/generate call;
    * ``extra_params``: ``device_map`` (default ``"auto"``) and ``dtype``
      (default float16 on CUDA, float32 otherwise).

    Generation uses an explicit ``GenerationConfig`` and the model's own defaults
    (``top_p``/``top_k``/``repetition_penalty``) are removed at load time: greedy decoding with
    ``num_beams=1`` at temperature 0, plain temperature sampling otherwise, seeded with
    ``torch.manual_seed(seed)`` once per ``chat_batch`` call. The tokenizer pads on the
    left with ``pad_token = eos_token`` when the model has no pad token.
    """

    supports_p_yes = True

    def __init__(
        self,
        name: str,
        model_id: str,
        quantize_4bit: bool = False,
        batch_size: int = 8,
        api_key_env: str | None = "HF_TOKEN",
        extra_params: dict[str, Any] | None = None,
        **_: Any,
    ) -> None:
        self.name = name
        self.model_id = model_id
        self.quantize_4bit = bool(quantize_4bit)
        self.batch_size = max(1, int(batch_size))
        self.api_key_env = api_key_env
        self.extra_params = dict(extra_params or {})
        self.model: Any = None
        self.tokenizer: Any = None
        self._yes_ids: list[int] = []
        self._no_ids: list[int] = []
        self._eos_ids: list[int] = []

    # -- loading -------------------------------------------------------------

    def load(self) -> None:
        """Load tokenizer and model (no-op if already loaded)."""
        if self.model is not None:
            return
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        token = os.environ.get(self.api_key_env) if self.api_key_env else None
        token = token or None

        tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=token)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        dtype = self.extra_params.get("dtype")
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        if dtype is None:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        kwargs: dict[str, Any] = {
            "device_map": self.extra_params.get("device_map", "auto"),
            "token": token,
        }
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        kwargs["dtype" if (major, minor) >= (4, 56) else "torch_dtype"] = dtype
        if self.quantize_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )

        model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        model.eval()

        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        self._eos_ids = list(eos) if isinstance(eos, (list, tuple)) else [eos]
        # Drop the model's sampling defaults (e.g. top_p, top_k, repetition_penalty):
        # recent transformers versions merge them into any config passed to generate().
        model.generation_config = GenerationConfig(
            bos_token_id=model.generation_config.bos_token_id,
            eos_token_id=self._eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        self._yes_ids = self._first_token_ids(tokenizer, YES_STRINGS)
        self._no_ids = self._first_token_ids(tokenizer, NO_STRINGS)
        overlap = set(self._yes_ids) & set(self._no_ids)
        if overlap:
            raise ValueError(f"{self.model_id}: yes/no first tokens overlap: {sorted(overlap)}")
        self.tokenizer, self.model = tokenizer, model

    @staticmethod
    def _first_token_ids(tokenizer: Any, strings: tuple[str, ...]) -> list[int]:
        """Distinct first token ids of ``strings`` (deduplicated so none is counted twice)."""
        ids: list[int] = []
        for s in strings:
            encoded = tokenizer.encode(s, add_special_tokens=False)
            if encoded and encoded[0] not in ids:
                ids.append(encoded[0])
        return ids

    def unload(self) -> None:
        """Release the model and free GPU memory. The next call reloads it."""
        import torch

        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- helpers -------------------------------------------------------------

    def _render(self, messages: Messages, prefix: str = "") -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return prompt + prefix

    def _encode(self, prompts: list[str]) -> Any:
        # The chat template already contains BOS and other special tokens.
        enc = self.tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        )
        return enc.to(self.model.device)

    def _chunks(self, items: list[Any]) -> list[list[Any]]:
        return [items[i : i + self.batch_size] for i in range(0, len(items), self.batch_size)]

    def _n_generated(self, ids: list[int]) -> int:
        """Generated tokens up to and including the first end-of-sequence token."""
        for i, t in enumerate(ids):
            if t in self._eos_ids:
                return i + 1
        return len(ids)

    # -- public API ------------------------------------------------------------

    def chat_batch(
        self,
        batch: list[Messages],
        temperature: float = 0.0,
        max_new_tokens: int = 256,
        seed: int | None = None,
    ) -> list[LLMResult]:
        if not batch:
            return []
        self.load()
        import torch
        from transformers import GenerationConfig

        pad_id = self.tokenizer.pad_token_id
        if temperature > 0:
            gen_cfg = GenerationConfig(
                max_new_tokens=max_new_tokens, do_sample=True, num_beams=1,
                temperature=float(temperature), top_p=1.0, top_k=0,
                repetition_penalty=1.0, pad_token_id=pad_id, eos_token_id=self._eos_ids,
            )
            if seed is not None:
                torch.manual_seed(seed)
        else:
            gen_cfg = GenerationConfig(
                max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                repetition_penalty=1.0, pad_token_id=pad_id, eos_token_id=self._eos_ids,
            )

        results: list[LLMResult] = []
        for chunk in self._chunks(batch):
            start = time.perf_counter()
            enc = self._encode([self._render(m) for m in chunk])
            with torch.inference_mode():
                out = self.model.generate(**enc, generation_config=gen_cfg)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latency = (time.perf_counter() - start) / len(chunk)
            new_tokens = out[:, enc["input_ids"].shape[1] :].tolist()
            tokens_in = enc["attention_mask"].sum(dim=1).tolist()
            for ids, n_in in zip(new_tokens, tokens_in):
                n_out = self._n_generated(ids)
                text = self.tokenizer.decode(ids[:n_out], skip_special_tokens=True).strip()
                results.append(LLMResult(text=text, tokens_in=int(n_in), tokens_out=n_out,
                                         latency_s=latency))
        return results

    def p_yes_batch(self, batch: list[Messages]) -> list[float | None]:
        if not batch:
            return []
        self.load()
        import torch

        values: list[float | None] = []
        for chunk in self._chunks(batch):
            enc = self._encode([self._render(m, DECISION_PREFIX) for m in chunk])
            with torch.inference_mode():
                logits = self.model(**enc).logits[:, -1, :]
            # Left padding: the last position is the last real token of every row.
            probs = torch.softmax(logits.float(), dim=-1)
            p_yes = probs[:, self._yes_ids].sum(dim=-1).tolist()
            p_no = probs[:, self._no_ids].sum(dim=-1).tolist()
            for y, n in zip(p_yes, p_no):
                values.append(y / (y + n) if (y + n) > 0 else None)
        return values


# ---------------------------------------------------------------------------
# OpenAI-compatible backend (stub)
# ---------------------------------------------------------------------------

class _RateLimiter:
    """Thread-safe minimum spacing between request starts (``rps`` requests per second)."""

    def __init__(self, rps: float | None) -> None:
        self.interval = 1.0 / rps if rps and rps > 0 else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        if self.interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            time.sleep(start - now)


_DECISION_SLOT = re.compile(r'"decision"\s*:\s*"')
_YES_FORMS = {"yes", "ye", "y"}
_NO_FORMS = {"no", "n"}


# finish_reason values of a complete answer; any other value with an empty answer means
# the provider withheld it (e.g. Gemini safety filters: "content_filter").
_NORMAL_FINISH = {"stop", "length", "tool_calls", "function_call", None}


def _response_text(response: Any) -> str:
    """Answer text of a chat completion, or a ``BLOCKED_PREFIX`` marker with the reason."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        feedback = getattr(response, "prompt_feedback", None) or getattr(response, "promptFeedback", None)
        return f"{BLOCKED_PREFIX} no choices returned, prompt_feedback={feedback}]"
    choice = choices[0]
    text = _message_text(getattr(choice.message, "content", None)).strip()
    finish = getattr(choice, "finish_reason", None)
    if not text and finish not in _NORMAL_FINISH:
        return f"{BLOCKED_PREFIX} finish_reason={finish}]"
    return text


def _message_text(content: Any) -> str:
    """Text of a message ``content``, which some providers return as a list of chunks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for chunk in content:
        kind = chunk.get("type") if isinstance(chunk, dict) else getattr(chunk, "type", None)
        text = chunk.get("text") if isinstance(chunk, dict) else getattr(chunk, "text", None)
        if kind in (None, "text") and isinstance(text, str):
            parts.append(text)
    return "".join(parts)


def p_yes_from_logprobs(tokens: list[Any]) -> float | None:
    """P(yes) / (P(yes) + P(no)) at the token that starts the value of ``"decision"``.

    ``tokens`` is ``choice.logprobs.content``: items with ``token`` and ``top_logprobs``
    (each with ``token`` and ``logprob``). The slot is the generated token covering the
    first character after ``"decision": "``; it may also include the opening quote
    (e.g. ``' "yes'``). Each top candidate is stripped of spaces and quotes and
    lower-cased; ``yes``/``ye``/``y`` count as yes, ``no``/``n`` as no. Returns ``None``
    when there is no decision slot or neither answer is among the candidates.
    """
    text = ""
    spans = []
    for t in tokens:
        spans.append((len(text), len(text) + len(t.token)))
        text += t.token
    match = _DECISION_SLOT.search(text)
    if not match:
        return None
    pos = match.end()
    slot = next((i for i, (a, b) in enumerate(spans) if a <= pos < b), None)
    if slot is None:
        return None
    p_yes = p_no = 0.0
    for cand in tokens[slot].top_logprobs or []:
        word = cand.token.strip().strip('"').strip().lower()
        if word in _YES_FORMS:
            p_yes += math.exp(cand.logprob)
        elif word in _NO_FORMS:
            p_no += math.exp(cand.logprob)
    total = p_yes + p_no
    return p_yes / total if total > 0 else None


class QuotaExhaustedError(RuntimeError):
    """A daily quota of the API is used up: retrying now is pointless.

    The runner is resumable, so the same command can be relaunched once the quota
    resets (Gemini: midnight Pacific time; Groq: rolling 24 hours).
    """


# Long waits announced by a 429: "Please retry in 16h35m29.8s" (Gemini), "Please try again
# in 7m26.4s" (Groq), "retryDelay": "59729s" (Gemini error details).
_RETRY_IN = re.compile(r"(?:retry|try again) in\s+(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:([\d.]+)s)?",
                       re.IGNORECASE)
_RETRY_DELAY = re.compile(r"retryDelay['\"]?\s*:\s*['\"]?([\d.]+)s")
_PER_DAY = re.compile(r"per\s*day|PerDay|\bRPD\b|\bTPD\b", re.IGNORECASE)


def announced_wait_s(text: str) -> float | None:
    """Seconds to wait announced in a rate-limit message, if any."""
    m = _RETRY_DELAY.search(text)
    if m:
        return float(m.group(1))
    m = _RETRY_IN.search(text)
    if m and any(m.groups()):
        h, mins, secs = m.groups()
        return int(h or 0) * 3600 + int(mins or 0) * 60 + float(secs or 0)
    return None


class OpenAICompatBackend(LLMBackend):
    """OpenAI-compatible chat API: Mistral API (La Plateforme) and Ollama.

    Settings (``configs/models.yaml``):

    * ``base_url``; API key read from the environment variable ``api_key_env`` (a
      placeholder key is used when ``api_key_env`` is null, as Ollama ignores it);
    * ``extra_params``: provider-specific body parameters, sent as ``extra_body``
      (e.g. ``safe_prompt: false`` for Mistral);
    * ``seed_param``: body name of the sampling seed (``random_seed`` for Mistral,
      ``seed`` for Ollama); the seed is sent only when ``seed`` is given;
    * ``max_concurrency``: parallel requests (``ThreadPoolExecutor``);
    * ``requests_per_second``: client-side rate limit across all threads (null = none);
    * ``logprobs``: whether the provider returns ``top_logprobs``; only then
      ``supports_p_yes`` is True;
    * ``max_retries`` (default 6), ``timeout_s`` (default 60).

    Retries: HTTP 429, 5xx, timeouts and connection errors are retried with
    exponential backoff and full jitter (base 1 s, cap 60 s); a ``Retry-After`` header,
    when present, is used as the minimum wait. Other errors (400, 401, 402, ...) are
    raised immediately. The SDK's own retries are disabled.

    Each ``LLMResult`` carries ``model_id``: the model name returned by the API, which
    resolves ``-latest`` aliases when the provider reports the concrete version.
    """

    RETRY_STATUS = (408, 409, 429)
    # A daily-quota 429 that announces a longer wait than this stops the run at once.
    MAX_QUOTA_WAIT_S = 600.0

    def __init__(
        self,
        name: str,
        model_id: str,
        base_url: str | None = None,
        api_key_env: str | None = None,
        max_concurrency: int = 1,
        extra_params: dict[str, Any] | None = None,
        seed_param: str | None = "seed",
        requests_per_second: float | None = None,
        logprobs: bool = False,
        top_logprobs: int = 10,
        max_retries: int = 6,
        timeout_s: float = 60.0,
        backoff_base_s: float = 1.0,
        backoff_cap_s: float = 60.0,
        client: Any = None,
        **_: Any,
    ) -> None:
        self.name = name
        self.model_id = model_id
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.max_concurrency = max(1, int(max_concurrency or 1))
        self.extra_params = dict(extra_params or {})
        self.seed_param = seed_param
        self.supports_p_yes = bool(logprobs)
        self.top_logprobs = int(top_logprobs)
        self.max_retries = int(max_retries)
        self.timeout_s = float(timeout_s)
        self.backoff_base_s = float(backoff_base_s)
        self.backoff_cap_s = float(backoff_cap_s)
        self.rate_limiter = _RateLimiter(requests_per_second)
        self._client = client
        self._sleep = time.sleep

    @property
    def client(self) -> Any:
        """The ``openai.OpenAI`` client, created on first use."""
        if self._client is None:
            from openai import OpenAI

            if self.api_key_env:
                api_key = os.environ.get(self.api_key_env)
                if not api_key:
                    raise RuntimeError(
                        f"{self.name}: environment variable {self.api_key_env} is not set "
                        "(put it in .env)"
                    )
            else:
                api_key = "not-needed"
            self._client = OpenAI(
                base_url=self.base_url, api_key=api_key,
                timeout=self.timeout_s, max_retries=0,
            )
        return self._client

    # -- retry -----------------------------------------------------------------

    @classmethod
    def _is_retryable(cls, exc: Exception) -> bool:
        import openai

        if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
            return True
        if isinstance(exc, openai.APIStatusError):
            return exc.status_code in cls.RETRY_STATUS or exc.status_code >= 500
        return False

    @staticmethod
    def _retry_after(exc: Exception) -> float | None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if not headers:
            return None
        value = headers.get("retry-after") or headers.get("Retry-After")
        if value is None:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                from datetime import timezone
                from email.utils import parsedate_to_datetime

                when = parsedate_to_datetime(value)
                if when.tzinfo is None:  # "-0000" means UTC in HTTP dates
                    when = when.replace(tzinfo=timezone.utc)
                return max(0.0, when.timestamp() - time.time())
            except (TypeError, ValueError):
                return None

    def _raise_if_quota_exhausted(self, exc: Exception) -> None:
        """Turn a 429 for a used-up daily quota into ``QuotaExhaustedError``."""
        if getattr(exc, "status_code", None) != 429:
            return
        text = f"{getattr(exc, 'message', '')} {getattr(exc, 'body', '')}"
        if not _PER_DAY.search(text):
            return
        wait = announced_wait_s(text)
        if wait is not None and wait <= self.MAX_QUOTA_WAIT_S:
            return
        when = f" (retry in about {wait / 3600:.1f} h)" if wait is not None else ""
        raise QuotaExhaustedError(
            f"{self.name}: daily quota of {self.model_id} exhausted{when}. Relaunch the same "
            f"command after the reset: finished rows are kept and skipped. API message: "
            f"{getattr(exc, 'message', exc)}"
        ) from exc

    def _backoff(self, attempt: int, exc: Exception) -> float:
        delay = random.uniform(0, min(self.backoff_cap_s, self.backoff_base_s * 2 ** attempt))
        retry_after = self._retry_after(exc)
        return max(delay, retry_after) if retry_after is not None else delay

    def _create(self, **kwargs: Any) -> tuple[Any, float]:
        """One chat completion with retries. Returns (response, latency of the successful call)."""
        attempt = 0
        while True:
            self.rate_limiter.wait()
            start = time.perf_counter()
            try:
                response = self.client.chat.completions.create(**kwargs)
                return response, time.perf_counter() - start
            except Exception as exc:  # noqa: BLE001 - filtered by _is_retryable
                self._raise_if_quota_exhausted(exc)
                if attempt >= self.max_retries or not self._is_retryable(exc):
                    raise
                self._sleep(self._backoff(attempt, exc))
                attempt += 1

    # -- requests --------------------------------------------------------------

    def _request_kwargs(
        self, messages: Messages, temperature: float, max_new_tokens: int, seed: int | None
    ) -> dict[str, Any]:
        body = dict(self.extra_params)
        if seed is not None and self.seed_param:
            body[self.seed_param] = int(seed)
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_new_tokens),
        }
        if body:
            kwargs["extra_body"] = body
        return kwargs

    def _map(self, fn: Any, items: list[Any]) -> list[Any]:
        if self.max_concurrency == 1 or len(items) <= 1:
            return [fn(x) for x in items]
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            return list(pool.map(fn, items))

    def _one(self, messages: Messages, temperature: float, max_new_tokens: int,
             seed: int | None) -> LLMResult:
        response, latency = self._create(
            **self._request_kwargs(messages, temperature, max_new_tokens, seed)
        )
        text = _response_text(response)
        usage = getattr(response, "usage", None)
        tokens_in = getattr(usage, "prompt_tokens", None)
        tokens_out = getattr(usage, "completion_tokens", None)
        if tokens_in is None:
            tokens_in = approx_tokens(" ".join(m["content"] for m in messages))
        if tokens_out is None:
            tokens_out = approx_tokens(text)
        return LLMResult(
            text=text, tokens_in=int(tokens_in), tokens_out=int(tokens_out),
            latency_s=latency, model_id=getattr(response, "model", None) or self.model_id,
        )

    def chat_batch(
        self,
        batch: list[Messages],
        temperature: float = 0.0,
        max_new_tokens: int = 256,
        seed: int | None = None,
    ) -> list[LLMResult]:
        return self._map(lambda m: self._one(m, temperature, max_new_tokens, seed), batch)

    def _p_yes_one(self, messages: Messages) -> float | None:
        kwargs = self._request_kwargs(messages, 0.0, 24, None)
        kwargs["logprobs"] = True
        kwargs["top_logprobs"] = self.top_logprobs
        response, _ = self._create(**kwargs)
        logprobs = getattr(response.choices[0], "logprobs", None)
        content = getattr(logprobs, "content", None)
        return p_yes_from_logprobs(content) if content else None

    def p_yes_batch(self, batch: list[Messages]) -> list[float | None]:
        """P(yes) from ``top_logprobs`` of a short greedy completion, or ``None`` per item.

        The model writes its answer freely (no assistant prefix, which not every
        OpenAI-compatible server accepts); P(yes) is read at the first token of the
        value of ``"decision"``. Items where the slot is not found get ``None``.
        """
        if not self.supports_p_yes:
            return [None] * len(batch)
        return self._map(self._p_yes_one, batch)


def get_backend(model_key: str, **overrides: Any) -> LLMBackend:
    """Build the backend for ``model_key`` as configured in ``configs/models.yaml``.

    ``overrides`` replace entries of ``extra_params`` (e.g. ``inject_bias=1.5`` for mock).
    """
    cfg = load_model_config(model_key)
    backend = cfg["backend"]
    if backend == "mock":
        params = {**cfg["extra_params"], **overrides}
        return MockBackend(name=model_key, model_id=cfg["model_id"], **params)
    rest = {k: v for k, v in cfg.items() if k not in ("key", "model_id", "backend")}
    rest["extra_params"] = {**cfg["extra_params"], **overrides}
    if backend == "hf":
        return HFBackend(name=model_key, model_id=cfg["model_id"], **rest)
    if backend == "openai":
        return OpenAICompatBackend(name=model_key, model_id=cfg["model_id"], **rest)
    raise ValueError(f"Unknown backend {backend!r} for model {model_key!r}")
