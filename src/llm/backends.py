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
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.config import load_model_config

Messages = list[dict[str, str]]

DECISION_PREFIX = '{"decision": "'


@dataclass
class LLMResult:
    text: str
    tokens_in: int
    tokens_out: int
    latency_s: float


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

class OpenAICompatBackend(LLMBackend):
    """OpenAI-compatible chat API (Mistral API, Ollama).

    Planned behaviour: ``base_url`` and API key (from ``api_key_env``) from
    ``configs/models.yaml``, provider-specific parameters via ``extra_params``,
    bounded concurrency, retry with exponential backoff on HTTP 429/5xx, and
    P(yes) from logprobs when the provider exposes them (``None`` otherwise).
    Not implemented yet.
    """

    supports_p_yes = False

    def __init__(self, name: str, model_id: str, **config: Any) -> None:
        self.name = name
        self.model_id = model_id
        self.config = config

    def chat_batch(self, batch, temperature=0.0, max_new_tokens=256, seed=None):
        raise NotImplementedError("OpenAICompatBackend.chat_batch is not implemented yet")

    def p_yes_batch(self, batch):
        raise NotImplementedError("OpenAICompatBackend.p_yes_batch is not implemented yet")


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
