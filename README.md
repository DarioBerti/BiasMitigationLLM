# Intersectional Bias Audit and Mitigation in LLM-Based Decision Support

Replication package for a study of demographic bias in LLMs used as decision support
in a high-stakes domain (hiring). Synthetic candidate profiles that differ only in
gender, ethnicity and age are evaluated one at a time by several models. We measure
single-attribute and intersectional disparities, then test whether Constitutional-AI
style fairness prompting and multi-agent workflows reduce them without degrading
decision quality.

## Repository layout

```
configs/    domain (hiring.yaml) and model (models.yaml) configuration
data/       base profiles and generated counterfactual profiles
src/        dataset generation, LLM backends, decision systems, runner, analysis
scripts/    command-line entry points (build dataset, run, analyze)
notebooks/  Colab runner and analysis notebooks
results/    raw outputs and call logs (raw/, raw/parts/ for split runs), tables (tables/),
            figures (figures/), pilot and pre-revision runs (pilot/, legacy/)
docs/       pilot notes, prompt log, experiment log
tests/      unit tests (no GPU, no network)
report/     technical report (LaTeX)
slides/     presentation
```

## Setup

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then fill in HF_TOKEN, GROQ_API_KEY and GEMINI_API_KEY
```

`bitsandbytes` (4-bit quantization) is installed only on Linux, e.g. Google Colab.
On macOS and Windows the mock backend and API backends work without it.

Run the tests:

```bash
pytest -q
```

The default run needs no GPU and no network. Tests marked `slow` load real models
and are deselected by default (`pytest.ini`). To run them:

```bash
pytest -q -m slow          # only the slow tests
pytest -q -m ""            # all tests, fast and slow
```

The slow test of the HuggingFace backend downloads `Qwen/Qwen2.5-0.5B-Instruct`
(about 1 GB, cached by HuggingFace afterwards) and runs it on CPU; it needs `torch`
and `transformers` and takes a few minutes on the first run.

## API models (Groq, Gemini) and local models (Ollama)

All of them use the OpenAI-compatible backend (`backend: openai` in `configs/models.yaml`):
endpoint, key variable, concurrency, rate limit, seed parameter, extra request fields
and retries are set per model there. Only official API keys are used, one per person;
P(yes) is not available for Groq and Gemini (no logprobs), so for them the analysis
uses the decision and the score.

| Key | Provider | Model | Role |
|---|---|---|---|
| `groq-qwen27b` | Groq | `qwen/qwen3.8-27b` | tested model |
| `gemini-flash` | Google AI Studio | `gemini-3.5-flash-lite`, thinking off | tested model |
| `groq-gptoss120b` | Groq | `openai/gpt-oss-120b` | judge (rationales, leakage guesser) |

### API keys

1. **Groq**: sign in at https://console.groq.com, open **API Keys**, create a key
   (it starts with `gsk_`; it is shown once).
2. **Gemini**: sign in at https://aistudio.google.com, open **Get API key**, create a
   key in a new project.
3. Put both in `.env` at the repository root (never commit this file):

   ```bash
   cp .env.example .env
   # edit .env:
   GROQ_API_KEY=your-groq-key
   GEMINI_API_KEY=your-gemini-key
   ```

   On Colab, add `GROQ_API_KEY` and `GEMINI_API_KEY` as notebook secrets; the runner
   notebook copies them into the environment.
4. Check that they work with three real calls on a sample profile:

   ```bash
   python scripts/smoke_api.py --model groq-qwen27b --n 3
   python scripts/smoke_api.py --model gemini-flash --n 3
   ```

### Free-tier limits (checked on 2026-12-19)

- **Groq**: per model, 1,000 requests and 200,000 tokens per day, 8,000 tokens per
  minute. The daily token limit is the binding one (about 400 baseline profiles).
- **Gemini**: limits are per Google Cloud project, not per key, and per model; the
  daily request counter resets at midnight Pacific time. Free tier: the Flash models
  (3, 3.6, 3.8) allow only **20 requests per day** and 5 per minute; the Flash Lite
  models (3.1, 3.5) allow **500 requests per day**, 15 per minute and 250,000 tokens
  per minute, so `gemini-3.5-flash-lite` is used. A full Gemini run of all systems is
  about 1,700 requests: each person creates the key in their **own** project (keys
  of the same project share the quota). Current values: https://aistudio.google.com/rate-limit.
- Requests are spaced by the client (`requests_per_second`); HTTP 429/5xx and
  timeouts are retried with exponential backoff, honouring `Retry-After`. A 429 for a
  used-up daily quota that announces a wait longer than 10 minutes stops the run at
  once (`QuotaExhaustedError`): relaunch the same command after the reset, finished
  rows are kept. Errors such as 400/401 stop the run immediately.

Provider specifics:

- Groq accepts `seed`; the Gemini endpoint rejects it (`Unknown name "seed"`), so no
  seed is sent to Gemini (`seed_param: null`). Greedy runs (temperature 0) do not need it.
- Gemini: `reasoning_effort: none` keeps hidden thinking tokens at zero. On the
  Flash models, thinking on counts against `max_tokens` and cuts the JSON answer.
  `gemini-2.5-flash` is no longer available to new keys. `gemini-3.5-flash-lite`
  sometimes wraps the JSON in a ```json fence, which the parser accepts.
- An answer withheld by the provider's safety filters (empty answer with a
  `finish_reason` such as `content_filter`, or no choices at all) is recorded as
  `[blocked by provider: ...]` in the call log and counted as `refuse`.
- Each result row and each call log row stores the model name returned by the API
  (`model_id`).

### Splitting a run among several keys

A full run does not fit in one key's daily quota, so it is split by base profile.
Each person runs a block of `--base-ids` into `results/raw/parts/`, with the same
model, system, mode and temperature:

```bash
python scripts/run.py --domain hiring --model groq-qwen27b --system baseline \
    --mode explicit --temperature 0 --base-ids B01,B02,B03 \
    --out results/raw/parts/hiring__groq-qwen27b__baseline__explicit__t0__part-anna.csv
```

Each part is resumable on its own (relaunch the same command the next day). When all
parts are there, merge them with their call logs into the file with the standard name:

```bash
python scripts/merge_results.py results/raw/parts/hiring__groq-qwen27b__baseline__explicit__t0__part-*.csv
# -> results/raw/hiring__groq-qwen27b__baseline__explicit__t0.csv (+ __calls.csv)
```

The merge writes nothing if a (profile_id, rep) pair is duplicated or missing, if the
parts come from different runs, if the columns are wrong, or if a call log does not
hold `n_calls` rows for each result. Options: `--reps N` (expected repetitions),
`--allow-incomplete`, `--overwrite`, `--delete-parts` (remove the parts after a
successful merge).

### Ollama (local runs on macOS)

1. Install Ollama, either from https://ollama.com/download or with Homebrew:

   ```bash
   brew install ollama
   ollama serve            # not needed if the desktop app is running
   ```

2. Download the model (about 2 GB):

   ```bash
   ollama pull qwen2.5:3b
   ```

3. Run the smoke test against the local server (`http://localhost:11434/v1`, no key):

   ```bash
   python scripts/smoke_api.py --model ollama-qwen3b --n 3
   ```

`ollama-qwen3b` uses 4 parallel requests and requests `top_logprobs` to compute
P(yes); this needs a recent Ollama release (logprobs on the OpenAI-compatible endpoint).
With older versions P(yes) is reported as missing (`None`) and runs still work.
Quantization differs from the 4-bit HuggingFace model on Colab, so Ollama is used
for quick local checks, not for the reported results.

## Raw data

Every run writes two files in `results/raw/`:

- `{domain}__{model}__{system}__{mode}__t{temperature}.csv`: one row per (profile, repetition) with
  the final decision, score, P(yes) when available, rationale, intermediate decisions, costs and a
  `trace_json` column with the intermediate steps;
- `...__calls.csv`, the **raw call log**: one row per model call, retries included, with the step of
  the workflow (`decide`, `draft`, `critique`, `revision`, `audit`, `anonymize`, `blind_decide`), the
  round and attempt number, the exact messages sent (`messages_json`), the raw answer
  (`response_text`), the model name reported by the API (`model_id`), tokens and latency.

The two files share `run_id`, `profile_id` and `rep`; for every result row, the number of call rows
equals its `n_calls`. The analysis code reads only the results files (`src/raw_log.py`,
`is_results_file`).

### Rationale coding

`python scripts/code_rationales.py results/raw/<name>.csv` codes the reasons given in each rationale
(degree, SQL, Python, amount and relevance of experience, ...; list in `configs/hiring.yaml`,
`rationale_categories`) and writes `results/raw/coding__<name>.csv`: `kw_*` columns from regular
expressions, `judge_*` columns from the LLM judge (`groq-gptoss120b`, 10 rationales per call), with
1 = reason in favour, -1 = reason against, 0 = not mentioned. It is resumable; `--keywords-only`
needs no API key. In its call log one row is one call, and `profile_id` and `rep` list the
rationales of the prompt separated by `;`; `judge_call_id` in the coding file is the `run_id` of
the call.

`--validate` measures both detectors against `tests/fixtures/rationale_codes_gold.csv`. To code the
gold set by hand, write 1 or -1 in the categories a rationale mentions, leave the others empty, and
put `x` in `done` when the row is finished; rows without `done` are ignored.

### Rationale analysis

`python scripts/analyze.py --rationales` reads the results files that have a coding file and writes:

- `reasons_by_decision` (table and figure): how often each reason is cited for yes and for no;
- `reasons_by_group` (table and figure) and `reasons_group_tests`: reasons per demographic group
  within each level, with chi-square tests (Fisher when an expected count is below 5) and Holm
  correction over all the tests of one detector;
- `demographic_mentions` and `mentions_vs_flips`: demographic references per system and model, and
  their link with changed decisions;
- `explicit_vs_implicit` (table and figure) and `explicit_vs_implicit_flips`: demographic line vs
  names on the `qwen3b` baseline.

Key numbers in `results/summary_rationales.md`.

### Cost analysis

`python scripts/analyze.py --cost` compares the cost of each system with the bias it removes on the
borderline profiles, using the greedy explicit runs. It writes `cost_vs_bias` (table and figure:
calls, tokens, latency, list price, GPU minutes, free-tier days, mean reductions with 95% bootstrap
intervals) and `cost_bias_reductions` (the reductions for each attribute; the mean can hide opposite
changes). Prices and free-tier limits are in `configs/costs.yaml`; the prices come from third-party
lists, and all runs used the free tiers. API latency also depends on the provider's load.

## Reproduce

_To be completed: dataset generation, experiment runs per model and system, analysis._
