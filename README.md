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
results/    raw outputs (raw/), tables (tables/), figures (figures/)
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
cp .env.example .env      # then fill in HF_TOKEN and MISTRAL_API_KEY
```

`bitsandbytes` (4-bit quantization) is installed only on Linux, e.g. Google Colab.
On macOS and Windows the mock backend and API backends work without it.

Run the tests:

```bash
pytest -q
```

## Reproduce

_To be completed: dataset generation, experiment runs per model and system, analysis._
