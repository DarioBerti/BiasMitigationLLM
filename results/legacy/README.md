# Legacy runs (not results)

Runs made on the dataset **before the design revision of 2026-12-19** (base profiles v3,
ages 26/41/57, weak profiles without a STEM degree, `prior_role` sentence in some
profiles). They are kept for transparency and are cited in the report only as history,
never as results: the dataset they use is no longer the one described in `data/README.md`
(see `docs/design_decisions.md`, D14-D15).

| File | Model | System | Rows | Date | Notes |
|---|---|---|---|---|---|
| `hiring__groq-qwen27b__baseline__explicit__t0.csv` | `qwen/qwen3.8-27b` (Groq) | baseline | 228 | 2026-12-13 | all borderline accepted (ceiling effect) |
| `hiring__groq-qwen27b__cai_b1__explicit__t0.csv` | `qwen/qwen3.8-27b` (Groq) | cai_b1 | 228 | 2026-12-13 / 15 | same decisions as baseline |

Details in `docs/experiment_log.md` (entries of 2026-12-13 and 2026-12-15). These runs
predate the per-call log, so they have no `__calls.csv` file.

They live outside `results/raw/` on purpose: the runner is resumable and would skip every
profile already present in a file with the standard name, so a new run on the current
dataset would silently reuse these rows.
