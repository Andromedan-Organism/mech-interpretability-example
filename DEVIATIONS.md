# Deviations

## 2026-12-12 — Stage 1 progress reporting

After the user reported a Stage 1 run was underway without visible progress, added phase and prompt-count logging, periodic rate/elapsed/ETA updates, and CSV flushing at progress checkpoints. This changes observability only; prompts, data, ordering, conditions, model settings, and metrics are unchanged. The change does not affect an already-running process. No Stage 1 results were inspected while making it.

## 2026-12-13 — Colab error visibility

After Colab showed only a `CalledProcessError` without the child traceback, changed the master notebook to invoke the Stage 1 module in the notebook kernel after an explicit CUDA preflight. This should expose the original exception directly. It does not change experiment prompts, data, conditions, or metrics. No Stage 1 results were inspected while making it.

## 2026-12-13 — Colab Hugging Face authentication

Added a Colab Secrets login cell for `HF_TOKEN` and explicit token forwarding to the Stage 1 tokenizer and model loaders. The token is not committed or printed. This only changes authentication plumbing; experiment prompts, data, conditions, and metrics are unchanged. No Stage 1 results were inspected while making it.

## 2026-12-13 — Stage 2 probe implementation after Stage 1 run

Implemented the user-approved Stage 2 setup after Stage 1 outputs were collected: fit unregularized per-layer linear regressions on dev numbers, evaluate on test numbers, test all six source formats against all six target formats, and include a shuffled-label control with R² and MSE. Stage 1's extra `length_conflict/plain` rows are not used; Stage 2 uses only main-condition prompts rebuilt from the locked pair files. No Stage 1 results were used to tune Stage 2 choices.

## 2026-12-14 — Stage 1 preregistered analysis and Stage 3 implementation

Added the Stage 1 pair-level analysis after behavior results were collected. The protocol specified 10,000 bootstrap resamples but did not specify the bootstrap seed or sign-flip Monte Carlo count; the user approved seed 42 and 100,000 sign flips. The analysis averages both orders within each pair, gives equal weight to the four primary 7/8-digit lead/late cells, applies Holm correction within H1 and H2, and excludes the redundant `length_conflict/plain` rows. The 6-digit lead/late results are included separately as preregistered secondary estimates, with European six-digit results flagged as ambiguous. This is analysis of the locked outputs, not model-choice tuning.

Implemented Stage 3 triple generation, residual interchange, sanity checks, dev-only cell selection, and test outputs as specified. For the shared eligible set, the user clarified that a triple is retained only if base, donor, and control are correct in both A/B orders; bootstrap resampling clusters the two orders within eligible triples. The 200 dev and 500 test triples were generated once and saved in `data/stage3_dev_triples.csv` and `data/stage3_test_triples.csv`; they are disjoint from each other and all Stage 1 pair numbers. Only tiny randomly initialized Qwen models were used in CPU tests. The primary-model Stage 3 run has not been performed because this local runtime has no CUDA device.

## 2026-12-16 — Stage 3 checkpoint and resume

After a Stage 3 run on Colab exceeded the free-tier session limit, added resumable
progress saving. Completed triples are written to `results/stage3/{split}_grid.csv`
and flushed to disk after each triple. On rerun, complete triples are read back,
incomplete trailing triples are dropped, and the remaining work continues. Metrics
are rebuilt from the saved rows with the same formula and seeds. A per-run time
budget (`stage3_time_budget_seconds`, default 2700 seconds, overridable from the
notebook cell) stops the run cleanly between triples so results are saved before
Colab disconnects. Sanity checks are skipped on resume via a marker file, and the
existing `run_info.txt` is checked for an exact match. This changes only scheduling
and persistence; prompts, triples, sites, layers, metrics, seeds, and the
dev-only selection rule are unchanged. No Stage 3 results were inspected.
