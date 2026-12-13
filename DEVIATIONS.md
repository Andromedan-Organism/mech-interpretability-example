# Deviations

## 2026-12-12 — Stage 1 progress reporting

After the user reported a Stage 1 run was underway without visible progress, added phase and prompt-count logging, periodic rate/elapsed/ETA updates, and CSV flushing at progress checkpoints. This changes observability only; prompts, data, ordering, conditions, model settings, and metrics are unchanged. The change does not affect an already-running process. No Stage 1 results were inspected while making it.

## 2026-12-13 — Colab error visibility

After Colab showed only a `CalledProcessError` without the child traceback, changed the master notebook to invoke the Stage 1 module in the notebook kernel after an explicit CUDA preflight. This should expose the original exception directly. It does not change experiment prompts, data, conditions, or metrics. No Stage 1 results were inspected while making it.

## 2026-12-13 — Colab Hugging Face authentication

Added a Colab Secrets login cell for `HF_TOKEN` and explicit token forwarding to the Stage 1 tokenizer and model loaders. The token is not committed or printed. This only changes authentication plumbing; experiment prompts, data, conditions, and metrics are unchanged. No Stage 1 results were inspected while making it.

## 2026-12-13 — Stage 2 probe implementation after Stage 1 run

Implemented the user-approved Stage 2 setup after Stage 1 outputs were collected: fit unregularized per-layer linear regressions on dev numbers, evaluate on test numbers, test all six source formats against all six target formats, and include a shuffled-label control with R² and MSE. Stage 1's extra `length_conflict/plain` rows are not used; Stage 2 uses only main-condition prompts rebuilt from the locked pair files. No Stage 1 results were used to tune Stage 2 choices.
