# Deviations

## 2026-12-12 — Stage 1 progress reporting

After the user reported a Stage 1 run was underway without visible progress, added phase and prompt-count logging, periodic rate/elapsed/ETA updates, and CSV flushing at progress checkpoints. This changes observability only; prompts, data, ordering, conditions, model settings, and metrics are unchanged. The change does not affect an already-running process. No Stage 1 results were inspected while making it.
