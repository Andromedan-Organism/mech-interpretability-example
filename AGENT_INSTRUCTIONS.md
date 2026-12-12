# Agent instructions: number formats inside language models

## 0. How to use this file

You are writing code for a research study. The human runs it on a Colab T4, reviews it, and interprets the results. Your job is code only.

- This file is the source of truth. If something is missing, ambiguous or contradicts what you observe, stop and ask. Do not pick silently.
- Work one stage at a time. Do not start a stage until the human approves the previous one.
- "MUST" and "MUST NOT" are hard rules.

## 1. The study

**Question:** Do number representations survive changes in formatting?

- **H1:** The written format of a number changes model behaviour and internal processing, compared with plain digits, on the same values.
- **H2:** Indian and European formatting each differ from Western formatting, possibly in different ways.

**Predictions written before any data (guesses, not facts):**

- Indian formatting mainly disrupts the reading of magnitude.
- European formatting mainly creates ambiguity, because `.` can be a decimal point.

Results that contradict these MUST be reported as they are.

**Target:** NAACL 2027 Student Research Workshop, short paper (4 content pages). Deadline 11 January 2027, 23:59 UTC-12. The human MUST re-check the call: https://naacl27-srw.github.io/

**What is not new:** Behaviour on Indian and European number formats has already been measured (arXiv 2601.15251). The intended contribution is the look inside the model. MUST NOT write text claiming "first to study Indian number formats".

## 2. Models and environment

| Role | Model ID | Note |
|---|---|---|
| Primary | `Qwen/Qwen2.5-1.5B-Instruct` | All stages |
| Replication (only if time allows) | `meta-llama/Llama-3.2-1B-Instruct` | Gated: the human must accept the licence on Hugging Face |

- Hardware: Colab T4, 16 GB.
- Load with float32. MUST NOT use bfloat16 (the T4 has no native support). Do not mix precisions between conditions.
- `model.eval()`, inference under `torch.no_grad()` except when training probes or DAS.
- Batch size 1. This avoids padding and position errors, and the dataset is small.
- Use `attn_implementation="eager"` if attention weights are needed.
- Print and save versions of Python, torch, transformers, tokenizers and the model revision hash. Once a run works, pin them in `requirements.txt` and pin the revision.
- Read layer count, head count and hidden size from `model.config`. MUST NOT hardcode them.
- MUST NOT guess library APIs. Check the installed version with `help()` or `inspect.signature`.

## 3. Number formats

Use exactly these six. Integers only: no decimals, signs, currency symbols or spaces.

| Key | Separator | Grouping (from the right) | 6 digits | 7 digits | 8 digits |
|---|---|---|---|---|---|
| `plain` | none | none | `123456` | `1234567` | `12345678` |
| `western` | `,` | 3, 3, 3 | `123,456` | `1,234,567` | `12,345,678` |
| `indian` | `,` | 3, then 2, 2 | `1,23,456` | `12,34,567` | `1,23,45,678` |
| `european` | `.` | 3, 3, 3 | `123.456` | `1.234.567` | `12.345.678` |
| `indian_dot` | `.` | 3, then 2, 2 | `1.23.456` | `12.34.567` | `1.23.45.678` |
| `fake_comma` | `,` | fixed, below | `12,3,456` | `123,4,567` | `123,4,5,678` |

- `indian_dot` is a made-up control. It is not a real convention.
- `fake_comma` has the same number of commas as `indian` at each length, keeps a final group of 3, and follows neither convention. Group sizes left to right: 6 digits `[2,1,3]`, 7 digits `[3,1,3]`, 8 digits `[3,1,1,3]`.
- Write the formatters by hand. MUST NOT use `locale`.
- Unit tests MUST assert every cell of this table.

## 4. Tokenization (check first)

Checked on community npm copies of the tokenizers, not the official Hugging Face files. You MUST re-check with `AutoTokenizer` and stop if anything differs.

| String | Qwen2.5 tokens | Llama 3 tokens |
|---|---|---|
| `12345678` | 8 single digits | `123` `456` `78` |
| `12,345,678` | 10 | `12` `,` `345` `,` `678` |
| `12.345.678` | 10 | `12` `.` `345` `.` `678` |
| `1,23,45,678` | 11 | `1` `,` `23` `,` `45` `,` `678` |

Consequences:

- Qwen splits every digit, so digits can be aligned one-to-one across formats.
- Llama chunks digits, but separators override the chunking. An earlier idea that "Llama's chunks of three clash with Indian grouping" was wrong for comma-formatted numbers. MUST NOT repeat it.
- Llama chunks `plain` numbers from the left, so chunks do not line up with place value. `plain` is not a neutral baseline for Llama.
- Token counts differ between `indian` and `western` at 6 and 8 digits. MUST NOT reuse token indices across formats.
- Find positions with the fast tokenizer's `return_offsets_mapping=True` on the final templated string. Assert that the prompt substring given by each token's offsets equals the decoded token. For Qwen digit and separator positions, also assert it is exactly one character.

## 5. Task and data

### Prompt

User message, exactly:

```
Which number is larger?
A: {x}
B: {y}
Answer with only the letter A or B.
```

- Apply the model's chat template with `add_generation_prompt=True`. Keep the default system message and save one full rendered prompt to the results folder.
- When tokenizing the rendered string, use `add_special_tokens=False`.
- No few-shot examples, because they would themselves contain a number format.
- Assert that `A` and `B` are each a single token in the answer position.
- `margin = logit(correct letter) - logit(other letter)` at the last prompt position.
- Accuracy = fraction with `margin > 0`.
- Also record how often the top token over the whole vocabulary is `A` or `B`. If below 95% in any condition, stop and report.

### Pair types

In a main condition, A and B use the same format.

| Type | Rule |
|---|---|
| `lead` | Same digit count, leading digits differ |
| `late` | Same digit count, first k digits shared (k from 2 to 4), first difference right after |
| `difflen` | 7 digits against 8 digits |

- Primary analysis: `lead` and `late` pairs, 7 and 8 digits only, so that `european` has at least two dots.
- `difflen` is secondary and reported separately: longer strings are always larger within one format, so a length shortcut solves it.
- Secondary: 6 digits (`lead` and `late`). `123.456` is ambiguous; report it separately.
- Sample digits uniformly with no leading zero. No duplicate pairs. `x != y`.
- Every pair is run in both orders (A/B swapped), so the correct letter is balanced.
- The same numeric pairs are used in every format.

### Exact pair counts

| Set | `dev` (seed 0) | `test` (seed 1) |
|---|---|---|
| `lead`, 7 digits / 8 digits | 100 / 100 | 250 / 250 |
| `late`, 7 digits / 8 digits | 100 / 100 | 250 / 250 |
| `difflen` (one 7, one 8) | 200 | 500 |
| `lead`, 6 digits | 100 | 200 |
| `late`, 6 digits | 100 | 200 |

The primary estimate pools the four 7 and 8 digit `lead` and `late` cells with equal weight.

### Extra conditions (secondary)

- `length_conflict`: reuse the `difflen` pairs. Write the 7-digit number in format f and the 8-digit number in `plain`, so the smaller number is the longer string. Both orders. Run for every f except `plain`. Compare each with the same pair written entirely in `plain`.
- `stated_format`: run for four formats only, adding the sentence as the first line of the user message:
  - `plain`: `The numbers are written without separators.`
  - `western`: `The numbers use commas to group digits in threes.`
  - `indian`: `The numbers use commas with Indian digit grouping.`
  - `european`: `The numbers use dots to group digits in threes.`

### Splits

- Save `dev` and `test` as files and commit them before the first model run.
- No number may appear in both splits (pairs and Stage 3 triples together).
- MUST NOT look at test results while changing code or choices. If the code has to change after a test run, record it in `DEVIATIONS.md`.

## 6. Analysis plan (fixed before running)

- Unit of analysis: the number pair. Average the two orders first.
- **Primary metric:** paired difference in mean margin.
- **H1:** each of `western`, `indian`, `european`, `indian_dot`, `fake_comma` minus `plain` (5 comparisons).
- **H2:** `indian - western`, `european - western` and `indian - fake_comma` (3 comparisons). `indian - western` alone mixes the Indian convention with irregular grouping and, at 8 digits, an extra comma. `indian - fake_comma` separates these.
- **Secondary:** interaction `(indian_dot - indian) - (european - western)`.
- 95% bootstrap confidence interval, 10,000 resamples of pairs.
- p-values from a paired sign-flip permutation test, Holm-corrected within H1 and within H2.
- Report every comparison, including null and unexpected ones, with effect size, interval, accuracy and n. Break down by pair type and digit count. Bootstrap and permutation always resample whole pairs.
- Ceiling: if accuracy is near 100%, say so. Margins can still differ, but do not describe that as a failure of the model.

## 7. Stages

### Stage 0: setup and checks

Formatters, unit tests, tokenization check, data generation, one rendered prompt. No experiments.

### Stage 1: behaviour

All formats and conditions on `dev`, then once on `test`. Save one row per prompt (CSV or Parquet): ids, format, pair type, digits, order, both logits, margin, top token.

**Stop. The human reviews.**

### Stage 2: probing (optional, only to locate)

- Linear probe per layer for `log10(value)` at the last digit of number A, on residual activations.
- Split by number, never by prompt. Include a shuffled-label control.
- Train on one format and test on the others.
- A good probe shows the information is readable. It does NOT show the model uses it. MUST NOT word it as causal.

### Stage 3: interchange interventions (main causal result)

Primary model only. Formats: `plain`, `western`, `indian`, `european`.

**Triples** (generate once: 200 for `dev` with seed 10, 500 for `test` with seed 11):

- Base prompt contains X and Y. Donor prompt contains X' and Y. Y is identical in value.
- X, X', X'' and Y all have the same digit count, half of the triples 7 and half 8.
- X, X' and X'' share their last three digits. X' and X'' each differ from X in the first digit.
- Y lies strictly between X and X', so the correct answer flips.
- Control donor X'': on the same side of Y as X, so the answer does not flip.
- Half of the triples have X' larger than X, half smaller. Run each with X in slot A and in slot B.
- Use rejection sampling until all constraints hold.

**Intervention:** replace the base residual output of one decoder layer (0-based index, plus the embedding output before layer 0), at chosen positions, with the donor's. Run these sites separately:

| Site | Positions | Role |
|---|---|---|
| `last_digit` | last digit of X | evidence |
| `after_number` | first token after X (the newline) | evidence |
| `digits` | every digit of X, matched by digit index; separators untouched | descriptive only |
| `first_digit` | first digit of X | descriptive only |
| `final` | last prompt position | descriptive only |

**Why only two sites count as evidence:** at `digits` and `first_digit`, early-layer patching just edits the input digits, so it "transfers" across any format without showing anything. At `final`, late layers already hold the answer. At `last_digit` and `after_number` the input tokens are identical in base and donor, so any effect comes from information the model computed from the earlier digits. MUST NOT present the other three sites as evidence for a shared representation.

**Format pairs (donor to base):** each format to itself (ceiling), `western` to `indian`, `western` to `european`, `indian` to `western`.

**Metrics:**

- A run "answers" a letter according to the sign of `logit(A) - logit(B)`.
- Item set, shared by the donor and control: triples where the unpatched base, donor and control donor runs are all correct. Report how many are removed.
- Flip rate: fraction of items where the patched base run answers the opposite of the unpatched base run. Report it for the donor and for the control donor.
- Recovery (donor only, never the control): `(m_patched - m_base) / (m_donor_same_format - m_base)`, where `m` is `logit(donor's correct letter) - logit(other)`, and `m_donor_same_format` uses X' written in the base format. Average numerator and denominator separately before dividing.
- 95% bootstrap intervals, resampling triples.

**Sanity checks (all MUST pass before any result is kept):**

- Patching a run with its own activations changes logits by less than 1e-4.
- Same format, `digits` site, at the embedding output (before layer 0): patched logits match the donor run within 1e-3.
- After the last decoder layer, patching any site other than `final` has no effect on the answer logits.
- A hook counter confirms the hook fired exactly once per forward pass.

Note: decoder layers may return a tensor or a tuple depending on the transformers version. Check the type and handle it explicitly.

**Choosing the cell:** on `dev` only, among `last_digit` and `after_number`, take the site and layer with the highest `western` to `indian` flip rate minus control flip rate (earliest layer on ties). Use the same rule separately for `western` to `european`. Report the full layer-by-site grid on `test`, plus the pre-chosen cell.

**A null result at one site does not mean there is no shared representation.** The information may sit elsewhere. Say exactly which sites were tested.

### Stage 4: Distributed Alignment Search (only if Stage 3 passes and the human approves)

- Learn a low-rank rotated subspace at the chosen layer and site. Fix candidate ranks before training.
- Train on `dev` triples, evaluate on `test` triples.
- Controls: a random subspace of the same rank, and the same training on a randomly initialised model. For the random model, use all triples without the correctness filter, with target letters taken from the data.
- Subspace patching can produce convincing but false results (arXiv 2311.17030). Always report full-residual patching beside it.
- You may use pyvene (https://github.com/stanfordnlp/pyvene). First verify it works with the installed transformers version by reproducing the identity check above.

Attention head analysis is out of scope for this submission. MUST NOT add it.

## 8. Go or no-go (target date 26 December 2026)

Go on to writing the causal result if, for `western` to `indian` on `test`, at the cell chosen on `dev`, the lower 95% bound of the donor flip rate is above the upper 95% bound of the control donor flip rate.

If not, stop and report. MUST NOT search test data for a layer that passes.

## 9. Do and do not

**Do**

- Keep all settings in one config file.
- Set and log seeds.
- Use `assert` for every assumption about tokens, positions, shapes and labels.
- Save raw per-item outputs, and make every figure and table from those files by script.
- Give each stage one entry point that runs from a fresh Colab runtime.
- Test formatters and data generation on CPU.
- Say "I have not run this" when you have not.

**Do not**

- Invent results, placeholder numbers, citations, model IDs or functions.
- Wrap failures in `try/except` that lets the run continue.
- Change metrics, comparisons, splits or formats without the human's approval.
- Drop items or conditions silently.
- Claim anything about "LLMs" in general. Claim only the models tested.
- Add docstrings or extensive comments to the code.
- Copy code from another repository without checking its licence and recording the source.
- Commit access tokens. Read the Hugging Face token from Colab secrets.

## 10. Suggested layout

```
config.yaml
requirements.txt
DEVIATIONS.md
src/formats.py
src/data.py
src/model.py
src/behaviour.py
src/patching.py
src/stats.py
tests/test_formats.py
tests/test_data.py
data/
results/
```

## 11. Related work and code

Read for background. The human MUST read any paper in full before citing it.

| Work | What it covers | Code |
|---|---|---|
| arXiv 2601.15251, https://arxiv.org/pdf/2601.15251 | Behaviour across scripts and formats, including European and 3-2-2 grouping. No internal analysis. | None linked at the time of checking |
| arXiv 2609.25009, https://arxiv.org/pdf/2609.25009 | Answer invariance across numeric representations. Behavioural only. | Not found |
| arXiv 2610.37422, https://arxiv.org/html/2610.37422 | DAS on shared number representations across text and image. No separators. (Partly read.) | https://github.com/urijus/beyond-the-readout (Apache 2.0). Closest template for Stage 4; it targets a different model. |
| arXiv 2410.11781, https://arxiv.org/pdf/2410.11781 | Numbers encoded digit by digit in base 10. | https://github.com/amitlevy/base10 (probing only; no licence seen, so do not copy) |
| arXiv 2604.20817, https://arxiv.org/pdf/2604.20817 | How number representations emerge across models. (Summary only checked.) | None linked |

Novelty was checked with a handful of web searches on 12 December 2026. That is not proof. The human should search again before submitting.

## 12. First task

Do Stage 0 only. Then show: the unit test output, the tokenization table from the official tokenizer, one rendered prompt, ten sample pairs per type, and any point in this file that is unclear to you.
