import csv
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import yaml

from src.data import rendered_prompt
from src.formats import FORMATS, format_number
from src.model import load_primary_model, save_environment_versions


ROOT = Path(__file__).resolve().parents[1]
STATED_FORMATS = ("plain", "western", "indian", "european")
FORMAT_STATEMENTS = {
    "plain": "The numbers are written without separators.",
    "western": "The numbers use commas to group digits in threes.",
    "indian": "The numbers use commas with Indian digit grouping.",
    "european": "The numbers use dots to group digits in threes.",
}
OUTPUT_FIELDS = (
    "split",
    "pair_id",
    "condition",
    "format",
    "format_a",
    "format_b",
    "pair_type",
    "digits",
    "order",
    "a_value",
    "b_value",
    "correct_letter",
    "logit_a",
    "logit_b",
    "margin",
    "top_token",
    "top_token_id",
    "top_is_a_or_b",
)


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _ordered_values(x: int, y: int):
    return (("AB", x, y), ("BA", y, x))


def _user_message(
    a_value: int,
    b_value: int,
    format_a: str,
    format_b: str,
    statement: str | None = None,
) -> str:
    prompt = rendered_prompt(
        format_number(a_value, format_a),
        format_number(b_value, format_b),
    )
    if statement is not None:
        return f"{statement}\n{prompt}"
    return prompt


def iter_condition_examples(rows: list[dict]):
    for row in rows:
        x, y = int(row["x"]), int(row["y"])
        for format_key in FORMATS:
            for order, a_value, b_value in _ordered_values(x, y):
                yield {
                    **row,
                    "condition": "main",
                    "format": format_key,
                    "format_a": format_key,
                    "format_b": format_key,
                    "order": order,
                    "a_value": a_value,
                    "b_value": b_value,
                    "correct_letter": "A" if a_value > b_value else "B",
                    "user_message": _user_message(a_value, b_value, format_key, format_key),
                }

        if row["pair_type"] == "difflen":
            assert len(str(x)) == 7 and len(str(y)) == 8
            length_formats = ("plain",) + FORMATS[1:]
            for format_key in length_formats:
                format_a = format_key
                format_b = "plain"
                for order, a_value, b_value in _ordered_values(x, y):
                    actual_format_a, actual_format_b = (
                        (format_a, format_b) if order == "AB" else (format_b, format_a)
                    )
                    yield {
                        **row,
                        "condition": "length_conflict",
                        "format": format_key,
                        "format_a": actual_format_a,
                        "format_b": actual_format_b,
                        "order": order,
                        "a_value": a_value,
                        "b_value": b_value,
                        "correct_letter": "A" if a_value > b_value else "B",
                        "user_message": _user_message(
                            a_value, b_value, actual_format_a, actual_format_b
                        ),
                    }

        for format_key in STATED_FORMATS:
            for order, a_value, b_value in _ordered_values(x, y):
                yield {
                    **row,
                    "condition": "stated_format",
                    "format": format_key,
                    "format_a": format_key,
                    "format_b": format_key,
                    "order": order,
                    "a_value": a_value,
                    "b_value": b_value,
                    "correct_letter": "A" if a_value > b_value else "B",
                    "user_message": _user_message(
                        a_value,
                        b_value,
                        format_key,
                        format_key,
                        FORMAT_STATEMENTS[format_key],
                    ),
                }


def _render_prompt(tokenizer, user_message: str):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_tensors="pt",
    )
    assert encoded["input_ids"].ndim == 2 and encoded["input_ids"].shape[0] == 1
    assert encoded["input_ids"].shape[1] > 0
    return rendered, encoded


def _answer_token_ids(tokenizer) -> tuple[int, int]:
    answer_ids = tokenizer(["A", "B"], add_special_tokens=False)["input_ids"]
    assert len(answer_ids[0]) == 1
    assert len(answer_ids[1]) == 1
    return int(answer_ids[0][0]), int(answer_ids[1][0])


def _score_example(model, tokenizer, device, example, answer_a_id, answer_b_id) -> dict:
    _, encoded = _render_prompt(tokenizer, example["user_message"])
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    with torch.no_grad():
        output = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = output.logits
    assert logits.ndim == 3 and logits.shape[0] == 1
    assert logits.shape[1] == input_ids.shape[1]
    last_logits = logits[0, -1]
    logit_a = float(last_logits[answer_a_id].item())
    logit_b = float(last_logits[answer_b_id].item())
    margin = logit_a - logit_b if example["correct_letter"] == "A" else logit_b - logit_a
    top_token_id = int(torch.argmax(last_logits).item())
    return {
        "logit_a": logit_a,
        "logit_b": logit_b,
        "margin": margin,
        "top_token": tokenizer.convert_ids_to_tokens(top_token_id),
        "top_token_id": top_token_id,
        "top_is_a_or_b": top_token_id in (answer_a_id, answer_b_id),
    }


def _summarize(path: Path, split: str) -> list[dict]:
    groups = defaultdict(list)
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            groups[(row["condition"], row["format"])].append(row)

    summaries = []
    for (condition, format_key), rows in sorted(groups.items()):
        summary = {
            "split": split,
            "condition": condition,
            "format": format_key,
            "n": len(rows),
            "accuracy": sum(float(row["margin"]) > 0 for row in rows) / len(rows),
            "top_a_or_b": sum(row["top_is_a_or_b"] == "True" for row in rows) / len(rows),
            "mean_margin": sum(float(row["margin"]) for row in rows) / len(rows),
        }
        summaries.append(summary)
        print(
            f"{split}|{condition}|{format_key}|n={summary['n']}|"
            f"accuracy={summary['accuracy']:.4f}|top_A_or_B={summary['top_a_or_b']:.4f}|"
            f"mean_margin={summary['mean_margin']:.6f}",
            flush=True,
        )
    failures = [row for row in summaries if row["top_a_or_b"] < 0.95]
    if failures:
        failed_conditions = [(row["condition"], row["format"], row["top_a_or_b"]) for row in failures]
        raise RuntimeError(
            f"Top-token A/B rate is below 95% for {split}; stop and report: {failed_conditions}"
        )
    return summaries


def run_split(
    split: str,
    rows: list[dict],
    model,
    tokenizer,
    device,
    output_dir: Path,
    progress_every: int,
    progress_interval_seconds: float,
) -> list[dict]:
    if progress_every < 1:
        raise ValueError("progress_every must be at least 1.")
    if progress_interval_seconds <= 0:
        raise ValueError("progress_interval_seconds must be positive.")

    answer_a_id, answer_b_id = _answer_token_ids(tokenizer)
    output_path = output_dir / f"behaviour_{split}.csv"
    condition_counts = Counter(
        (example["condition"], example["format"])
        for example in iter_condition_examples(rows)
    )
    total_prompts = sum(condition_counts.values())
    print(
        f"[{split}] Starting {len(rows)} pairs; {total_prompts} prompts; "
        f"writing {output_path}",
        flush=True,
    )
    for (condition, format_key), count in sorted(condition_counts.items()):
        print(f"[{split}] planned {condition}/{format_key}: {count} prompts", flush=True)

    start_time = time.monotonic()
    last_report_time = start_time
    completed = 0
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for example in iter_condition_examples(rows):
            scores = _score_example(
                model, tokenizer, device, example, answer_a_id, answer_b_id
            )
            writer.writerow({
                "split": split,
                "pair_id": example["pair_id"],
                "condition": example["condition"],
                "format": example["format"],
                "format_a": example["format_a"],
                "format_b": example["format_b"],
                "pair_type": example["pair_type"],
                "digits": example["digits"],
                "order": example["order"],
                "a_value": example["a_value"],
                "b_value": example["b_value"],
                "correct_letter": example["correct_letter"],
                **scores,
            })
            completed += 1
            now = time.monotonic()
            if (
                completed % progress_every == 0
                or now - last_report_time >= progress_interval_seconds
                or completed == total_prompts
            ):
                elapsed = now - start_time
                prompts_per_second = completed / elapsed if elapsed else 0.0
                remaining = (
                    (total_prompts - completed) / prompts_per_second
                    if prompts_per_second
                    else 0.0
                )
                handle.flush()
                print(
                    f"[{split}] {completed}/{total_prompts} "
                    f"({completed / total_prompts:.1%}) | "
                    f"{prompts_per_second:.2f} prompts/s | "
                    f"elapsed {_format_duration(elapsed)} | "
                    f"ETA {_format_duration(remaining)} | "
                    f"current={example['condition']}/{example['format']} "
                    f"pair={example['pair_id']} order={example['order']}",
                    flush=True,
                )
                last_report_time = now
    print(f"[{split}] Inference complete; summarizing saved rows.", flush=True)
    return _summarize(output_path, split)


def main(hf_token: str | None = None) -> None:
    with (ROOT / "config.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config["batch_size"] != 1:
        raise ValueError("Stage 1 requires batch_size=1.")
    if config["torch_dtype"] != "float32":
        raise ValueError("Stage 1 requires float32 model weights.")
    if config["progress_every"] < 1 or config["progress_interval_seconds"] <= 0:
        raise ValueError("Progress reporting intervals must be positive.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Stage 1 is configured for the Colab T4 GPU; CUDA is unavailable.")

    print(f"device={torch.cuda.get_device_name(device)}", flush=True)
    print(
        f"batch_size=1 dtype=float32 progress_every={config['progress_every']} "
        f"progress_interval_seconds={config['progress_interval_seconds']}",
        flush=True,
    )
    model_id = config["primary_model"]
    revision = config["primary_model_revision"]
    tokenizer, model = load_primary_model(
        model_id,
        revision,
        dtype=torch.float32,
        token=hf_token,
    )
    model.to(device)
    output_dir = ROOT / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_environment_versions(output_dir / "versions.txt", model_id, revision)

    for split in ("dev", "test"):
        seed = config["seed"][split]
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        print(f"Starting split={split} seed={seed}", flush=True)
        data_path = ROOT / "data" / f"{split}_pairs.csv"
        with data_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"No {split} pairs found in {data_path}")
        run_split(
            split,
            rows,
            model,
            tokenizer,
            device,
            output_dir,
            progress_every=config["progress_every"],
            progress_interval_seconds=config["progress_interval_seconds"],
        )

    print("Stage 1 behavior runs complete. Stop for human review.")


if __name__ == "__main__":
    main()
