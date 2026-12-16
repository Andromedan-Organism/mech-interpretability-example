import csv
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data import rendered_prompt
from src.formats import format_number
from src.model import load_primary_model, save_environment_versions


ROOT = Path(__file__).resolve().parents[1]
TRIPLE_FIELDS = (
    "triple_id", "split", "digits", "direction", "x", "x_prime", "x_control", "y",
)
FORMAT_PAIRS = (
    ("plain", "plain"),
    ("western", "western"),
    ("indian", "indian"),
    ("european", "european"),
    ("western", "indian"),
    ("western", "european"),
    ("indian", "western"),
)
EVIDENCE_SITES = ("last_digit", "after_number")
ALL_SITES = ("last_digit", "after_number", "digits", "first_digit", "final")
GRID_FIELDS = (
    "split", "triple_id", "order", "donor_format", "base_format", "site",
    "layer", "base_correct", "donor_correct", "control_correct", "eligible",
    "donor_correct_letter", "base_margin_donor_label",
    "donor_same_format_margin", "patched_margin_donor_label",
    "control_patched_margin_donor_label", "base_logit_difference",
    "donor_logit_difference", "control_logit_difference",
    "donor_same_format_logit_difference", "patched_prediction",
    "control_patched_prediction", "base_prediction", "donor_prediction",
    "control_prediction",
)
METRIC_FIELDS = (
    "split", "donor_format", "base_format", "site", "layer",
    "eligible_triples", "removed_triples", "eligible_ordered_prompts",
    "donor_flip_rate", "donor_ci95_low", "donor_ci95_high", "control_flip_rate",
    "control_ci95_low", "control_ci95_high", "recovery", "recovery_ci95_low",
    "recovery_ci95_high",
)


def _number_set(rows: list[dict]) -> set[int]:
    return {int(row[key]) for row in rows for key in ("x", "y")}


def _triple_number_set(rows: list[dict]) -> set[int]:
    return {
        int(row[key])
        for row in rows
        for key in ("x", "x_prime", "x_control", "y")
    }


def generate_triples(
    split: str,
    count: int,
    seed: int,
    excluded_numbers: set[int],
) -> list[dict]:
    if split not in ("dev", "test"):
        raise ValueError(f"Unknown Stage 3 split: {split}")
    if count < 4 or count % 4:
        raise ValueError("Stage 3 triple count must be divisible by four.")
    rng = random.Random(seed)
    used = set(excluded_numbers)
    rows = []
    number_per_length = count // 2
    for digits in (7, 8):
        directions = [1] * (number_per_length // 2) + [-1] * (number_per_length // 2)
        rng.shuffle(directions)
        minimum_prefix = 10 ** (digits - 4)
        maximum_prefix = 10 ** (digits - 3) - 1
        minimum_value = 10 ** (digits - 1)
        maximum_value = 10 ** digits - 1
        for direction in directions:
            while True:
                suffix = rng.randrange(1000)
                x_prefix = rng.randint(minimum_prefix, maximum_prefix)
                x = x_prefix * 1000 + suffix
                x_first_digit = str(x)[0]
                donor_prefix = rng.randint(minimum_prefix, maximum_prefix)
                control_prefix = rng.randint(minimum_prefix, maximum_prefix)
                x_prime = donor_prefix * 1000 + suffix
                x_control = control_prefix * 1000 + suffix
                if (
                    x < minimum_value or x > maximum_value
                    or donor_prefix == x_prefix or control_prefix == x_prefix
                    or str(x_prime)[0] == x_first_digit
                    or str(x_control)[0] == x_first_digit
                    or (direction == 1 and x_prime <= x)
                    or (direction == -1 and x_prime >= x)
                    or min(x, x_prime, x_control) < minimum_value
                    or max(x, x_prime, x_control) > maximum_value
                    or {x, x_prime, x_control} & used
                ):
                    continue
                if direction == 1:
                    y_low = max(x, x_control) + 1
                    y_high = x_prime - 1
                else:
                    y_low = x_prime + 1
                    y_high = min(x, x_control) - 1
                if y_low > y_high:
                    continue
                y = rng.randint(y_low, y_high)
                if y in used:
                    continue
                break
            used.update((x, x_prime, x_control, y))
            rows.append({
                "triple_id": f"{split}_{digits}_{len(rows) + 1:04d}",
                "split": split,
                "digits": digits,
                "direction": "x_prime_larger" if direction == 1 else "x_prime_smaller",
                "x": x,
                "x_prime": x_prime,
                "x_control": x_control,
                "y": y,
            })
    assert len(rows) == count
    validate_triples(rows)
    return rows


def validate_triples(rows: list[dict]) -> None:
    seen = set()
    directions = defaultdict(int)
    lengths = defaultdict(int)
    for row in rows:
        x, x_prime, x_control, y = (
            int(row[key]) for key in ("x", "x_prime", "x_control", "y")
        )
        digits = int(row["digits"])
        values = (x, x_prime, x_control, y)
        assert all(len(str(value)) == digits for value in values)
        assert x != x_prime and x != x_control and x_prime != x_control
        assert x % 1000 == x_prime % 1000 == x_control % 1000
        assert str(x)[0] != str(x_prime)[0]
        assert str(x)[0] != str(x_control)[0]
        assert not set(values) & seen
        seen.update(values)
        if x_prime > x:
            assert x < y < x_prime and x_control < y
            assert row["direction"] == "x_prime_larger"
        else:
            assert x_prime < y < x and x_control > y
            assert row["direction"] == "x_prime_smaller"
        directions[(digits, row["direction"])] += 1
        lengths[digits] += 1
    for digits in (7, 8):
        assert lengths[digits] * 2 == len(rows)
        assert directions[(digits, "x_prime_larger")] == lengths[digits] // 2
        assert directions[(digits, "x_prime_smaller")] == lengths[digits] // 2


def load_or_create_triples(config: dict) -> tuple[list[dict], list[dict]]:
    data_dir = ROOT / "data"
    dev_path = data_dir / "stage3_dev_triples.csv"
    test_path = data_dir / "stage3_test_triples.csv"
    pair_rows = {}
    for split in ("dev", "test"):
        with (data_dir / f"{split}_pairs.csv").open("r", newline="", encoding="utf-8") as handle:
            pair_rows[split] = list(csv.DictReader(handle))
    pair_numbers = _number_set(pair_rows["dev"]) | _number_set(pair_rows["test"])
    if dev_path.exists() != test_path.exists():
        raise FileNotFoundError("Only one Stage 3 triple file exists; refusing to regenerate.")
    if not dev_path.exists():
        dev = generate_triples("dev", 200, config["seed"]["stage3_dev"], pair_numbers)
        test_excluded = pair_numbers | _triple_number_set(dev)
        test = generate_triples("test", 500, config["seed"]["stage3_test"], test_excluded)
        for path, rows in ((dev_path, dev), (test_path, test)):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=TRIPLE_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
    else:
        dev = _read_triples(dev_path)
        test = _read_triples(test_path)
    validate_triples(dev)
    validate_triples(test)
    dev_numbers, test_numbers = _triple_number_set(dev), _triple_number_set(test)
    assert not dev_numbers & test_numbers
    assert not pair_numbers & dev_numbers
    assert not pair_numbers & test_numbers
    return dev, test


def _read_triples(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No triples found in {path}")
    return rows


def _ordered_examples(rows: list[dict]):
    for row in rows:
        for order in ("AB", "BA"):
            x, y = int(row["x"]), int(row["y"])
            yield {
                **row,
                "order": order,
                "x_slot": "A" if order == "AB" else "B",
                "a_value": x if order == "AB" else y,
                "b_value": y if order == "AB" else x,
            }


def _user_message(x: int, y: int, x_slot: str, format_key: str) -> str:
    if x_slot == "A":
        a_value, b_value = x, y
    else:
        a_value, b_value = y, x
    return rendered_prompt(format_number(a_value, format_key), format_number(b_value, format_key))


def _encode_prompt(tokenizer, example: dict, x_value: int, format_key: str):
    user_message = _user_message(x_value, int(example["y"]), example["x_slot"], format_key)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    assert input_ids.ndim == 2 and input_ids.shape[0] == 1
    assert len(offsets) == 1 and len(offsets[0]) == input_ids.shape[1]
    offsets = offsets.tolist()
    for token_id, (start, end) in zip(input_ids[0].tolist(), offsets[0]):
        if end > start:
            assert rendered[start:end] == tokenizer.decode(
                [token_id], clean_up_tokenization_spaces=False
            )

    marker = f"{example['x_slot']}: {format_number(x_value, format_key)}"
    marker_start = rendered.find(marker)
    assert marker_start >= 0 and rendered.find(marker, marker_start + 1) == -1
    number_start = marker_start + len(f"{example['x_slot']}: ")
    number_text = format_number(x_value, format_key)
    character_positions = []
    for character_offset in range(number_start, number_start + len(number_text)):
        matches = [
            index for index, (start, end) in enumerate(offsets[0])
            if start <= character_offset < end
        ]
        assert len(matches) == 1
        token_index = matches[0]
        start, end = offsets[0][token_index]
        assert end - start == 1
        assert rendered[start:end] == number_text[character_offset - number_start]
        character_positions.append(token_index)
    newline_offset = number_start + len(number_text)
    newline_matches = [
        index for index, (start, end) in enumerate(offsets[0])
        if start <= newline_offset < end
    ]
    assert len(newline_matches) == 1
    newline_index = newline_matches[0]
    newline_start, newline_end = offsets[0][newline_index]
    assert newline_start == newline_offset
    assert rendered[newline_start:newline_end].startswith("\n")
    positions = {
        "first_digit": [character_positions[0]],
        "last_digit": [character_positions[-1]],
        "digits": [
            token_index
            for character, token_index in zip(number_text, character_positions)
            if character.isdigit()
        ],
        "after_number": [newline_index],
        "final": [input_ids.shape[1] - 1],
    }
    return rendered, encoded, positions


def _prediction(logits: torch.Tensor, tokenizer) -> tuple[float, str]:
    answer_ids = tokenizer(["A", "B"], add_special_tokens=False)["input_ids"]
    assert len(answer_ids[0]) == len(answer_ids[1]) == 1
    logit_a = float(logits[0, -1, answer_ids[0][0]].item())
    logit_b = float(logits[0, -1, answer_ids[1][0]].item())
    difference = logit_a - logit_b
    prediction = "A" if difference > 0 else "B" if difference < 0 else "tie"
    return difference, prediction


def _hidden_tensor(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
        return output[0]
    raise TypeError(f"Unexpected transformer block output type: {type(output).__name__}")


def _replace_hidden(output, hidden: torch.Tensor):
    if torch.is_tensor(output):
        return hidden
    if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
        return (hidden, *output[1:])
    raise TypeError(f"Unexpected transformer block output type: {type(output).__name__}")


def _activation_modules(model):
    core = getattr(model, "model", None)
    layers = getattr(core, "layers", None)
    if layers is None or len(layers) != int(model.config.num_hidden_layers):
        raise AssertionError("Expected Qwen-style model.model.layers decoder blocks.")
    return [model.get_input_embeddings(), *list(layers)]


def _capture_forward(model, tokenizer, encoded, positions, device):
    modules = _activation_modules(model)
    captured = {}
    counts = [0] * len(modules)
    handles = []
    for layer_index, module in enumerate(modules):
        def capture(_module, _inputs, output, index=layer_index):
            counts[index] += 1
            hidden = _hidden_tensor(output)
            assert hidden.ndim == 3 and hidden.shape[0] == 1
            for site in ALL_SITES:
                captured[(index - 1, site)] = hidden[
                    0, positions[site]
                ].detach().to(device="cpu", dtype=torch.float32)
            return None
        handles.append(module.register_forward_hook(capture))
    try:
        with torch.no_grad():
            output = model(
                input_ids=encoded["input_ids"].to(device),
                attention_mask=encoded["attention_mask"].to(device),
                use_cache=False,
            )
    finally:
        for handle in handles:
            handle.remove()
    assert counts == [1] * len(modules), counts
    margin, prediction = _prediction(output.logits, tokenizer)
    return margin, prediction, captured


def _patched_forward(
    model,
    tokenizer,
    encoded,
    positions,
    layer_index: int,
    site: str,
    source_activations: torch.Tensor,
    device,
):
    modules = _activation_modules(model)
    assert -1 <= layer_index < len(modules) - 1
    module = modules[layer_index + 1]
    count = 0

    def patch(_module, _inputs, output):
        nonlocal count
        count += 1
        hidden = _hidden_tensor(output)
        indices = positions[site]
        assert len(indices) == source_activations.shape[0]
        replacement = hidden.clone()
        replacement[0, indices] = source_activations.to(
            device=device, dtype=hidden.dtype
        )
        return _replace_hidden(output, replacement)

    handle = module.register_forward_hook(patch)
    try:
        with torch.no_grad():
            output = model(
                input_ids=encoded["input_ids"].to(device),
                attention_mask=encoded["attention_mask"].to(device),
                use_cache=False,
            )
    finally:
        handle.remove()
    assert count == 1, f"Intervention hook fired {count} times."
    return _prediction(output.logits, tokenizer)


def _correct_letter(x_value: int, y_value: int, x_slot: str) -> str:
    x_is_larger = x_value > y_value
    return ("A" if x_is_larger else "B") if x_slot == "A" else (
        "B" if x_is_larger else "A"
    )


def _letter_margin(logit_difference: float, correct_letter: str) -> float:
    return logit_difference if correct_letter == "A" else -logit_difference


def _triple_is_eligible(order_results: list[list[dict]]) -> bool:
    return all(
        item_rows[0]["base_correct"]
        and item_rows[0]["donor_correct"]
        and item_rows[0]["control_correct"]
        for item_rows in order_results
    )


def _run_example(
    model,
    tokenizer,
    example,
    donor_format,
    base_format,
    device,
    sites: tuple[str, ...] = ALL_SITES,
):
    x, x_prime, x_control, y = (
        int(example[key]) for key in ("x", "x_prime", "x_control", "y")
    )
    _, base_encoded, base_positions = _encode_prompt(
        tokenizer, example, x, base_format
    )
    _, donor_encoded, donor_positions = _encode_prompt(
        tokenizer, example, x_prime, donor_format
    )
    _, control_encoded, control_positions = _encode_prompt(
        tokenizer, example, x_control, donor_format
    )
    _, donor_same_encoded, donor_same_positions = _encode_prompt(
        tokenizer, example, x_prime, base_format
    )
    for site in EVIDENCE_SITES:
        assert (
            base_encoded["input_ids"][0, base_positions[site]].tolist()
            == donor_encoded["input_ids"][0, donor_positions[site]].tolist()
        ), f"Base/donor input tokens differ at evidence site {site}."

    base_margin, base_prediction, base_activations = _capture_forward(
        model, tokenizer, base_encoded, base_positions, device
    )
    donor_margin, donor_prediction, donor_activations = _capture_forward(
        model, tokenizer, donor_encoded, donor_positions, device
    )
    control_margin, control_prediction, control_activations = _capture_forward(
        model, tokenizer, control_encoded, control_positions, device
    )
    donor_same_margin, donor_same_prediction, _ = _capture_forward(
        model, tokenizer, donor_same_encoded, donor_same_positions, device
    )

    base_correct_letter = _correct_letter(x, y, example["x_slot"])
    donor_correct_letter = _correct_letter(x_prime, y, example["x_slot"])
    control_correct_letter = _correct_letter(x_control, y, example["x_slot"])
    base_correct = base_prediction == base_correct_letter
    donor_correct = donor_prediction == donor_correct_letter
    control_correct = control_prediction == control_correct_letter
    donor_same_correct = donor_same_prediction == donor_correct_letter
    eligible = base_correct and donor_correct and control_correct

    grid_rows = []
    num_layers = int(model.config.num_hidden_layers)
    for layer_index in range(-1, num_layers):
        layer_label = "embedding" if layer_index == -1 else str(layer_index)
        for site in sites:
            donor_patched_margin, donor_patched_prediction = _patched_forward(
                model, tokenizer, base_encoded, base_positions,
                layer_index, site, donor_activations[(layer_index, site)], device,
            )
            control_patched_margin, control_patched_prediction = _patched_forward(
                model, tokenizer, base_encoded, base_positions,
                layer_index, site, control_activations[(layer_index, site)], device,
            )
            if layer_index == -1 and site == "digits" and donor_format == base_format:
                assert torch.allclose(
                    torch.tensor([donor_patched_margin]),
                    torch.tensor([donor_same_margin]),
                    atol=1e-3,
                    rtol=0,
                ), "Embedding-level same-format digits patch did not reproduce donor logits."
            if layer_index == num_layers - 1 and site != "final":
                assert abs(donor_patched_margin - base_margin) < 1e-4
                assert abs(control_patched_margin - base_margin) < 1e-4
            grid_rows.append({
                "split": example["split"],
                "triple_id": example["triple_id"],
                "order": example["order"],
                "donor_format": donor_format,
                "base_format": base_format,
                "site": site,
                "layer": layer_label,
                "base_correct": base_correct,
                "donor_correct": donor_correct,
                "control_correct": control_correct,
                "eligible": eligible,
                "donor_correct_letter": donor_correct_letter,
                "base_margin_donor_label": _letter_margin(base_margin, donor_correct_letter),
                "donor_same_format_margin": _letter_margin(donor_same_margin, donor_correct_letter),
                "patched_margin_donor_label": _letter_margin(
                    donor_patched_margin, donor_correct_letter
                ),
                "control_patched_margin_donor_label": _letter_margin(
                    control_patched_margin, donor_correct_letter
                ),
                "base_logit_difference": base_margin,
                "donor_logit_difference": donor_margin,
                "control_logit_difference": control_margin,
                "donor_same_format_logit_difference": donor_same_margin,
                "patched_prediction": donor_patched_prediction,
                "control_patched_prediction": control_patched_prediction,
                "base_prediction": base_prediction,
                "donor_prediction": donor_prediction,
                "control_prediction": control_prediction,
            })
    return grid_rows, {
        "base_margin": base_margin,
        "donor_margin": donor_margin,
        "control_margin": control_margin,
        "donor_same_margin": donor_same_margin,
        "base_prediction": base_prediction,
        "donor_prediction": donor_prediction,
        "control_prediction": control_prediction,
        "donor_same_prediction": donor_same_prediction,
        "base_correct": base_correct,
        "donor_correct": donor_correct,
        "control_correct": control_correct,
        "donor_same_correct": donor_same_correct,
        "eligible": eligible,
    }


def _metric_rows(
    stats_by_cell: dict,
    split: str,
    rng: np.random.Generator,
    resamples: int,
):
    metrics = []
    for (donor_format, base_format, site, layer), by_triple in sorted(stats_by_cell.items()):
        all_triple_ids = list(by_triple)
        triple_ids = [
            key for key in all_triple_ids
            if by_triple[key]["eligible_count"] > 0
        ]
        if not triple_ids:
            raise RuntimeError(
                f"No eligible triples for {split}/{donor_format}->{base_format}/{site}/{layer}"
            )
        eligible_counts = np.asarray([
            by_triple[key]["eligible_count"] for key in triple_ids
        ], dtype=np.int64)
        donor_flip_counts = np.asarray([
            by_triple[key]["donor_flip_count"] for key in triple_ids
        ], dtype=np.int64)
        control_flip_counts = np.asarray([
            by_triple[key]["control_flip_count"] for key in triple_ids
        ], dtype=np.int64)
        numerator_by_triple = np.asarray([
            by_triple[key]["recovery_numerator"] for key in triple_ids
        ], dtype=np.float64)
        denominator_by_triple = np.asarray([
            by_triple[key]["recovery_denominator"] for key in triple_ids
        ], dtype=np.float64)
        eligible_count = int(eligible_counts.sum())
        if eligible_count == 0:
            raise RuntimeError(
                f"No eligible items for {split}/{donor_format}->{base_format}/{site}/{layer}"
            )
        sampled = rng.integers(
            0, len(triple_ids), size=(resamples, len(triple_ids))
        )
        sampled_eligible = eligible_counts[sampled].sum(axis=1)
        if np.any(sampled_eligible == 0):
            raise RuntimeError("A Stage 3 bootstrap resample contained no eligible items.")
        donor_ci = np.quantile(
            donor_flip_counts[sampled].sum(axis=1) / sampled_eligible,
            [0.025, 0.975],
        )
        control_ci = np.quantile(
            control_flip_counts[sampled].sum(axis=1) / sampled_eligible,
            [0.025, 0.975],
        )
        numerator = float(numerator_by_triple.sum())
        denominator = float(denominator_by_triple.sum())
        if abs(denominator) < 1e-12:
            raise ZeroDivisionError(
                f"Recovery denominator is zero for {split}/{donor_format}->{base_format}/{site}/{layer}"
            )
        recovery = numerator / denominator
        recovery_num_samples = numerator_by_triple[sampled].sum(axis=1)
        recovery_den_samples = denominator_by_triple[sampled].sum(axis=1)
        if np.any(np.abs(recovery_den_samples) < 1e-12):
            raise ZeroDivisionError("A recovery bootstrap resample had a zero denominator.")
        recovery_samples = recovery_num_samples / recovery_den_samples
        if not np.isfinite(recovery_samples).all():
            raise ZeroDivisionError("A recovery bootstrap resample had a zero denominator.")
        recovery_ci = np.quantile(recovery_samples, [0.025, 0.975])
        metrics.append({
            "split": split,
            "donor_format": donor_format,
            "base_format": base_format,
            "site": site,
            "layer": layer,
            "eligible_triples": len(triple_ids),
            "removed_triples": len(all_triple_ids) - len(triple_ids),
            "eligible_ordered_prompts": eligible_count,
            "donor_flip_rate": float(donor_flip_counts.sum() / eligible_count),
            "donor_ci95_low": float(donor_ci[0]),
            "donor_ci95_high": float(donor_ci[1]),
            "control_flip_rate": float(control_flip_counts.sum() / eligible_count),
            "control_ci95_low": float(control_ci[0]),
            "control_ci95_high": float(control_ci[1]),
            "recovery": float(recovery),
            "recovery_ci95_low": float(recovery_ci[0]),
            "recovery_ci95_high": float(recovery_ci[1]),
        })
    return metrics


def _write_rows(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def _choose_cells(dev_metrics: list[dict]) -> dict:
    selected = {}
    for base_format in ("indian", "european"):
        candidates = [
            row for row in dev_metrics
            if row["donor_format"] == "western"
            and row["base_format"] == base_format
            and row["site"] in EVIDENCE_SITES
        ]
        if not candidates:
            raise ValueError(f"No dev candidate grid for western->{base_format}")
        site_order = {site: index for index, site in enumerate(EVIDENCE_SITES)}
        chosen = sorted(
            candidates,
            key=lambda row: (
                -(row["donor_flip_rate"] - row["control_flip_rate"]),
                -1 if row["layer"] == "embedding" else int(row["layer"]),
                site_order[row["site"]],
            ),
        )[0]
        selected[base_format] = {
            "donor_format": chosen["donor_format"],
            "base_format": chosen["base_format"],
            "site": chosen["site"],
            "layer": chosen["layer"],
            "dev_flip_difference": (
                chosen["donor_flip_rate"] - chosen["control_flip_rate"]
            ),
        }
    return selected


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value in ("True", "False"):
        return value == "True"
    raise ValueError(f"Unexpected boolean value: {value!r}")


def _accumulate_row(stats_by_cell, row: dict) -> None:
    cell_key = (row["donor_format"], row["base_format"], row["site"], row["layer"])
    triple_id = row["triple_id"]
    triple_stats = stats_by_cell[cell_key].setdefault(
        triple_id,
        {
            "eligible_count": 0,
            "donor_flip_count": 0,
            "control_flip_count": 0,
            "recovery_numerator": 0.0,
            "recovery_denominator": 0.0,
            "total_count": 0,
        },
    )
    eligible = _parse_bool(row["eligible"])
    triple_stats["total_count"] += 1
    if eligible:
        patched = row["patched_prediction"]
        base_prediction = row["base_prediction"]
        control_patched = row["control_patched_prediction"]
        triple_stats["eligible_count"] += 1
        triple_stats["donor_flip_count"] += int(
            patched != base_prediction and patched in ("A", "B")
        )
        triple_stats["control_flip_count"] += int(
            control_patched != base_prediction and control_patched in ("A", "B")
        )
        triple_stats["recovery_numerator"] += (
            float(row["patched_margin_donor_label"])
            - float(row["base_margin_donor_label"])
        )
        triple_stats["recovery_denominator"] += (
            float(row["donor_same_format_margin"])
            - float(row["base_margin_donor_label"])
        )


def _flush_and_sync(handle) -> None:
    handle.flush()
    os.fsync(handle.fileno())


def _load_completed_grid(raw_path: Path, sites: tuple[str, ...], num_layers: int):
    completed_keys = set()
    stats_by_cell = defaultdict(dict)
    if not raw_path.exists():
        return completed_keys, stats_by_cell
    expected_rows = 2 * (num_layers + 1) * len(sites)
    with raw_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == list(GRID_FIELDS), reader.fieldnames
        rows = list(reader)
    grouped = {}
    for row in rows:
        key = (row["donor_format"], row["base_format"], row["triple_id"])
        grouped.setdefault(key, []).append(row)
    kept_keys = []
    dropped = False
    for key, key_rows in grouped.items():
        if len(key_rows) > expected_rows:
            raise ValueError(f"Corrupt Stage 3 checkpoint for {key}")
        item_keys = {
            (row["order"], row["site"], row["layer"]) for row in key_rows
        }
        if len(key_rows) == expected_rows and len(item_keys) == expected_rows:
            kept_keys.append(key)
        else:
            dropped = True
    if dropped:
        tmp_path = raw_path.with_suffix(".csv.tmp")
        with tmp_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=GRID_FIELDS)
            writer.writeheader()
            for key in kept_keys:
                for row in grouped[key]:
                    writer.writerow(row)
            _flush_and_sync(handle)
        os.replace(tmp_path, raw_path)
        print(
            f"[stage3 checkpoint] dropped incomplete triples from {raw_path}",
            flush=True,
        )
    for key in kept_keys:
        completed_keys.add(key)
        for row in grouped[key]:
            _accumulate_row(stats_by_cell, row)
    return completed_keys, stats_by_cell


def _run_split(
    split: str,
    rows: list[dict],
    format_pairs: tuple[tuple[str, str], ...],
    model,
    tokenizer,
    device,
    output_dir: Path,
    seed: int,
    progress_every: int,
    config: dict,
    sites: tuple[str, ...] = ALL_SITES,
    time_budget_seconds: float | None = None,
):
    num_layers = int(model.config.num_hidden_layers)
    total = 2 * len(rows) * len(format_pairs)
    planned_forwards = total * (4 + (num_layers + 1) * len(sites) * 2)
    raw_path = output_dir / f"{split}_grid.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    completed_keys, stats_by_cell = _load_completed_grid(raw_path, sites, num_layers)
    completed = 2 * len(completed_keys)
    starting_completed = completed
    print(
        f"[stage3 {split}] planned {total} prompt variants and approximately "
        f"{planned_forwards:,} model forwards across sites={','.join(sites)}",
        flush=True,
    )
    if completed:
        print(
            f"[stage3 {split}] resuming: {completed}/{total} prompt variants "
            f"already saved in {raw_path}",
            flush=True,
        )
    started = time.monotonic()
    file_existed = raw_path.exists()
    raw_handle = raw_path.open(
        "a" if file_existed else "w", newline="", encoding="utf-8"
    )
    writer = csv.DictWriter(raw_handle, fieldnames=GRID_FIELDS)
    if not file_existed or raw_path.stat().st_size == 0:
        writer.writeheader()
        _flush_and_sync(raw_handle)
    incomplete = False
    try:
        for donor_format, base_format in format_pairs:
            for triple in rows:
                key = (donor_format, base_format, triple["triple_id"])
                if key in completed_keys:
                    continue
                if (
                    time_budget_seconds is not None
                    and time.monotonic() - started >= time_budget_seconds
                ):
                    incomplete = True
                    break
                order_results = [
                    _run_example(
                        model, tokenizer, example, donor_format, base_format, device, sites
                    )[0]
                    for example in _ordered_examples([triple])
                ]
                triple_eligible = _triple_is_eligible(order_results)
                for item_rows in order_results:
                    example_order = item_rows[0]["order"]
                    for row in item_rows:
                        row["eligible"] = triple_eligible
                        writer.writerow({field: row[field] for field in GRID_FIELDS})
                        _accumulate_row(stats_by_cell, row)
                    completed += 1
                    if completed % progress_every == 0 or completed == total:
                        elapsed = time.monotonic() - started
                        new_completed = completed - starting_completed
                        rate = new_completed / elapsed if elapsed else 0
                        eta = (total - completed) / rate if rate else 0
                        _flush_and_sync(raw_handle)
                        print(
                            f"[stage3 {split}] {completed}/{total} "
                            f"({completed / total:.1%}) {rate:.2f} items/s ETA {int(eta)}s "
                            f"format={donor_format}->{base_format} triple={triple['triple_id']} "
                            f"order={example_order}",
                            flush=True,
                        )
                _flush_and_sync(raw_handle)
                completed_keys.add(key)
            if incomplete:
                break
    finally:
        _flush_and_sync(raw_handle)
        raw_handle.close()
    if incomplete:
        print(
            f"[stage3 {split}] time budget reached at {completed}/{total}; "
            f"progress saved to {raw_path}. Rerun to continue.",
            flush=True,
        )
        return None, False
    metric_rows = _metric_rows(
        stats_by_cell,
        split,
        np.random.default_rng(seed),
        config["bootstrap_resamples"],
    )
    metric_path = output_dir / f"{split}_metrics.csv"
    _write_rows(metric_path, METRIC_FIELDS, metric_rows)
    print(f"Saved {raw_path} and {metric_path}", flush=True)
    return metric_rows, True


def _run_sanity_checks(model, tokenizer, example, device):
    format_key = "western"
    x, x_prime = int(example["x"]), int(example["x_prime"])
    _, base_encoded, base_positions = _encode_prompt(
        tokenizer, example, x, format_key
    )
    _, donor_encoded, donor_positions = _encode_prompt(
        tokenizer, example, x_prime, format_key
    )
    base_margin, _, base_activations = _capture_forward(
        model, tokenizer, base_encoded, base_positions, device
    )
    donor_margin, _, donor_activations = _capture_forward(
        model, tokenizer, donor_encoded, donor_positions, device
    )
    layers = int(model.config.num_hidden_layers)
    print("Running Stage 3 identity and hook sanity checks.", flush=True)
    for layer_index in range(-1, layers):
        for site in ALL_SITES:
            margin, _ = _patched_forward(
                model, tokenizer, base_encoded, base_positions, layer_index, site,
                base_activations[(layer_index, site)], device,
            )
            assert abs(margin - base_margin) < 1e-4
        print(
            f"[stage3 sanity] identity patches passed for "
            f"{'embedding' if layer_index == -1 else layer_index}",
            flush=True,
        )
    embedding_digits_margin, _ = _patched_forward(
        model, tokenizer, base_encoded, base_positions, -1, "digits",
        donor_activations[(-1, "digits")], device,
    )
    assert abs(embedding_digits_margin - donor_margin) < 1e-3
    for site in ALL_SITES:
        if site == "final":
            continue
        margin, _ = _patched_forward(
            model, tokenizer, base_encoded, base_positions, layers - 1, site,
            donor_activations[(layers - 1, site)], device,
        )
        assert abs(margin - base_margin) < 1e-4
    print("All Stage 3 intervention sanity checks passed.", flush=True)


def main(
    hf_token: str | None = None,
    time_budget_seconds: float | None = None,
) -> bool:
    with (ROOT / "config.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config["batch_size"] != 1 or config["torch_dtype"] != "float32":
        raise ValueError("Stage 3 requires batch_size=1 and float32 model weights.")
    if time_budget_seconds is None:
        time_budget_seconds = config.get("stage3_time_budget_seconds")
    if time_budget_seconds is not None and time_budget_seconds <= 0:
        time_budget_seconds = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Stage 3 requires a CUDA runtime; select a Colab T4 GPU.")
    torch.manual_seed(config["seed"]["stage3_dev"])
    torch.cuda.manual_seed_all(config["seed"]["stage3_dev"])
    dev_rows, test_rows = load_or_create_triples(config)
    print(
        f"Stage 3 triples: dev={len(dev_rows)} test={len(test_rows)}; "
        f"device={torch.cuda.get_device_name(device)}",
        flush=True,
    )
    output_dir = ROOT / "results" / "stage3"
    allowed_outputs = {
        "versions.txt", "run_info.txt", "sanity_checks_passed.txt",
        "dev_grid.csv", "dev_metrics.csv", "selected_cells.json",
        "test_grid.csv", "test_metrics.csv", "test_evidence_grid.csv",
    }
    if output_dir.exists():
        existing_outputs = {path.name for path in output_dir.iterdir() if path.is_file()}
        unexpected = sorted(existing_outputs - allowed_outputs)
        if unexpected:
            raise FileExistsError(
                "Stage 3 output directory contains unexpected files; "
                f"refusing to overwrite: {unexpected}"
            )
        if existing_outputs:
            print(
                f"Resuming Stage 3 from existing outputs in {output_dir}: "
                + ", ".join(sorted(existing_outputs)),
                flush=True,
            )
    model_id = config["primary_model"]
    revision = config["primary_model_revision"]
    tokenizer, model = load_primary_model(
        model_id, revision, dtype=torch.float32, token=hf_token
    )
    model.to(device)
    model.eval()
    assert tokenizer.is_fast
    output_dir.mkdir(parents=True, exist_ok=True)
    sanity_marker = output_dir / "sanity_checks_passed.txt"
    if sanity_marker.exists():
        print("Stage 3 sanity checks already passed in an earlier run; skipping.", flush=True)
    else:
        _run_sanity_checks(model, tokenizer, next(iter(_ordered_examples(dev_rows))), device)
        sanity_marker.write_text("sanity checks passed\n", encoding="utf-8")
    save_environment_versions(output_dir / "versions.txt", model_id, revision)
    run_info = "\n".join((
        "intervention=residual_output_replacement",
        "activation_site=decoder_block_output_or_embedding_output",
        "batch_size=1",
        f"dtype={config['torch_dtype']}",
        f"num_layers={model.config.num_hidden_layers}",
        f"hidden_size={model.config.hidden_size}",
        f"dev_triples={len(dev_rows)}",
        f"test_triples={len(test_rows)}",
        f"dev_seed={config['seed']['stage3_dev']}",
        f"test_seed={config['seed']['stage3_test']}",
        f"bootstrap_resamples={config['bootstrap_resamples']}",
        "test_format_pairs=" + ",".join(
            f"{donor}->{base}" for donor, base in FORMAT_PAIRS
        ),
        "test_sites=" + ",".join(ALL_SITES),
        "dev_selection_sites=" + ",".join(EVIDENCE_SITES),
        "selection_rule=western_to_indian_and_western_to_european_max_donor_minus_control_flip_rate",
    )) + "\n"
    run_info_path = output_dir / "run_info.txt"
    if run_info_path.exists():
        if run_info_path.read_text(encoding="utf-8") != run_info:
            raise ValueError(
                "Existing Stage 3 run_info.txt does not match the current configuration; "
                "refusing to resume a different run."
            )
    else:
        run_info_path.write_text(run_info, encoding="utf-8")

    dev_pairs = (("western", "indian"), ("western", "european"))
    dev_metrics, dev_complete = _run_split(
        "dev",
        dev_rows,
        dev_pairs,
        model,
        tokenizer,
        device,
        output_dir,
        seed=config["seed"]["stage3_dev"],
        progress_every=config["stage3_progress_every"],
        config=config,
        sites=EVIDENCE_SITES,
        time_budget_seconds=time_budget_seconds,
    )
    if not dev_complete:
        print(
            "Stage 3 dev split is incomplete. Rerun the Stage 3 cell to continue.",
            flush=True,
        )
        return False
    selected_path = output_dir / "selected_cells.json"
    if selected_path.exists():
        selected = json.loads(selected_path.read_text(encoding="utf-8"))
    else:
        selected = _choose_cells(dev_metrics)
        selected_path.write_text(
            json.dumps(selected, indent=2) + "\n", encoding="utf-8"
        )
    print(f"Dev-selected cells saved to {selected_path}", flush=True)

    test_metrics, test_complete = _run_split(
        "test",
        test_rows,
        FORMAT_PAIRS,
        model,
        tokenizer,
        device,
        output_dir,
        seed=config["seed"]["stage3_test"],
        progress_every=config["stage3_progress_every"],
        config=config,
        time_budget_seconds=time_budget_seconds,
    )
    if not test_complete:
        print(
            "Stage 3 test split is incomplete. Rerun the Stage 3 cell to continue.",
            flush=True,
        )
        return False
    selection_rows = [
        row for row in test_metrics
        if row["donor_format"] == "western"
        and row["base_format"] in ("indian", "european")
        and row["site"] in EVIDENCE_SITES
    ]
    _write_rows(output_dir / "test_evidence_grid.csv", METRIC_FIELDS, selection_rows)
    for base_format, cell in selected.items():
        row = next(
            item for item in test_metrics
            if item["donor_format"] == cell["donor_format"]
            and item["base_format"] == cell["base_format"]
            and item["site"] == cell["site"]
            and item["layer"] == cell["layer"]
        )
        print(
            f"GO/NO-GO western->{base_format} at dev-selected "
            f"{cell['site']}/{cell['layer']}: donor flip "
            f"{row['donor_flip_rate']:.4f} "
            f"[{row['donor_ci95_low']:.4f},{row['donor_ci95_high']:.4f}], "
            f"control {row['control_flip_rate']:.4f} "
            f"[{row['control_ci95_low']:.4f},{row['control_ci95_high']:.4f}]",
            flush=True,
        )
    indian_cell = selected["indian"]
    indian_test = next(
        row for row in test_metrics
        if row["donor_format"] == "western"
        and row["base_format"] == "indian"
        and row["site"] == indian_cell["site"]
        and row["layer"] == indian_cell["layer"]
    )
    passed = indian_test["donor_ci95_low"] > indian_test["control_ci95_high"]
    print(
        "Stage 3 western->indian go/no-go: "
        + ("GO" if passed else "NO-GO"),
        flush=True,
    )
    return True


if __name__ == "__main__":
    main()
