import csv
import gzip
import math
import time
from pathlib import Path

import torch
import yaml

from src.data import rendered_prompt
from src.formats import FORMATS, format_number
from src.model import load_primary_model, save_environment_versions


ROOT = Path(__file__).resolve().parents[1]
PREDICTION_FIELDS = (
    "split",
    "pair_id",
    "order",
    "value",
    "partner_value",
    "log10_value",
    "source_format",
    "target_format",
    "layer",
    "prediction",
    "shuffled_prediction",
)
METRIC_FIELDS = (
    "split",
    "source_format",
    "target_format",
    "layer",
    "n_train",
    "n_test",
    "r2",
    "mse",
    "shuffled_r2",
    "shuffled_mse",
)


def build_probe_examples(rows: list[dict]) -> list[dict]:
    examples = []
    seen_numbers = set()
    for row in rows:
        x, y = int(row["x"]), int(row["y"])
        for order, value, partner_value in (("AB", x, y), ("BA", y, x)):
            if value in seen_numbers:
                raise AssertionError(f"Number appears in more than one probe sample: {value}")
            seen_numbers.add(value)
            examples.append({
                "pair_id": row["pair_id"],
                "order": order,
                "value": value,
                "partner_value": partner_value,
                "label": math.log10(value),
            })
    assert len(examples) == 2 * len(rows)
    return examples


def _find_last_digit_token_index(
    tokenizer,
    rendered: str,
    number_text: str,
    input_ids: list[int],
    offsets: list[tuple[int, int]],
) -> int:
    marker = f"A: {number_text}"
    marker_start = rendered.find(marker)
    assert marker_start >= 0
    assert rendered.find(marker, marker_start + len(marker)) == -1
    number_start = marker_start + len("A: ")
    last_digit_offset = number_start + len(number_text) - 1
    assert number_text[-1].isdigit()

    for token_id, (start, end) in zip(input_ids, offsets):
        if end > start:
            assert rendered[start:end] == tokenizer.decode(
                [token_id],
                clean_up_tokenization_spaces=False,
            )

    char_to_token = {}
    for char_offset in range(number_start, number_start + len(number_text)):
        candidates = [
            token_index
            for token_index, (start, end) in enumerate(offsets)
            if start <= char_offset < end
        ]
        assert len(candidates) == 1, (number_text, char_offset, candidates)
        token_index = candidates[0]
        start, end = offsets[token_index]
        assert rendered[start:end] == number_text[char_offset - number_start]
        assert end - start == 1
        char_to_token[char_offset] = token_index
    return char_to_token[last_digit_offset]


def _encode_probe_prompt(tokenizer, example: dict, format_key: str):
    a_text = format_number(example["value"], format_key)
    b_text = format_number(example["partner_value"], format_key)
    user_message = rendered_prompt(a_text, b_text)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    input_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    assert len(input_ids) == len(offsets) and input_ids
    target_position = _find_last_digit_token_index(
        tokenizer,
        rendered,
        a_text,
        input_ids,
        offsets,
    )
    return torch.tensor([input_ids], dtype=torch.long), target_position


def extract_format_features(
    model,
    tokenizer,
    examples: list[dict],
    format_key: str,
    device: torch.device,
    num_layers: int,
    hidden_size: int,
    progress_every: int,
) -> torch.Tensor:
    if progress_every < 1:
        raise ValueError("probe_progress_every must be at least 1.")
    features = torch.empty(
        (len(examples), num_layers, hidden_size),
        dtype=torch.float32,
    )
    started = time.monotonic()
    for sample_index, example in enumerate(examples):
        input_ids, target_position = _encode_probe_prompt(tokenizer, example, format_key)
        input_ids = input_ids.to(device)
        attention_mask = torch.ones_like(input_ids)
        with torch.no_grad():
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=True,
                tie_last_hidden_states=False,
            )
        hidden_states = output.hidden_states
        assert hidden_states is not None
        assert len(hidden_states) == num_layers + 1
        layer_features = []
        for layer_state in hidden_states[1:]:
            assert layer_state.shape == (1, input_ids.shape[1], hidden_size)
            layer_features.append(layer_state[0, target_position].detach().to("cpu"))
        features[sample_index] = torch.stack(layer_features)

        completed = sample_index + 1
        if completed % progress_every == 0 or completed == len(examples):
            elapsed = time.monotonic() - started
            rate = completed / elapsed if elapsed else 0.0
            remaining = (len(examples) - completed) / rate if rate else 0.0
            print(
                f"[probe {format_key}] {completed}/{len(examples)} "
                f"({completed / len(examples):.1%}) | {rate:.2f} prompts/s | "
                f"ETA {int(remaining)}s",
                flush=True,
            )
    return features


def fit_linear_probes(
    features: torch.Tensor,
    labels: torch.Tensor,
    shuffle_labels: bool = False,
    seed: int = 0,
    progress_label: str = "probe",
) -> dict:
    assert features.ndim == 3
    assert labels.ndim == 1 and labels.shape[0] == features.shape[0]
    num_samples, num_layers, hidden_size = features.shape
    if num_samples <= hidden_size + 1:
        raise ValueError(
            f"Need more training numbers than hidden features plus intercept: "
            f"{num_samples} <= {hidden_size + 1}"
        )

    targets = labels.detach().to(device="cpu", dtype=torch.float64)
    if shuffle_labels:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        targets = targets[torch.randperm(num_samples, generator=generator)]

    means = torch.empty((num_layers, hidden_size), dtype=torch.float64)
    scales = torch.empty_like(means)
    weights = torch.empty_like(means)
    biases = torch.empty((num_layers,), dtype=torch.float64)

    for layer_index in range(num_layers):
        layer_features = features[:, layer_index, :].to(dtype=torch.float64)
        mean = layer_features.mean(dim=0)
        scale = layer_features.std(dim=0, unbiased=False)
        scale = torch.where(scale > 1e-12, scale, torch.ones_like(scale))
        normalized = (layer_features - mean) / scale
        design = torch.cat(
            (torch.ones((num_samples, 1), dtype=torch.float64), normalized),
            dim=1,
        )
        solution = torch.linalg.lstsq(design, targets.unsqueeze(1)).solution[:, 0]
        assert torch.isfinite(solution).all()
        means[layer_index] = mean
        scales[layer_index] = scale
        biases[layer_index] = solution[0]
        weights[layer_index] = solution[1:]
        print(
            f"[{progress_label}] fitted layer {layer_index + 1}/{num_layers}",
            flush=True,
        )

    return {
        "mean": means,
        "scale": scales,
        "weight": weights,
        "bias": biases,
    }


def predict_linear_probes(features: torch.Tensor, probes: dict) -> torch.Tensor:
    assert features.ndim == 3
    normalized = (
        features.to(dtype=torch.float64) - probes["mean"].unsqueeze(0)
    ) / probes["scale"].unsqueeze(0)
    return (
        (normalized * probes["weight"].unsqueeze(0)).sum(dim=2)
        + probes["bias"].unsqueeze(0)
    )


def _load_pair_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No pairs found in {path}")
    return rows


def _write_run_info(
    path: Path,
    model_id: str,
    revision: str,
    num_layers: int,
    hidden_size: int,
    train_count: int,
    test_count: int,
    seed: int,
) -> None:
    path.write_text(
        "\n".join((
            f"model={model_id}",
            f"model_revision={revision}",
            "probe=ordinary_least_squares_with_intercept",
            "target=log10(number)",
            "feature_scaling=per_layer_train_mean_and_standard_deviation",
            "feature=decoder_layer_output_at_last_digit_of_number_A",
            "final_layer_capture=pre_final_norm",
            "format_transfer=all_six_source_formats_to_all_six_target_formats",
            "train_split=dev",
            "evaluation_split=test",
            f"num_layers={num_layers}",
            f"hidden_size={hidden_size}",
            f"train_numbers_per_format={train_count}",
            f"test_numbers_per_format={test_count}",
            f"shuffled_label_seed={seed}",
            "metrics=R2,MSE",
        )) + "\n",
        encoding="utf-8",
    )


def main(hf_token: str | None = None) -> None:
    with (ROOT / "config.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Stage 2 requires a CUDA runtime; select the Colab T4 GPU.")
    if config["torch_dtype"] != "float32":
        raise ValueError("Stage 2 requires float32 model weights.")
    progress_every = config["probe_progress_every"]
    if progress_every < 1:
        raise ValueError("probe_progress_every must be at least 1.")

    model_id = config["primary_model"]
    revision = config["primary_model_revision"]
    print(f"device={torch.cuda.get_device_name(device)}", flush=True)
    tokenizer, model = load_primary_model(
        model_id,
        revision,
        dtype=torch.float32,
        token=hf_token,
    )
    model.to(device)
    model.eval()
    assert tokenizer.is_fast

    num_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    assert num_layers > 0 and hidden_size > 0

    dev_rows = _load_pair_rows(ROOT / "data" / "dev_pairs.csv")
    test_rows = _load_pair_rows(ROOT / "data" / "test_pairs.csv")
    dev_examples = build_probe_examples(dev_rows)
    test_examples = build_probe_examples(test_rows)
    dev_numbers = {example["value"] for example in dev_examples}
    test_numbers = {example["value"] for example in test_examples}
    assert not dev_numbers & test_numbers

    answer_ids = tokenizer(["A", "B"], add_special_tokens=False)["input_ids"]
    assert len(answer_ids[0]) == len(answer_ids[1]) == 1
    print(
        f"layers={num_layers} hidden_size={hidden_size} "
        f"train_numbers={len(dev_examples)} test_numbers={len(test_examples)}",
        flush=True,
    )

    output_dir = ROOT / "results" / "probes"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_environment_versions(output_dir / "versions.txt", model_id, revision)
    _write_run_info(
        output_dir / "run_info.txt",
        model_id,
        revision,
        num_layers,
        hidden_size,
        len(dev_examples),
        len(test_examples),
        config["probe_seed"],
    )

    probes_by_source = {}
    dev_labels = torch.tensor(
        [example["label"] for example in dev_examples],
        dtype=torch.float64,
    )
    for source_index, source_format in enumerate(FORMATS):
        print(f"[probe] extracting dev activations for source={source_format}", flush=True)
        train_features = extract_format_features(
            model,
            tokenizer,
            dev_examples,
            source_format,
            device,
            num_layers,
            hidden_size,
            progress_every,
        )
        label_seed = config["probe_seed"] + source_index
        probes_by_source[source_format] = {
            "true": fit_linear_probes(
                train_features,
                dev_labels,
                progress_label=f"probe fit {source_format}",
            ),
            "shuffled": fit_linear_probes(
                train_features,
                dev_labels,
                shuffle_labels=True,
                seed=label_seed,
                progress_label=f"shuffled fit {source_format}",
            ),
        }
        del train_features

    metrics_path = output_dir / "metrics.csv"
    predictions_path = output_dir / "predictions.csv.gz"
    metric_rows = []
    labels = torch.tensor(
        [example["label"] for example in test_examples],
        dtype=torch.float64,
    )
    total_sum_squares = ((labels - labels.mean()) ** 2).sum()
    assert total_sum_squares > 0

    with gzip.open(predictions_path, "wt", newline="", encoding="utf-8") as prediction_file:
        prediction_writer = csv.DictWriter(prediction_file, fieldnames=PREDICTION_FIELDS)
        prediction_writer.writeheader()
        for target_format in FORMATS:
            print(f"[probe] extracting test activations for target={target_format}", flush=True)
            test_features = extract_format_features(
                model,
                tokenizer,
                test_examples,
                target_format,
                device,
                num_layers,
                hidden_size,
                progress_every,
            )
            for source_format in FORMATS:
                true_predictions = predict_linear_probes(
                    test_features,
                    probes_by_source[source_format]["true"],
                )
                shuffled_predictions = predict_linear_probes(
                    test_features,
                    probes_by_source[source_format]["shuffled"],
                )
                true_residuals = true_predictions - labels.unsqueeze(1)
                shuffled_residuals = shuffled_predictions - labels.unsqueeze(1)
                true_sse = (true_residuals**2).sum(dim=0)
                shuffled_sse = (shuffled_residuals**2).sum(dim=0)
                true_mse = true_sse / len(test_examples)
                shuffled_mse = shuffled_sse / len(test_examples)
                true_r2 = 1.0 - true_sse / total_sum_squares
                shuffled_r2 = 1.0 - shuffled_sse / total_sum_squares

                for layer_index in range(num_layers):
                    metric_rows.append({
                        "split": "test",
                        "source_format": source_format,
                        "target_format": target_format,
                        "layer": layer_index,
                        "n_train": len(dev_examples),
                        "n_test": len(test_examples),
                        "r2": float(true_r2[layer_index]),
                        "mse": float(true_mse[layer_index]),
                        "shuffled_r2": float(shuffled_r2[layer_index]),
                        "shuffled_mse": float(shuffled_mse[layer_index]),
                    })

                for sample_index, example in enumerate(test_examples):
                    for layer_index in range(num_layers):
                        prediction_writer.writerow({
                            "split": "test",
                            "pair_id": example["pair_id"],
                            "order": example["order"],
                            "value": example["value"],
                            "partner_value": example["partner_value"],
                            "log10_value": example["label"],
                            "source_format": source_format,
                            "target_format": target_format,
                            "layer": layer_index,
                            "prediction": float(true_predictions[sample_index, layer_index]),
                            "shuffled_prediction": float(shuffled_predictions[sample_index, layer_index]),
                        })
                prediction_file.flush()
                print(
                    f"[probe] evaluated source={source_format} target={target_format}",
                    flush=True,
                )
            del test_features

    with metrics_path.open("w", newline="", encoding="utf-8") as metric_file:
        writer = csv.DictWriter(metric_file, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(metric_rows)

    print(f"Saved metrics: {metrics_path}", flush=True)
    print(f"Saved per-item predictions: {predictions_path}", flush=True)
    print("Stage 2 complete. Probe results are descriptive, not causal.", flush=True)


if __name__ == "__main__":
    main()
