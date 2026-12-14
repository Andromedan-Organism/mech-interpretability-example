import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.formats import FORMATS


ROOT = Path(__file__).resolve().parents[1]
H1 = (
    ("western", "plain"),
    ("indian", "plain"),
    ("european", "plain"),
    ("indian_dot", "plain"),
    ("fake_comma", "plain"),
)
H2 = (
    ("indian", "western"),
    ("european", "western"),
    ("indian", "fake_comma"),
)
PRIMARY_CELLS = (("lead", "7"), ("lead", "8"), ("late", "7"), ("late", "8"))
SECONDARY_6DIGIT_CELLS = (("lead", "6"), ("late", "6"))


def _read_pair_results(path: Path) -> dict:
    orders = defaultdict(dict)
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["condition"] == "length_conflict" and row["format"] == "plain":
                continue
            order_key = (row["condition"], row["format"], row["pair_id"])
            if row["order"] in orders[order_key]:
                raise ValueError(f"Duplicate order row for {order_key}/{row['order']}")
            orders[order_key][row["order"]] = row

    results = {}
    for (condition, format_key, pair_id), by_order in orders.items():
        if set(by_order) != {"AB", "BA"}:
            raise ValueError(
                f"Expected both AB and BA rows for {condition}/{format_key}/{pair_id}"
            )
        first, second = by_order["AB"], by_order["BA"]
        if (
            first["pair_type"] != second["pair_type"]
            or first["digits"] != second["digits"]
            or first["a_value"] != second["b_value"]
            or first["b_value"] != second["a_value"]
        ):
            raise ValueError(f"Unpaired order rows for {condition}/{format_key}/{pair_id}")
        margins = (float(first["margin"]), float(second["margin"]))
        results[(condition, format_key, pair_id)] = {
            "margin": sum(margins) / 2,
            "accuracy": sum(margin > 0 for margin in margins) / 2,
            "pair_type": first["pair_type"],
            "digits": first["digits"],
            "x": first["a_value"],
            "y": first["b_value"],
        }
    return results


def _holm_adjust(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        running_max = max(running_max, (count - rank) * p_values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


def _bootstrap_interval(
    differences_by_cell: list[np.ndarray],
    resamples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    bootstrap_means = np.zeros(resamples, dtype=np.float64)
    for values in differences_by_cell:
        sampled = rng.choice(values, size=(resamples, len(values)), replace=True)
        bootstrap_means += sampled.mean(axis=1) / len(differences_by_cell)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return float(low), float(high)


def _permutation_p_values(
    differences: np.ndarray,
    observed: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
    batch_size: int = 1000,
) -> np.ndarray:
    exceedances = np.zeros(len(observed), dtype=np.int64)
    for start in range(0, permutations, batch_size):
        count = min(batch_size, permutations - start)
        signs = rng.integers(0, 2, size=(count, differences.shape[0]), dtype=np.int8)
        signs = signs * 2 - 1
        permuted = signs.astype(np.float64) @ differences
        exceedances += np.count_nonzero(
            np.abs(permuted) >= np.abs(observed)[None, :] * differences.shape[0],
            axis=0,
        )
    return (exceedances + 1) / (permutations + 1)


def _format_pair(pair_results: dict, condition: str, format_key: str, pair_id: str) -> dict:
    try:
        return pair_results[(condition, format_key, pair_id)]
    except KeyError as error:
        raise ValueError(f"Missing pair output for {condition}/{format_key}/{pair_id}") from error


def _make_comparison(
    pair_results: dict,
    comparison: str,
    family: str,
    target: str,
    reference: str,
    cells: tuple[tuple[str, str], ...],
    rng: np.random.Generator,
    resamples: int,
    scope: str,
    p_value: float | None = None,
    adjusted_p: float | None = None,
    interpretation_note: str = "",
) -> dict:
    effects = []
    target_margins = []
    reference_margins = []
    target_accuracy = []
    reference_accuracy = []
    for pair_type, digits in cells:
        pair_ids = sorted(
            pair_id
            for condition, format_key, pair_id in pair_results
            if condition == "main"
            and format_key == reference
            and pair_results[(condition, format_key, pair_id)]["pair_type"] == pair_type
            and pair_results[(condition, format_key, pair_id)]["digits"] == digits
        )
        if not pair_ids:
            raise ValueError(f"No primary pairs for {pair_type}/{digits}")
        diffs = []
        for pair_id in pair_ids:
            ref = _format_pair(pair_results, "main", reference, pair_id)
            tgt = _format_pair(pair_results, "main", target, pair_id)
            diffs.append(tgt["margin"] - ref["margin"])
            target_margins.append(tgt["margin"])
            reference_margins.append(ref["margin"])
            target_accuracy.append(tgt["accuracy"])
            reference_accuracy.append(ref["accuracy"])
        effects.append(np.asarray(diffs, dtype=np.float64))

    effect = float(np.mean([values.mean() for values in effects]))
    low, high = _bootstrap_interval(effects, resamples, rng)
    return {
        "comparison": comparison,
        "family": family,
        "scope": scope,
        "target": target,
        "reference": reference,
        "effect_margin": effect,
        "ci95_low": low,
        "ci95_high": high,
        "accuracy_target": float(np.mean(target_accuracy)),
        "accuracy_reference": float(np.mean(reference_accuracy)),
        "n_pairs": int(sum(len(values) for values in effects)),
        "p_value": p_value,
        "holm_adjusted_p": adjusted_p,
        "interpretation_note": interpretation_note,
        "_differences_by_cell": effects,
    }


def _make_interaction(
    pair_results: dict,
    rng: np.random.Generator,
    resamples: int,
    p_value: float | None = None,
    cells: tuple[tuple[str, str], ...] = PRIMARY_CELLS,
    scope: str = "primary_7_8_lead_late",
    interpretation_note: str = "",
) -> dict:
    cell_differences = []
    accuracies = defaultdict(list)
    for pair_type, digits in cells:
        pair_ids = sorted(
            pair_id
            for condition, format_key, pair_id in pair_results
            if condition == "main"
            and format_key == "plain"
            and pair_results[(condition, format_key, pair_id)]["pair_type"] == pair_type
            and pair_results[(condition, format_key, pair_id)]["digits"] == digits
        )
        values = []
        for pair_id in pair_ids:
            western = _format_pair(pair_results, "main", "western", pair_id)
            indian = _format_pair(pair_results, "main", "indian", pair_id)
            european = _format_pair(pair_results, "main", "european", pair_id)
            indian_dot = _format_pair(pair_results, "main", "indian_dot", pair_id)
            values.append(
                (indian_dot["margin"] - indian["margin"])
                - (european["margin"] - western["margin"])
            )
            for format_key, result in (
                ("indian_dot", indian_dot),
                ("indian", indian),
                ("european", european),
                ("western", western),
            ):
                accuracies[format_key].append(result["accuracy"])
        if not values:
            raise ValueError(f"No primary pairs for {pair_type}/{digits}")
        cell_differences.append(np.asarray(values, dtype=np.float64))

    effect = float(np.mean([values.mean() for values in cell_differences]))
    low, high = _bootstrap_interval(cell_differences, resamples, rng)
    return {
        "comparison": "(indian_dot - indian) - (european - western)",
        "family": "secondary_interaction",
        "scope": scope,
        "target": "indian_dot-indian",
        "reference": "european-western",
        "effect_margin": effect,
        "ci95_low": low,
        "ci95_high": high,
        "accuracy_target": float(np.mean(accuracies["indian_dot"])),
        "accuracy_reference": float(np.mean(accuracies["indian"])),
        "accuracy_european": float(np.mean(accuracies["european"])),
        "accuracy_western": float(np.mean(accuracies["western"])),
        "n_pairs": int(sum(len(values) for values in cell_differences)),
        "p_value": p_value,
        "holm_adjusted_p": None,
        "interpretation_note": interpretation_note,
        "_differences_by_cell": cell_differences,
    }


def analyze(
    dev_path: Path,
    test_path: Path,
    output_path: Path,
    resamples: int = 10000,
    permutations: int = 100000,
    seed: int = 42,
) -> list[dict]:
    if resamples < 1 or permutations < 1:
        raise ValueError("Bootstrap and permutation counts must be positive.")
    dev = _read_pair_results(dev_path)
    test = _read_pair_results(test_path)
    for condition in ("main",):
        pair_signatures = {}
        for format_key in FORMATS:
            dev_ids = {
                pair_id for cond, fmt, pair_id in dev
                if cond == condition and fmt == format_key
            }
            test_ids = {
                pair_id for cond, fmt, pair_id in test
                if cond == condition and fmt == format_key
            }
            if dev_ids & test_ids:
                raise ValueError(f"Pair IDs overlap between dev and test for {format_key}")
            reference_ids = {
                pair_id for cond, fmt, pair_id in test
                if cond == condition and fmt == "plain"
            }
            if test_ids != reference_ids:
                raise ValueError(f"Pair IDs do not match across formats for {format_key}")
            for pair_id in test_ids:
                result = _format_pair(test, condition, format_key, pair_id)
                signature = (
                    result["x"], result["y"], result["pair_type"], result["digits"]
                )
                previous = pair_signatures.setdefault(pair_id, signature)
                if previous != signature:
                    raise ValueError(
                        f"Numeric pair differs across formats for {pair_id}/{format_key}"
                    )

    rng = np.random.default_rng(seed)
    results = []
    contrasts = [(name, "H1", target, reference) for name, (target, reference) in
                 zip(("western - plain", "indian - plain", "european - plain",
                      "indian_dot - plain", "fake_comma - plain"), H1)]
    contrasts += [(f"{target} - {reference}", "H2", target, reference)
                  for target, reference in H2]
    primary = [
        _make_comparison(
            test, name, family, target, reference, PRIMARY_CELLS, rng, resamples,
            "primary_7_8_lead_late",
        )
        for name, family, target, reference in contrasts
    ]

    differences = np.column_stack([
        np.concatenate(result["_differences_by_cell"]) for result in primary
    ])
    observed = differences.mean(axis=0)
    raw_p = _permutation_p_values(differences, observed, permutations, rng)
    for result, p_value in zip(primary, raw_p):
        result["p_value"] = float(p_value)
    h1_adjusted = _holm_adjust([float(primary[index]["p_value"]) for index in range(5)])
    h2_adjusted = _holm_adjust([float(primary[index]["p_value"]) for index in range(5, 8)])
    for index, adjusted in enumerate(h1_adjusted):
        primary[index]["holm_adjusted_p"] = adjusted
    for index, adjusted in enumerate(h2_adjusted, start=5):
        primary[index]["holm_adjusted_p"] = adjusted
    results.extend(primary)

    secondary_6 = []
    for name, family, target, reference in contrasts:
        note = (
            "European six-digit dot grouping is ambiguous (123.456 may be read as a decimal)."
            if target == "european"
            else ""
        )
        secondary_6.append(_make_comparison(
            test,
            name,
            family,
            target,
            reference,
            SECONDARY_6DIGIT_CELLS,
            rng,
            resamples,
            "secondary_6digit_lead_late",
            interpretation_note=note,
        ))
    results.extend(secondary_6)
    results.append(_make_interaction(
        test,
        rng,
        resamples,
        cells=SECONDARY_6DIGIT_CELLS,
        scope="secondary_6digit_lead_late",
        interpretation_note=(
            "European six-digit dot grouping is ambiguous (123.456 may be read as a decimal)."
        ),
    ))

    interaction = _make_interaction(test, rng, resamples)
    interaction_differences = np.concatenate(interaction["_differences_by_cell"])
    interaction_p = _permutation_p_values(
        interaction_differences[:, None],
        np.asarray([interaction_differences.mean()]),
        permutations,
        rng,
    )[0]
    interaction["p_value"] = float(interaction_p)
    results.append(interaction)

    subgroup_specs = (
        (pair_type, digits, ((pair_type, digits),))
        for pair_type, digits in PRIMARY_CELLS
    )
    for pair_type, digits, cell in subgroup_specs:
        for name, family, target, reference in contrasts:
            results.append(_make_comparison(
                test, name, family, target, reference, cell, rng, resamples,
                f"{pair_type}_{digits}",
            ))
        results.append(_make_interaction(
            test,
            rng,
            resamples,
            cells=cell,
            scope=f"{pair_type}_{digits}",
        ))
    for pair_type, digits in SECONDARY_6DIGIT_CELLS:
        for name, family, target, reference in contrasts:
            note = (
                "European six-digit dot grouping is ambiguous (123.456 may be read as a decimal)."
                if target == "european"
                else ""
            )
            results.append(_make_comparison(
                test, name, family, target, reference, ((pair_type, digits),),
                rng, resamples, f"{pair_type}_{digits}",
                interpretation_note=note,
            ))
        results.append(_make_interaction(
            test,
            rng,
            resamples,
            cells=((pair_type, digits),),
            scope=f"{pair_type}_{digits}",
            interpretation_note=(
                "European six-digit dot grouping is ambiguous (123.456 may be read as a decimal)."
            ),
        ))

    fields = (
        "comparison", "family", "scope", "target", "reference",
        "effect_margin", "ci95_low", "ci95_high", "accuracy_target",
        "accuracy_reference", "accuracy_european", "accuracy_western",
        "n_pairs", "p_value", "holm_adjusted_p", "interpretation_note",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({field: row.get(field) for field in fields})
    for result in primary:
        print(
            f"{result['family']} {result['comparison']}: "
            f"delta={result['effect_margin']:.6f} "
            f"95%CI=[{result['ci95_low']:.6f},{result['ci95_high']:.6f}] "
            f"p={result['p_value']:.6g} "
            f"Holm={result['holm_adjusted_p']:.6g} "
            f"accuracy={result['accuracy_reference']:.4f}->"
            f"{result['accuracy_target']:.4f} n={result['n_pairs']}",
            flush=True,
        )
    for result in secondary_6:
        note = f" note={result['interpretation_note']}" if result["interpretation_note"] else ""
        print(
            f"Secondary 6-digit {result['comparison']}: "
            f"delta={result['effect_margin']:.6f} "
            f"95%CI=[{result['ci95_low']:.6f},{result['ci95_high']:.6f}] "
            f"accuracy={result['accuracy_reference']:.4f}->"
            f"{result['accuracy_target']:.4f} n={result['n_pairs']}{note}",
            flush=True,
        )
    print(
        f"Secondary interaction: delta={interaction['effect_margin']:.6f} "
        f"95%CI=[{interaction['ci95_low']:.6f},{interaction['ci95_high']:.6f}] "
        f"p={interaction['p_value']:.6g} n={interaction['n_pairs']}",
        flush=True,
    )
    return results


def main() -> None:
    import yaml

    with (ROOT / "config.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    results_path = ROOT / "results" / "behaviour_stats.csv"
    analyze(
        ROOT / "results" / "behaviour_dev.csv",
        ROOT / "results" / "behaviour_test.csv",
        results_path,
        resamples=config["bootstrap_resamples"],
        permutations=config["permutation_resamples"],
        seed=config["stats_seed"],
    )
    (ROOT / "results" / "behaviour_stats_run_info.txt").write_text(
        "\n".join((
            "unit=pair",
            "order_aggregation=mean_of_AB_and_BA",
            "primary=equal_weight_mean_of_lead_late_7_and_8_digit_cells",
            f"bootstrap_resamples={config['bootstrap_resamples']}",
            f"sign_flip_permutations={config['permutation_resamples']}",
            "sign_flip_alternative=two_sided",
            f"analysis_seed={config['stats_seed']}",
            "holm_families=H1,H2",
            "excluded_rows=condition=length_conflict_and_format=plain",
            "primary_split=test",
        )) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
