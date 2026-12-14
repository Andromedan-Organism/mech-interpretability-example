import csv

import numpy as np

from src.stats import _holm_adjust, _read_pair_results, analyze


def _write_rows(path, split, margin_shift):
    fields = (
        "split", "pair_id", "condition", "format", "pair_type", "digits",
        "order", "a_value", "b_value", "margin",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for pair_type, digits, start in (
            ("lead", "6", 40), ("lead", "7", 0), ("lead", "8", 10),
            ("late", "6", 50), ("late", "7", 20), ("late", "8", 30),
        ):
            for index in range(4):
                pair_id = f"{split}_{pair_type}_{digits}_{index}"
                for format_key in ("plain", "western", "indian", "european",
                                   "indian_dot", "fake_comma"):
                    shift = margin_shift.get(format_key, 0.0)
                    for order in ("AB", "BA"):
                        writer.writerow({
                            "split": split,
                            "pair_id": pair_id,
                            "condition": "main",
                            "format": format_key,
                            "pair_type": pair_type,
                            "digits": digits,
                            "order": order,
                            "a_value": start + index + (1 if order == "AB" else 2),
                            "b_value": start + index + (2 if order == "AB" else 1),
                            "margin": (1.0 if index % 2 == 0 else -1.0) + shift,
                        })
                for order in ("AB", "BA"):
                    writer.writerow({
                        "split": split,
                        "pair_id": pair_id,
                        "condition": "length_conflict",
                        "format": "plain",
                        "pair_type": "difflen",
                        "digits": "7-8",
                        "order": order,
                        "a_value": 1,
                        "b_value": 2,
                        "margin": 999.0,
                    })


def test_analysis_pairs_orders_excludes_redundant_length_conflict_plain(tmp_path):
    path = tmp_path / "behaviour.csv"
    _write_rows(path, "dev", {})
    results = _read_pair_results(path)
    assert all(key[0] == "main" for key in results)
    first = results[("main", "plain", "dev_lead_7_0")]
    assert first["margin"] == 1.0
    assert first["accuracy"] == 1.0


def test_holm_adjustment_is_monotone_in_sorted_p_values():
    adjusted = _holm_adjust([0.04, 0.01, 0.03])
    assert np.allclose(adjusted, [0.06, 0.03, 0.06])


def test_analysis_writes_pooled_and_cell_level_results(tmp_path):
    dev_path = tmp_path / "dev.csv"
    test_path = tmp_path / "test.csv"
    output_path = tmp_path / "stats.csv"
    _write_rows(dev_path, "dev", {})
    _write_rows(test_path, "test", {"western": 0.5, "indian": 1.0})

    rows = analyze(
        dev_path,
        test_path,
        output_path,
        resamples=100,
        permutations=100,
        seed=42,
    )

    pooled = next(
        row for row in rows
        if row["comparison"] == "western - plain"
        and row["scope"] == "primary_7_8_lead_late"
    )
    six_digit_european = next(
        row for row in rows
        if row["comparison"] == "european - plain"
        and row["scope"] == "secondary_6digit_lead_late"
    )
    assert pooled["effect_margin"] == 0.5
    assert pooled["n_pairs"] == 16
    assert pooled["holm_adjusted_p"] is not None
    assert six_digit_european["n_pairs"] == 8
    assert "ambiguous" in six_digit_european["interpretation_note"]
    assert six_digit_european["p_value"] is None
    assert output_path.exists()
    assert any(row["scope"] == "late_8" for row in rows)
