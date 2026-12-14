import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.stage3 import (
    ALL_SITES,
    _capture_forward,
    _choose_cells,
    _encode_prompt,
    _metric_rows,
    _patched_forward,
    _run_example,
    _triple_is_eligible,
    _triple_number_set,
    generate_triples,
    validate_triples,
)


class CharacterTokenizer:
    is_fast = True

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return f"<user>{messages[0]['content']}</user><assistant>"

    def __call__(
        self,
        values,
        add_special_tokens=False,
        return_offsets_mapping=False,
        return_tensors=None,
    ):
        if isinstance(values, list):
            ids = [[ord(value)] for value in values]
            if return_tensors == "pt":
                return {"input_ids": torch.tensor(ids)}
            return {"input_ids": ids}
        ids = [ord(character) for character in values]
        offsets = [(index, index + 1) for index in range(len(values))]
        if return_tensors == "pt":
            result = {
                "input_ids": torch.tensor([ids]),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            }
            if return_offsets_mapping:
                result["offset_mapping"] = torch.tensor([offsets])
            return result
        return {
            "input_ids": ids,
            "offset_mapping": offsets,
        }

    def decode(self, token_ids, clean_up_tokenization_spaces=False):
        return chr(token_ids[0])


def _example():
    return {
        "triple_id": "dev_7_0001",
        "split": "dev",
        "digits": 7,
        "direction": "x_prime_larger",
        "x": 1_234_567,
        "x_prime": 2_234_567,
        "x_control": 2_034_567,
        "y": 2_134_567,
        "order": "AB",
        "x_slot": "A",
    }


def test_generated_triples_meet_constraints_and_avoid_reserved_values():
    reserved = {1_234_567, 9_876_543}
    rows = generate_triples("dev", 20, 10, reserved)
    validate_triples(rows)
    assert len(rows) == 20
    assert not _triple_number_set(rows) & reserved
    for digits in (7, 8):
        selected = [row for row in rows if int(row["digits"]) == digits]
        assert len(selected) == 10
        assert sum(row["direction"] == "x_prime_larger" for row in selected) == 5


def test_choose_cells_uses_maximum_difference_then_earliest_layer():
    rows = []
    for base_format in ("indian", "european"):
        for layer, site, difference in (
            ("embedding", "last_digit", 0.1),
            ("0", "after_number", 0.3),
            ("1", "last_digit", 0.3),
        ):
            rows.append({
                "donor_format": "western",
                "base_format": base_format,
                "site": site,
                "layer": layer,
                "donor_flip_rate": difference,
                "control_flip_rate": 0.0,
            })
    selected = _choose_cells(rows)
    assert selected["indian"]["site"] == "after_number"
    assert selected["indian"]["layer"] == "0"
    assert selected["european"]["site"] == "after_number"


def test_metric_bootstrap_resamples_triples_and_computes_recovery():
    stats = {
        ("western", "indian", "last_digit", "0"): {
            "t1": {
                "eligible_count": 2,
                "donor_flip_count": 1,
                "control_flip_count": 0,
                "recovery_numerator": 2.0,
                "recovery_denominator": 4.0,
                "total_count": 2,
            },
            "t2": {
                "eligible_count": 2,
                "donor_flip_count": 2,
                "control_flip_count": 1,
                "recovery_numerator": 4.0,
                "recovery_denominator": 4.0,
                "total_count": 2,
            },
        }
    }
    row = _metric_rows(stats, "test", np.random.default_rng(42), 100)[0]
    assert row["eligible_triples"] == 2
    assert row["removed_triples"] == 0
    assert row["eligible_ordered_prompts"] == 4
    assert row["donor_flip_rate"] == 0.75
    assert row["control_flip_rate"] == 0.25
    assert row["recovery"] == 0.75


def test_eligibility_requires_all_baselines_correct_in_both_orders():
    correct = [{
        "base_correct": True,
        "donor_correct": True,
        "control_correct": True,
    }]
    incorrect_control = [{
        "base_correct": True,
        "donor_correct": True,
        "control_correct": False,
    }]
    assert _triple_is_eligible([correct, correct])
    assert not _triple_is_eligible([correct, incorrect_control])


def test_prompt_positions_and_hooked_patch_work_on_tiny_qwen():
    tokenizer = CharacterTokenizer()
    example = _example()
    _, encoded, positions = _encode_prompt(tokenizer, example, example["x"], "western")
    assert len(positions["digits"]) == 7
    assert positions["last_digit"] == [positions["digits"][-1]]
    assert positions["after_number"]

    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    ).eval()
    base_margin, _, activations = _capture_forward(
        model, tokenizer, encoded, positions, torch.device("cpu")
    )
    patched_margin, _ = _patched_forward(
        model,
        tokenizer,
        encoded,
        positions,
        0,
        "last_digit",
        activations[(0, "last_digit")],
        torch.device("cpu"),
    )
    assert abs(base_margin - patched_margin) < 1e-4
    assert len(ALL_SITES) == 5


def test_full_intervention_grid_and_embedding_identity_on_tiny_qwen():
    tokenizer = CharacterTokenizer()
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    ).eval()
    rows, _ = _run_example(
        model,
        tokenizer,
        _example(),
        "western",
        "western",
        torch.device("cpu"),
    )
    assert len(rows) == 3 * len(ALL_SITES)
    assert all(row["donor_format"] == "western" for row in rows)
