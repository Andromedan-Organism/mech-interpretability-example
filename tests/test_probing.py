import math

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.probing import (
    _find_last_digit_token_index,
    build_probe_examples,
    extract_format_features,
    fit_linear_probes,
    predict_linear_probes,
)


class CharacterTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return f"<system></system><user>{messages[0]['content']}</user><assistant>"

    def __call__(self, rendered, add_special_tokens, return_offsets_mapping):
        return {
            "input_ids": [ord(character) for character in rendered],
            "offset_mapping": [(index, index + 1) for index in range(len(rendered))],
        }

    def decode(self, token_ids, clean_up_tokenization_spaces=False):
        return chr(token_ids[0])


def test_build_probe_examples_uses_each_number_once_in_a_position():
    rows = [
        {"pair_id": "p1", "x": 1_234_567, "y": 2_345_678},
        {"pair_id": "p2", "x": 3_456_789, "y": 4_567_890},
    ]
    examples = build_probe_examples(rows)
    assert len(examples) == 4
    assert len({example["value"] for example in examples}) == 4
    assert [example["order"] for example in examples] == ["AB", "BA", "AB", "BA"]
    assert examples[0]["label"] == math.log10(1_234_567)
    assert examples[1]["label"] == math.log10(2_345_678)


def test_last_digit_position_resolves_character_offset():
    rendered = "system\nA: 1,23,456\nB: 123456"
    input_ids = [ord(character) for character in rendered]
    offsets = [(index, index + 1) for index in range(len(rendered))]
    number_text = "1,23,456"
    position = _find_last_digit_token_index(
        CharacterTokenizer(),
        rendered,
        number_text,
        input_ids,
        offsets,
    )
    assert rendered[offsets[position][0]:offsets[position][1]] == "6"


def test_extract_features_reads_each_decoder_layer_at_a_last_digit():
    config = Qwen2Config(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(config).eval()
    rows = [{"pair_id": "p1", "x": 1_234_567, "y": 2_345_678}]
    examples = build_probe_examples(rows)
    features = extract_format_features(
        model,
        CharacterTokenizer(),
        examples,
        "indian",
        torch.device("cpu"),
        num_layers=2,
        hidden_size=16,
        progress_every=10,
    )
    assert features.shape == (2, 2, 16)
    assert torch.isfinite(features).all()


def test_linear_probe_recovers_linear_label_and_shuffled_control_is_reproducible():
    generator = torch.Generator().manual_seed(7)
    features = torch.randn((40, 2, 4), generator=generator)
    labels = 1.5 * features[:, 0, 0] - 0.75 * features[:, 0, 2] + 4.0
    probe = fit_linear_probes(features, labels)
    predictions = predict_linear_probes(features, probe)
    assert torch.mean((predictions[:, 0] - labels.double()) ** 2) < 1e-12

    control_a = fit_linear_probes(features, labels, shuffle_labels=True, seed=13)
    control_b = fit_linear_probes(features, labels, shuffle_labels=True, seed=13)
    assert torch.equal(control_a["weight"], control_b["weight"])
    assert torch.equal(control_a["bias"], control_b["bias"])
