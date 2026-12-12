import csv
from types import SimpleNamespace

import pytest
import torch

from src.behaviour import _score_example, _summarize, iter_condition_examples, run_split


def test_condition_counts_and_balanced_orders():
    rows = [
        {"pair_id": "lead1", "split": "dev", "pair_type": "lead", "digits": 7, "x": 1_234_567, "y": 2_345_678},
        {"pair_id": "diff1", "split": "dev", "pair_type": "difflen", "digits": "7-8", "x": 1_234_567, "y": 12_345_678},
    ]
    examples = list(iter_condition_examples(rows))
    assert len(examples) == 52

    for condition in ("main", "stated_format"):
        selected = [row for row in examples if row["condition"] == condition]
        for pair_id in ("lead1", "diff1"):
            for format_key in ("plain", "western", "indian", "european"):
                orders = [
                    row["order"]
                    for row in selected
                    if row["pair_id"] == pair_id and row["format"] == format_key
                ]
                assert orders == ["AB", "BA"]


def test_length_conflict_keeps_shorter_value_as_longer_formatted_string():
    row = {
        "pair_id": "diff1",
        "split": "dev",
        "pair_type": "difflen",
        "digits": "7-8",
        "x": 1_234_567,
        "y": 12_345_678,
    }
    examples = [
        example
        for example in iter_condition_examples([row])
        if example["condition"] == "length_conflict" and example["format"] == "indian"
    ]
    ab = next(example for example in examples if example["order"] == "AB")
    assert ab["a_value"] < ab["b_value"]
    assert len(ab["user_message"].splitlines()[1].split(": ", 1)[1]) > len(str(ab["b_value"]))
    assert ab["format_a"] == "indian"
    assert ab["format_b"] == "plain"


def test_stated_format_is_first_line_and_prompt_remains_exact():
    row = {
        "pair_id": "lead1",
        "split": "dev",
        "pair_type": "lead",
        "digits": 7,
        "x": 1_234_567,
        "y": 2_345_678,
    }
    example = next(
        example for example in iter_condition_examples([row])
        if example["condition"] == "stated_format" and example["format"] == "plain" and example["order"] == "AB"
    )
    assert example["user_message"].splitlines()[0] == "The numbers are written without separators."
    assert example["user_message"].splitlines()[1:] == [
        "Which number is larger?",
        "A: 1234567",
        "B: 2345678",
        "Answer with only the letter A or B.",
    ]


def test_score_uses_last_position_and_correct_letter_margin():
    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return messages[0]["content"]

        def __call__(self, prompt, add_special_tokens, return_tensors):
            return {
                "input_ids": torch.tensor([[1, 2]]),
                "attention_mask": torch.tensor([[1, 1]]),
            }

        def convert_ids_to_tokens(self, token_id):
            return {4: "A", 5: "B", 6: "other"}[token_id]

    class FakeModel:
        def __call__(self, input_ids, attention_mask):
            logits = torch.zeros((1, 2, 7))
            logits[0, 0, 4] = 100
            logits[0, 1, 5] = 3
            logits[0, 1, 4] = 1
            return SimpleNamespace(logits=logits)

    example = {"user_message": "prompt", "correct_letter": "B"}
    scores = _score_example(FakeModel(), FakeTokenizer(), torch.device("cpu"), example, 4, 5)
    assert scores["logit_a"] == 1
    assert scores["logit_b"] == 3
    assert scores["margin"] == 2
    assert scores["top_token"] == "B"
    assert scores["top_is_a_or_b"]


def test_summary_stops_when_top_token_is_not_a_or_b(tmp_path):
    output_path = tmp_path / "behaviour_dev.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("condition", "format", "margin", "top_is_a_or_b"),
        )
        writer.writeheader()
        writer.writerow({
            "condition": "main",
            "format": "plain",
            "margin": 1.0,
            "top_is_a_or_b": False,
        })

    with pytest.raises(RuntimeError, match="below 95%"):
        _summarize(output_path, "dev")


def test_run_split_reports_prompt_progress(tmp_path, capsys, monkeypatch):
    class FakeTokenizer:
        def __call__(self, values, add_special_tokens):
            return {"input_ids": [[4], [5]]}

    def fake_score(model, tokenizer, device, example, answer_a_id, answer_b_id):
        return {
            "logit_a": 1.0,
            "logit_b": 0.0,
            "margin": 1.0,
            "top_token": "A",
            "top_token_id": 4,
            "top_is_a_or_b": True,
        }

    monkeypatch.setattr("src.behaviour._score_example", fake_score)
    rows = [{
        "pair_id": "lead1",
        "split": "dev",
        "pair_type": "lead",
        "digits": 7,
        "x": 1_234_567,
        "y": 2_345_678,
    }]
    run_split(
        "dev",
        rows,
        model=None,
        tokenizer=FakeTokenizer(),
        device=torch.device("cpu"),
        output_dir=tmp_path,
        progress_every=10,
        progress_interval_seconds=3600,
    )
    output = capsys.readouterr().out
    assert "[dev] Starting 1 pairs; 20 prompts" in output
    assert "[dev] 10/20" in output
    assert "[dev] 20/20 (100.0%)" in output
    assert len((tmp_path / "behaviour_dev.csv").read_text(encoding="utf-8").splitlines()) == 21
