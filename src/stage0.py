import csv
import sys
from pathlib import Path

import torch
import yaml
from transformers import AutoTokenizer

from src.data import generate_all, rendered_prompt, save_pairs
from src.formats import FORMATS, format_number
from src.model import check_official_tokenizer, save_environment_versions


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with (ROOT / "config.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    dev, test = generate_all()
    data_dir = ROOT / "data"
    save_pairs(data_dir / "dev_pairs.csv", dev)
    save_pairs(data_dir / "test_pairs.csv", test)

    model_id = config["primary_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": rendered_prompt(1234567, 7654321)}],
        tokenize=False,
        add_generation_prompt=True,
    )
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "rendered_prompt.txt").write_text(prompt, encoding="utf-8")

    encoding = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    assert len(encoding["offset_mapping"]) > 0
    save_environment_versions(
        ROOT / "results" / "versions.txt",
        model_id,
        config["primary_model_revision"],
    )

    print("OFFICIAL TOKENIZER TABLE")
    print("model|string|count|tokens")
    rows, _ = check_official_tokenizer(model_id)
    for row in rows:
        print(f"{model_id}|{row['string']}|{row['count']}|{' '.join(row['tokens'])}")

    print("TEN SAMPLES PER PAIR TYPE")
    for pair_type in ("lead", "late", "difflen"):
        samples = [row for row in dev if row["pair_type"] == pair_type][:10]
        print(pair_type)
        for row in samples:
            print(row["x"], row["y"])

    print("RENDERED PROMPT")
    print(prompt)


if __name__ == "__main__":
    main()
