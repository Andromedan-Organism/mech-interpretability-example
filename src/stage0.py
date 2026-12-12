from pathlib import Path

import yaml
from transformers import AutoTokenizer

from src.data import generate_all, rendered_prompt, save_pairs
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
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=config["primary_model_revision"],
    )
    first_lead_pair = next(row for row in dev if row["pair_type"] == "lead")
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": rendered_prompt(first_lead_pair["x"], first_lead_pair["y"])}],
        tokenize=False,
        add_generation_prompt=True,
    )
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "rendered_prompt.txt").write_text(prompt, encoding="utf-8")

    encoding = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    assert len(encoding["offset_mapping"]) > 0
    answer_ids = tokenizer(["A", "B"], add_special_tokens=False)["input_ids"]
    assert len(answer_ids[0]) == 1
    assert len(answer_ids[1]) == 1
    save_environment_versions(
        ROOT / "results" / "versions.txt",
        model_id,
        config["primary_model_revision"],
    )

    print("OFFICIAL TOKENIZER TABLE")
    print("model|string|count|tokens")
    rows, _ = check_official_tokenizer(model_id, config["primary_model_revision"])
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
