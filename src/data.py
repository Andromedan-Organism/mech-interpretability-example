import csv
import random
from pathlib import Path


PAIR_COUNTS = {
    ("dev", "lead", 7): 100,
    ("dev", "lead", 8): 100,
    ("test", "lead", 7): 250,
    ("test", "lead", 8): 250,
    ("dev", "late", 7): 100,
    ("dev", "late", 8): 100,
    ("test", "late", 7): 250,
    ("test", "late", 8): 250,
    ("dev", "difflen", None): 200,
    ("test", "difflen", None): 500,
    ("dev", "lead", 6): 100,
    ("test", "lead", 6): 200,
    ("dev", "late", 6): 100,
    ("test", "late", 6): 200,
}


def generate_lead(rng: random.Random, digits: int) -> tuple[int, int]:
    while True:
        x = rng.randint(10 ** (digits - 1), 10 ** digits - 1)
        y = rng.randint(10 ** (digits - 1), 10 ** digits - 1)
        sx, sy = str(x), str(y)
        if x != y and sx[0] != sy[0]:
            return x, y


def generate_late(rng: random.Random, digits: int) -> tuple[int, int]:
    k = rng.randint(2, min(4, digits - 2))
    while True:
        x = rng.randint(10 ** (digits - 1), 10 ** digits - 1)
        y = rng.randint(10 ** (digits - 1), 10 ** digits - 1)
        sx, sy = str(x), str(y)
        if x != y and sx[:k] == sy[:k] and sx[k] != sy[k]:
            return x, y


def generate_difflen(rng: random.Random) -> tuple[int, int]:
    while True:
        x = rng.randint(1_000_000, 9_999_999)
        y = rng.randint(10_000_000, 99_999_999)
        if x != y:
            return x, y


def generate_split(split: str, seed: int, excluded_numbers: set[int] | None = None) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    used_numbers = set(excluded_numbers or ())
    pair_number = 0

    for (row_split, pair_type, digits), count in PAIR_COUNTS.items():
        if row_split != split:
            continue
        for _ in range(count):
            while True:
                if pair_type == "lead":
                    x, y = generate_lead(rng, digits)
                elif pair_type == "late":
                    x, y = generate_late(rng, digits)
                else:
                    x, y = generate_difflen(rng)
                if x not in used_numbers and y not in used_numbers:
                    used_numbers.update((x, y))
                    break
            pair_number += 1
            rows.append({
                "pair_id": f"{split}_{pair_type}_{digits if digits is not None else 'difflen'}_{pair_number}",
                "split": split,
                "pair_type": pair_type,
                "digits": digits if digits is not None else "7-8",
                "x": x,
                "y": y,
            })
    return rows


def generate_all() -> tuple[list[dict], list[dict]]:
    dev = generate_split("dev", 0)
    dev_numbers = {row[key] for row in dev for key in ("x", "y")}
    test = generate_split("test", 1, excluded_numbers=dev_numbers)
    test_numbers = {row[key] for row in test for key in ("x", "y")}
    if dev_numbers & test_numbers:
        raise AssertionError("A number appears in both dev and test")
    return dev, test


def save_pairs(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["pair_id", "split", "pair_type", "digits", "x", "y"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rendered_prompt(x: int, y: int) -> str:
    return (
        f"Which number is larger?\n"
        f"A: {x}\n"
        f"B: {y}\n"
        f"Answer with only the letter A or B."
    )
