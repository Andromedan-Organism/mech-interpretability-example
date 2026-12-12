from src.data import PAIR_COUNTS, generate_all, generate_split


def test_exact_pair_counts():
    dev, test = generate_all()

    for (split, pair_type, digits), count in PAIR_COUNTS.items():
        rows = dev if split == "dev" else test
        key = (pair_type, digits if digits is not None else "7-8")
        assert sum(row["pair_type"] == pair_type and str(row["digits"]) == str(key[1]) for row in rows) == count


def test_no_duplicate_pairs_or_split_overlap():
    dev, test = generate_all()
    for rows in (dev, test):
        pairs = {(row["x"], row["y"]) for row in rows}
        assert len(pairs) == len(rows)
        assert all(row["x"] != row["y"] for row in rows)
    dev_numbers = {row[key] for row in dev for key in ("x", "y")}
    test_numbers = {row[key] for row in test for key in ("x", "y")}
    assert not dev_numbers & test_numbers


def test_generate_split_excludes_reserved_numbers():
    excluded = {1_000_001, 10_000_001}
    rows = generate_split("test", 1, excluded_numbers=excluded)
    generated_numbers = {row[key] for row in rows for key in ("x", "y")}
    assert not generated_numbers & excluded
