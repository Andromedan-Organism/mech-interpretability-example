FORMATS = ("plain", "western", "indian", "european", "indian_dot", "fake_comma")


def format_number(value: int, format_key: str) -> str:
    if format_key not in FORMATS:
        raise ValueError(f"Unknown format: {format_key}")
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("value must be an integer")
    text = str(value)
    if len(text) not in (6, 7, 8) or text.startswith("0"):
        raise ValueError("value must contain exactly 6, 7, or 8 digits")

    if format_key == "plain":
        return text
    if format_key == "western":
        groups = [text[-3:]]
        pos = len(text) - 3
        while pos > 0:
            start = max(0, pos - 3)
            groups.append(text[start:pos])
            pos = start
        return ",".join(reversed(groups))
    if format_key == "indian":
        if len(text) == 6:
            groups = [text[:1], text[1:3], text[3:]]
        elif len(text) == 7:
            groups = [text[:2], text[2:4], text[4:]]
        else:
            groups = [text[:1], text[1:3], text[3:5], text[5:]]
        return ",".join(groups)
    if format_key == "european":
        groups = [text[-3:]]
        pos = len(text) - 3
        while pos > 0:
            start = max(0, pos - 3)
            groups.append(text[start:pos])
            pos = start
        return ".".join(reversed(groups))
    if format_key == "indian_dot":
        return format_number(value, "indian").replace(",", ".")
    if format_key == "fake_comma":
        if len(text) == 6:
            sizes = [2, 1, 3]
        elif len(text) == 7:
            sizes = [3, 1, 3]
        else:
            sizes = [3, 1, 1, 3]
        groups = []
        pos = 0
        for size in sizes:
            groups.append(text[pos:pos + size])
            pos += size
        return ",".join(groups)
    raise AssertionError("unreachable")
