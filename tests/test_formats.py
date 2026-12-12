import pytest

from src.formats import format_number


EXPECTED = {
    123456: {
        "plain": "123456",
        "western": "123,456",
        "indian": "1,23,456",
        "european": "123.456",
        "indian_dot": "1.23.456",
        "fake_comma": "12,3,456",
    },
    1234567: {
        "plain": "1234567",
        "western": "1,234,567",
        "indian": "12,34,567",
        "european": "1.234.567",
        "indian_dot": "12.34.567",
        "fake_comma": "123,4,567",
    },
    12345678: {
        "plain": "12345678",
        "western": "12,345,678",
        "indian": "1,23,45,678",
        "european": "12.345.678",
        "indian_dot": "1.23.45.678",
        "fake_comma": "123,4,5,678",
    },
}


@pytest.mark.parametrize("value, formats", EXPECTED.items())
def test_every_format_cell(value, formats):
    for format_key, expected in formats.items():
        assert format_number(value, format_key) == expected


@pytest.mark.parametrize("value", [12345, 123456789, 0])
def test_rejects_out_of_range_values(value):
    with pytest.raises(ValueError):
        format_number(value, "plain")

