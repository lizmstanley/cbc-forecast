def text(value: object) -> str:
    """@raises ValueError: not a non-empty string."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"expected text, got {value!r}")
    return value


def number(value: object) -> float:
    """@raises ValueError: not an int or float; a bool is not a number here."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"expected a number, got {value!r}")
    return float(value)
