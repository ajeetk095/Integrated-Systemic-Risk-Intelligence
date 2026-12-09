"""Small display-formatting helpers shared by the UI and the AI layer."""
from __future__ import annotations


def ordinal(x) -> str:
    """83 -> '83rd', 11 -> '11th'. Returns 'n/a' for missing values."""
    try:
        n = int(round(float(x)))
    except (TypeError, ValueError):
        return "n/a"
    if n != n:  # pragma: no cover - NaN never survives int()
        return "n/a"
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"
