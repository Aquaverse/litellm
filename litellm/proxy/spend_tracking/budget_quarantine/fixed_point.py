"""Fixed-point nano-USD helpers preventing floating-point budget drift."""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Final

NANO_USD_SCALE: Final[int] = 1_000_000_000
_NANO_MULTIPLIER: Final[Decimal] = Decimal(NANO_USD_SCALE)
_ONE_NANO: Final[Decimal] = Decimal(1)


def _to_non_negative_decimal(value: Decimal | float | str) -> Decimal:
    if isinstance(value, bool):
        raise TypeError("Boolean value cannot be converted to nano-USD")
    try:
        dec: Final[Decimal] = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid monetary amount: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite monetary amount is prohibited: {value!r}")
    if dec < Decimal(0):
        raise ValueError(f"Negative monetary amount is prohibited: {value!r}")
    return dec


def usd_to_nanos_ceil(value: Decimal | float | str) -> int:
    """Convert a USD amount into integer nano-USD rounding upward for safe reservations."""
    scaled: Final[Decimal] = _to_non_negative_decimal(value) * _NANO_MULTIPLIER
    return int(scaled.quantize(_ONE_NANO, rounding=ROUND_CEILING))


def usd_to_nanos_exact(value: Decimal | float | str) -> int:
    """Convert a USD amount into integer nano-USD using half-up exact rounding."""
    scaled: Final[Decimal] = _to_non_negative_decimal(value) * _NANO_MULTIPLIER
    return int(scaled.quantize(_ONE_NANO, rounding=ROUND_HALF_UP))


def nanos_to_usd_str(nanos: int) -> str:
    """Format an integer nano-USD amount as a decimal USD string."""
    scaled: Final[Decimal] = Decimal(nanos) / _NANO_MULTIPLIER
    normalized: Final[Decimal] = scaled.normalize()
    return format(normalized, "f") if "." in format(normalized, "f") else f"{normalized}.0"


def nanos_to_float(nanos: int) -> float:
    """Convert an integer nano-USD amount to float USD for legacy display compatibility."""
    return float(Decimal(nanos) / _NANO_MULTIPLIER)
