"""Strict input validation and defensive copying helpers for practical use cases."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import copy
import math
from typing import Any, TypeVar

T = TypeVar("T")


def require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate an exact integer (explicitly rejecting booleans and floats)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (got {type(value).__name__})")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {value})")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {value})")
    return value


def require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    """Validate a finite numeric float/int (rejecting booleans, NaN, and Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (got {type(value).__name__})")
    as_float = float(value)
    if not math.isfinite(as_float):
        raise ValueError(f"{name} must be finite (got {value!r})")
    if strictly_positive and as_float <= 0.0:
        raise ValueError(f"{name} must be > 0 (got {as_float})")
    if min_value is not None and as_float < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {as_float})")
    return as_float


def require_bool(value: Any, name: str) -> bool:
    """Validate a strict boolean value."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean (got {type(value).__name__})")
    return value


def require_nonempty_str(value: Any, name: str) -> str:
    """Validate a non-empty, non-whitespace string and return stripped text."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string (got {type(value).__name__})")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty, non-whitespace string")
    return stripped


def materialize_iterable(
    value: Any,
    name: str,
    *,
    allow_empty: bool = False,
) -> list[Any]:
    """Materialize a sequence or generator into a list while rejecting str/bytes/Mapping."""
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(
            f"{name} must be a sequence or iterable of items (got {type(value).__name__})"
        )
    if not isinstance(value, Iterable):
        raise ValueError(f"{name} must be iterable (got {type(value).__name__})")
    items = list(value)
    if not allow_empty and not items:
        raise ValueError(f"{name} must not be empty")
    return items


def require_unique_str_tuple(
    value: Any,
    name: str,
    *,
    allow_empty: bool = True,
    sort_items: bool = False,
    lowercase: bool = False,
) -> tuple[str, ...]:
    """Validate an iterable of non-empty unique hashable strings."""
    raw_items = materialize_iterable(value, name, allow_empty=allow_empty)
    seen: set[str] = set()
    cleaned: list[str] = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, str):
            raise ValueError(
                f"{name}[{idx}] must be a string (got {type(item).__name__})"
            )
        token = item.strip()
        if lowercase:
            token = token.lower()
        if not token:
            raise ValueError(f"{name}[{idx}] must be non-empty")
        if token in seen:
            raise ValueError(f"{name} contains duplicate entry {token!r}")
        seen.add(token)
        cleaned.append(token)
    if sort_items:
        cleaned.sort()
    return tuple(cleaned)


def require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    """Validate a mapping object."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping (got {type(value).__name__})")
    return value


def deep_snapshot(value: T) -> T:
    """Return an isolated deep copy to prevent aliasing and caller mutation leaks."""
    return copy.deepcopy(value)
