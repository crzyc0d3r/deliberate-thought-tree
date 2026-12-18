"""Offline performance and solution-quality benchmarks for `use_cases`."""

from __future__ import annotations

from typing import Any

__all__ = ["run_benchmarks"]


def __getattr__(name: str) -> Any:
    if name == "run_benchmarks":
        from benchmarks.bench_use_cases import run_benchmarks

        return run_benchmarks
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
