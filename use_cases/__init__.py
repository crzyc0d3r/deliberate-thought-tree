"""Practical engineering use cases built on the `thought_tree` ToT framework."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from use_cases import cloud_failover_packer, oncall_roster_scheduler, release_rollout_planner
from use_cases._validation import deep_snapshot, materialize_iterable, require_int

USE_CASE_MODULES = (
    release_rollout_planner,
    cloud_failover_packer,
    oncall_roster_scheduler,
)

USE_CASE_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    mod.USE_CASE_SLUG: mod.run_use_case for mod in USE_CASE_MODULES
}


def run_all_use_cases(
    *,
    seed: int = 42,
    selected: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute all (or selected) practical use cases deterministically offline."""
    seed = require_int(seed, "seed")
    if selected is None:
        slugs = [mod.USE_CASE_SLUG for mod in USE_CASE_MODULES]
    else:
        raw_slugs = materialize_iterable(selected, "selected", allow_empty=False)
        slugs = []
        seen: set[str] = set()
        for idx, item in enumerate(raw_slugs):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"selected[{idx}] must be a non-empty use-case slug")
            slug = item.strip()
            if slug not in USE_CASE_REGISTRY:
                known = ", ".join(sorted(USE_CASE_REGISTRY))
                raise ValueError(f"Unknown use-case slug {slug!r}; valid options: {known}")
            if slug not in seen:
                seen.add(slug)
                slugs.append(slug)

    entries = [USE_CASE_REGISTRY[slug](seed=seed) for slug in slugs]
    return deep_snapshot({"use_cases": entries})


__all__ = [
    "USE_CASE_MODULES",
    "USE_CASE_REGISTRY",
    "cloud_failover_packer",
    "oncall_roster_scheduler",
    "release_rollout_planner",
    "run_all_use_cases",
]
