"""Honest offline latency, memory, scaling, and solution-quality benchmarks.

Measures each practical use case with high-resolution `time.perf_counter()`
(strictly excluding scenario/fixture construction from timed loops) and an
isolated `tracemalloc` pass for peak heap memory. Compares symmetric
`GreedySinglePathController` (`CoT`) baselines against `ToTBFSController` and
`ToTDFSController`, plus per-scenario scaling across workload sizes.

Usage:
    python -m benchmarks.bench_use_cases
    python -m benchmarks.bench_use_cases --json --runs 20 --seed 42
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import math
import statistics
import sys
import time
import tracemalloc
from typing import Any

from thought_tree.search import (
    GreedySinglePathController,
    ToTBFSController,
    ToTDFSController,
)
from use_cases._validation import deep_snapshot, require_int
from use_cases.cloud_failover_packer import (
    USE_CASE_SLUG as CLOUD_SLUG,
    FailoverPlacementTask,
    build_default_placement_scenarios,
    verify_placement_plan,
)
from use_cases.oncall_roster_scheduler import (
    USE_CASE_SLUG as ROSTER_SLUG,
    OnCallRosterTask,
    build_default_roster_scenarios,
    verify_roster_plan,
)
from use_cases.release_rollout_planner import (
    USE_CASE_SLUG as ROLLOUT_SLUG,
    RolloutPlanTask,
    build_default_rollout_scenarios,
    verify_rollout_plan,
)


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile over a non-empty sorted sequence."""
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def _measure_timings(
    fn: Callable[[], Any],
    runs: int,
    *,
    warmup: int = 1,
) -> dict[str, float]:
    """Time `fn()` over `runs` iterations using `time.perf_counter()`."""
    for _ in range(warmup):
        fn()

    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Guard against sub-microsecond clock quantization yielding exact 0.0.
        samples_ms.append(max(elapsed_ms, 1e-6))

    samples_ms.sort()
    mean_ms = statistics.fmean(samples_ms)
    p50_ms = _percentile(samples_ms, 50.0)
    p95_ms = max(p50_ms, _percentile(samples_ms, 95.0))
    ops_per_sec = 1000.0 / mean_ms
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }


def _measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    """Measure peak Python heap allocation of `fn()` in an isolated tracemalloc pass."""
    already_tracing = tracemalloc.is_tracing()
    base_bytes = 0
    if already_tracing:
        tracemalloc.reset_peak()
        base_bytes, _ = tracemalloc.get_traced_memory()
    else:
        tracemalloc.start()
    try:
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not already_tracing:
            tracemalloc.stop()
    delta_peak = peak_bytes - base_bytes if already_tracing else peak_bytes
    return round(max(delta_peak, 1) / 1024.0, 2)


def _benchmark_rollout_planner(runs: int, seed: int) -> dict[str, Any]:
    """Benchmark release_rollout_planner with pre-built fixtures excluded from timing."""
    scenarios = build_default_rollout_scenarios()
    fixtures = [
        (sc, RolloutPlanTask(sc))
        for sc in scenarios
    ]
    proposers = [task.build_propose_generator() for _, task in fixtures]
    val_evs = [task.build_value_evaluator() for _, task in fixtures]

    cot_ctrl = GreedySinglePathController("cot")
    bfs_ctrl = ToTBFSController(beam_width=5, prune_threshold=0.5)
    dfs_ctrl = ToTDFSController(prune_threshold=0.5, max_steps=120)

    def run_dfs_portfolio() -> list[Any]:
        results = [
            dfs_ctrl.search(task, prop, ev)
            for (_, task), prop, ev in zip(fixtures, proposers, val_evs, strict=True)
        ]
        if not all(r.solved for r in results):
            raise RuntimeError("ToT-DFS failed to solve rollout benchmark portfolio")
        return results

    def run_bfs_portfolio() -> list[Any]:
        results = [
            bfs_ctrl.search(task, prop, ev)
            for (_, task), prop, ev in zip(fixtures, proposers, val_evs, strict=True)
        ]
        if not all(r.solved for r in results):
            raise RuntimeError("ToT-BFS failed to solve rollout benchmark portfolio")
        return results

    def run_cot_portfolio() -> list[Any]:
        return [
            cot_ctrl.search(task, prop)
            for (_, task), prop in zip(fixtures, proposers, strict=True)
        ]

    # Deterministic quality & verification pass (also checks seeded SampleGenerator parity).
    cot_results = run_cot_portfolio()
    bfs_results = run_bfs_portfolio()
    dfs_results = run_dfs_portfolio()
    sample_solved = 0
    for idx, (_, task) in enumerate(fixtures):
        samp = task.build_sample_generator(num_samples=24, seed=seed + idx, deduplicate=True)
        sres = bfs_ctrl.search(task, samp, val_evs[idx])
        if sres.solved:
            sample_solved += 1

    dfs_verified = sum(
        1
        for (sc, _), r in zip(fixtures, dfs_results, strict=True)
        if r.solved and r.goal_state is not None and verify_rollout_plan(sc, r.goal_state.payload.completed)[0]
    )
    bfs_verified = sum(
        1
        for (sc, _), r in zip(fixtures, bfs_results, strict=True)
        if r.solved and r.goal_state is not None and verify_rollout_plan(sc, r.goal_state.payload.completed)[0]
    )

    primary_timing = _measure_timings(run_dfs_portfolio, runs)
    bfs_timing = _measure_timings(run_bfs_portfolio, runs)
    baseline_timing = _measure_timings(run_cot_portfolio, runs)
    peak_kb = _measure_peak_memory_kb(run_dfs_portfolio)

    # Per-scenario scaling breakdown (6, 7, 8 steps).
    scaling: list[dict[str, Any]] = []
    ordered_indices = sorted(range(len(fixtures)), key=lambda i: (len(fixtures[i][0].steps), fixtures[i][0].name))
    for i in ordered_indices:
        sc, task = fixtures[i]
        prop, ev = proposers[i], val_evs[i]
        sc_timing = _measure_timings(lambda t=task, p=prop, e=ev: dfs_ctrl.search(t, p, e), runs)
        r_dfs = dfs_results[i]
        r_bfs = bfs_results[i]
        scaling.append(
            {
                "scenario": sc.name,
                "size": len(sc.steps),
                "size_unit": "steps",
                "mean_ms": sc_timing["mean_ms"],
                "p50_ms": sc_timing["p50_ms"],
                "p95_ms": sc_timing["p95_ms"],
                "dfs_expanded_nodes": int(r_dfs.expanded_nodes),
                "bfs_expanded_nodes": int(r_bfs.expanded_nodes),
                "dfs_pruned_count": int(r_dfs.pruned_count),
                "dfs_backtrack_count": int(r_dfs.backtrack_count),
            }
        )

    return {
        "slug": ROLLOUT_SLUG,
        "primary_controller": "ToT-DFS (propose + value)",
        "runs": runs,
        "mean_ms": primary_timing["mean_ms"],
        "p50_ms": primary_timing["p50_ms"],
        "p95_ms": primary_timing["p95_ms"],
        "ops_per_sec": primary_timing["ops_per_sec"],
        "peak_memory_kb": peak_kb,
        "comparison": {
            "greedy_cot_mean_ms": baseline_timing["mean_ms"],
            "greedy_cot_p95_ms": baseline_timing["p95_ms"],
            "tot_bfs_mean_ms": bfs_timing["mean_ms"],
            "tot_bfs_p95_ms": bfs_timing["p95_ms"],
            "tot_dfs_mean_ms": primary_timing["mean_ms"],
            "tot_dfs_p95_ms": primary_timing["p95_ms"],
        },
        "quality_metrics": {
            "scenarios_total": len(fixtures),
            "greedy_cot_solved": sum(1 for r in cot_results if r.solved),
            "tot_bfs_solved": sum(1 for r in bfs_results if r.solved),
            "tot_bfs_verified": bfs_verified,
            "tot_dfs_solved": sum(1 for r in dfs_results if r.solved),
            "tot_dfs_verified": dfs_verified,
            "tot_bfs_sample_solved": sample_solved,
            "tot_bfs_total_expanded": sum(r.expanded_nodes for r in bfs_results),
            "tot_dfs_total_expanded": sum(r.expanded_nodes for r in dfs_results),
            "tot_dfs_total_pruned": sum(r.pruned_count for r in dfs_results),
            "tot_dfs_total_backtracks": sum(r.backtrack_count for r in dfs_results),
        },
        "scaling": scaling,
    }


def _benchmark_cloud_failover(runs: int, seed: int) -> dict[str, Any]:
    """Benchmark cloud_failover_packer across Greedy CoT, ToT-BFS (Vote), and ToT-DFS (Value)."""
    scenarios = build_default_placement_scenarios()
    fixtures = [(sc, FailoverPlacementTask(sc)) for sc in scenarios]
    proposers = [task.build_propose_generator() for _, task in fixtures]
    val_evs = [task.build_value_evaluator() for _, task in fixtures]
    vote_evs = [task.build_vote_evaluator() for _, task in fixtures]

    cot_ctrl = GreedySinglePathController("cot")
    bfs_vote_ctrl = ToTBFSController(beam_width=8, prune_threshold=0.0001)
    dfs_val_ctrl = ToTDFSController(prune_threshold=0.5, max_steps=160)

    def run_dfs_portfolio() -> list[Any]:
        results = [
            dfs_val_ctrl.search(task, prop, ev)
            for (_, task), prop, ev in zip(fixtures, proposers, val_evs, strict=True)
        ]
        if not all(r.solved for r in results):
            raise RuntimeError("ToT-DFS failed to solve cloud failover benchmark portfolio")
        return results

    def run_bfs_vote_portfolio() -> list[Any]:
        results = [
            bfs_vote_ctrl.search(task, prop, ev)
            for (_, task), prop, ev in zip(fixtures, proposers, vote_evs, strict=True)
        ]
        if not all(r.solved for r in results):
            raise RuntimeError("ToT-BFS (vote) failed to solve cloud failover benchmark portfolio")
        return results

    def run_cot_portfolio() -> list[Any]:
        return [
            cot_ctrl.search(task, prop)
            for (_, task), prop in zip(fixtures, proposers, strict=True)
        ]

    cot_results = run_cot_portfolio()
    bfs_vote_results = run_bfs_vote_portfolio()
    dfs_results = run_dfs_portfolio()
    sample_vote_solved = 0
    for idx, (_, task) in enumerate(fixtures):
        samp = task.build_sample_generator(num_samples=24, seed=seed + idx, deduplicate=True)
        sres = bfs_vote_ctrl.search(task, samp, vote_evs[idx])
        if sres.solved:
            sample_vote_solved += 1

    dfs_verified = 0
    dfs_total_cost = 0.0
    for (sc, _), r in zip(fixtures, dfs_results, strict=True):
        if r.solved and r.goal_state is not None:
            ok, info = verify_placement_plan(sc, r.goal_state.payload.assignment_dict())
            if ok and info["n_plus_1_verified"]:
                dfs_verified += 1
                dfs_total_cost += float(info["total_monthly_cost"])

    bfs_vote_verified = 0
    bfs_vote_total_cost = 0.0
    for (sc, _), r in zip(fixtures, bfs_vote_results, strict=True):
        if r.solved and r.goal_state is not None:
            ok, info = verify_placement_plan(sc, r.goal_state.payload.assignment_dict())
            if ok and info["n_plus_1_verified"]:
                bfs_vote_verified += 1
                bfs_vote_total_cost += float(info["total_monthly_cost"])

    primary_timing = _measure_timings(run_dfs_portfolio, runs)
    bfs_vote_timing = _measure_timings(run_bfs_vote_portfolio, runs)
    baseline_timing = _measure_timings(run_cot_portfolio, runs)
    peak_kb = _measure_peak_memory_kb(run_dfs_portfolio)

    # Multi-scale workload breakdown (7, 9, 12 workloads).
    scaling: list[dict[str, Any]] = []
    for i, (sc, task) in enumerate(fixtures):
        prop, ev = proposers[i], val_evs[i]
        sc_timing = _measure_timings(lambda t=task, p=prop, e=ev: dfs_val_ctrl.search(t, p, e), runs)
        r_dfs = dfs_results[i]
        r_bfs = bfs_vote_results[i]
        scaling.append(
            {
                "scenario": sc.name,
                "size": len(sc.workloads),
                "size_unit": "workloads",
                "mean_ms": sc_timing["mean_ms"],
                "p50_ms": sc_timing["p50_ms"],
                "p95_ms": sc_timing["p95_ms"],
                "dfs_expanded_nodes": int(r_dfs.expanded_nodes),
                "bfs_vote_expanded_nodes": int(r_bfs.expanded_nodes),
                "dfs_pruned_count": int(r_dfs.pruned_count),
                "dfs_backtrack_count": int(r_dfs.backtrack_count),
            }
        )

    return {
        "slug": CLOUD_SLUG,
        "primary_controller": "ToT-DFS (propose + value)",
        "runs": runs,
        "mean_ms": primary_timing["mean_ms"],
        "p50_ms": primary_timing["p50_ms"],
        "p95_ms": primary_timing["p95_ms"],
        "ops_per_sec": primary_timing["ops_per_sec"],
        "peak_memory_kb": peak_kb,
        "comparison": {
            "greedy_cot_mean_ms": baseline_timing["mean_ms"],
            "greedy_cot_p95_ms": baseline_timing["p95_ms"],
            "tot_bfs_vote_mean_ms": bfs_vote_timing["mean_ms"],
            "tot_bfs_vote_p95_ms": bfs_vote_timing["p95_ms"],
            "tot_dfs_mean_ms": primary_timing["mean_ms"],
            "tot_dfs_p95_ms": primary_timing["p95_ms"],
        },
        "quality_metrics": {
            "scenarios_total": len(fixtures),
            "greedy_cot_solved": sum(1 for r in cot_results if r.solved),
            "tot_bfs_vote_solved": sum(1 for r in bfs_vote_results if r.solved),
            "tot_bfs_vote_verified": bfs_vote_verified,
            "tot_bfs_sample_vote_solved": sample_vote_solved,
            "tot_dfs_solved": sum(1 for r in dfs_results if r.solved),
            "tot_dfs_verified": dfs_verified,
            "tot_bfs_vote_total_cost": round(bfs_vote_total_cost, 2),
            "tot_dfs_total_cost": round(dfs_total_cost, 2),
            "tot_bfs_vote_total_expanded": sum(r.expanded_nodes for r in bfs_vote_results),
            "tot_dfs_total_expanded": sum(r.expanded_nodes for r in dfs_results),
            "tot_dfs_total_pruned": sum(r.pruned_count for r in dfs_results),
            "tot_dfs_total_backtracks": sum(r.backtrack_count for r in dfs_results),
        },
        "scaling": scaling,
    }


def _benchmark_oncall_roster(runs: int, seed: int) -> dict[str, Any]:
    """Benchmark oncall_roster_scheduler across Greedy CoT, ToT-BFS (Vote), and ToT-DFS (Value)."""
    scenarios = build_default_roster_scenarios()
    fixtures = [(sc, OnCallRosterTask(sc)) for sc in scenarios]
    proposers = [task.build_propose_generator() for _, task in fixtures]
    val_evs = [task.build_value_evaluator() for _, task in fixtures]
    vote_evs = [task.build_vote_evaluator() for _, task in fixtures]

    cot_ctrl = GreedySinglePathController("cot")
    bfs_vote_ctrl = ToTBFSController(beam_width=6, prune_threshold=0.0001)
    dfs_val_ctrl = ToTDFSController(prune_threshold=0.5, max_steps=160)

    def run_dfs_portfolio() -> list[Any]:
        results = [
            dfs_val_ctrl.search(task, prop, ev)
            for (_, task), prop, ev in zip(fixtures, proposers, val_evs, strict=True)
        ]
        if not all(r.solved for r in results):
            raise RuntimeError("ToT-DFS failed to solve on-call roster benchmark portfolio")
        return results

    def run_bfs_vote_portfolio() -> list[Any]:
        results = [
            bfs_vote_ctrl.search(task, prop, ev)
            for (_, task), prop, ev in zip(fixtures, proposers, vote_evs, strict=True)
        ]
        if not all(r.solved for r in results):
            raise RuntimeError("ToT-BFS (vote) failed to solve on-call roster benchmark portfolio")
        return results

    def run_cot_portfolio() -> list[Any]:
        return [
            cot_ctrl.search(task, prop)
            for (_, task), prop in zip(fixtures, proposers, strict=True)
        ]

    cot_results = run_cot_portfolio()
    bfs_vote_results = run_bfs_vote_portfolio()
    dfs_results = run_dfs_portfolio()
    sample_solved = 0
    for idx, (_, task) in enumerate(fixtures):
        samp = task.build_sample_generator(num_samples=24, seed=seed + idx, deduplicate=True)
        sres = ToTBFSController(beam_width=6, prune_threshold=0.5).search(task, samp, val_evs[idx])
        if sres.solved:
            sample_solved += 1

    dfs_verified = 0
    tz_rates: list[float] = []
    for (sc, _), r in zip(fixtures, dfs_results, strict=True):
        if r.solved and r.goal_state is not None:
            ok, info = verify_roster_plan(sc, r.goal_state.payload.assignment_dict())
            if ok:
                dfs_verified += 1
                tz_rates.append(float(info["tz_match_rate"]))

    bfs_vote_verified = sum(
        1
        for (sc, _), r in zip(fixtures, bfs_vote_results, strict=True)
        if r.solved
        and r.goal_state is not None
        and verify_roster_plan(sc, r.goal_state.payload.assignment_dict())[0]
    )

    primary_timing = _measure_timings(run_dfs_portfolio, runs)
    bfs_vote_timing = _measure_timings(run_bfs_vote_portfolio, runs)
    baseline_timing = _measure_timings(run_cot_portfolio, runs)
    peak_kb = _measure_peak_memory_kb(run_dfs_portfolio)

    scaling: list[dict[str, Any]] = []
    for i, (sc, task) in enumerate(fixtures):
        prop, ev = proposers[i], val_evs[i]
        sc_timing = _measure_timings(lambda t=task, p=prop, e=ev: dfs_val_ctrl.search(t, p, e), runs)
        r_dfs = dfs_results[i]
        r_bfs = bfs_vote_results[i]
        scaling.append(
            {
                "scenario": sc.name,
                "size": len(sc.shifts),
                "size_unit": "shifts",
                "mean_ms": sc_timing["mean_ms"],
                "p50_ms": sc_timing["p50_ms"],
                "p95_ms": sc_timing["p95_ms"],
                "dfs_expanded_nodes": int(r_dfs.expanded_nodes),
                "bfs_vote_expanded_nodes": int(r_bfs.expanded_nodes),
                "dfs_pruned_count": int(r_dfs.pruned_count),
                "dfs_backtrack_count": int(r_dfs.backtrack_count),
            }
        )

    return {
        "slug": ROSTER_SLUG,
        "primary_controller": "ToT-DFS (propose + value)",
        "runs": runs,
        "mean_ms": primary_timing["mean_ms"],
        "p50_ms": primary_timing["p50_ms"],
        "p95_ms": primary_timing["p95_ms"],
        "ops_per_sec": primary_timing["ops_per_sec"],
        "peak_memory_kb": peak_kb,
        "comparison": {
            "greedy_cot_mean_ms": baseline_timing["mean_ms"],
            "greedy_cot_p95_ms": baseline_timing["p95_ms"],
            "tot_bfs_vote_mean_ms": bfs_vote_timing["mean_ms"],
            "tot_bfs_vote_p95_ms": bfs_vote_timing["p95_ms"],
            "tot_dfs_mean_ms": primary_timing["mean_ms"],
            "tot_dfs_p95_ms": primary_timing["p95_ms"],
        },
        "quality_metrics": {
            "scenarios_total": len(fixtures),
            "greedy_cot_solved": sum(1 for r in cot_results if r.solved),
            "tot_bfs_vote_solved": sum(1 for r in bfs_vote_results if r.solved),
            "tot_bfs_vote_verified": bfs_vote_verified,
            "tot_bfs_sample_solved": sample_solved,
            "tot_dfs_solved": sum(1 for r in dfs_results if r.solved),
            "tot_dfs_verified": dfs_verified,
            "tot_dfs_mean_tz_match_rate": round(statistics.fmean(tz_rates), 4) if tz_rates else 0.0,
            "tot_bfs_vote_total_expanded": sum(r.expanded_nodes for r in bfs_vote_results),
            "tot_dfs_total_expanded": sum(r.expanded_nodes for r in dfs_results),
            "tot_dfs_total_pruned": sum(r.pruned_count for r in dfs_results),
            "tot_dfs_total_backtracks": sum(r.backtrack_count for r in dfs_results),
        },
        "scaling": scaling,
    }


def run_benchmarks(*, runs: int = 20, seed: int = 42) -> dict[str, Any]:
    """Run all practical use-case benchmarks and return structured metrics."""
    runs = require_int(runs, "runs", min_value=1)
    seed = require_int(seed, "seed")
    benchmarks = [
        _benchmark_rollout_planner(runs=runs, seed=seed),
        _benchmark_cloud_failover(runs=runs, seed=seed),
        _benchmark_oncall_roster(runs=runs, seed=seed),
    ]
    return deep_snapshot(
        {
            "runs": runs,
            "seed": seed,
            "benchmarks": benchmarks,
        }
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Run offline latency, peak-memory, scaling, and quality benchmarks.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit benchmark results as structured JSON.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Timed repetitions per benchmark (default: 20, must be >= 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed for stochastic generators (default: 42).",
    )
    return parser


def _render_human_table(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("=" * 92)
    lines.append(
        f" Deliberate Tree-of-Thoughts Offline Use-Case Benchmarks (runs={payload['runs']}, seed={payload['seed']})"
    )
    lines.append("=" * 92)
    header = (
        f"{'Use Case':<26} {'Mean(ms)':>9} {'P50(ms)':>9} {'P95(ms)':>9} "
        f"{'Ops/s':>9} {'PeakKB':>8} {'CoT':>5} {'ToT':>5}"
    )
    lines.append(header)
    lines.append("-" * 92)
    for b in payload["benchmarks"]:
        qm = b["quality_metrics"]
        total = qm["scenarios_total"]
        cot_str = f"{qm['greedy_cot_solved']}/{total}"
        tot_str = f"{qm['tot_dfs_verified']}/{total}"
        lines.append(
            f"{b['slug']:<26} {b['mean_ms']:>9.3f} {b['p50_ms']:>9.3f} {b['p95_ms']:>9.3f} "
            f"{b['ops_per_sec']:>9.1f} {b['peak_memory_kb']:>8.1f} {cot_str:>5} {tot_str:>5}"
        )
        comp = b["comparison"]
        lines.append(
            f"   controller={b['primary_controller']} | "
            f"cot_mean={comp['greedy_cot_mean_ms']:.3f}ms | "
            f"dfs_pruned={qm['tot_dfs_total_pruned']} | dfs_backtracks={qm['tot_dfs_total_backtracks']}"
        )
        for sc in b["scaling"]:
            lines.append(
                f"   - scale {sc['scenario']} ({sc['size']} {sc['size_unit']}): "
                f"mean={sc['mean_ms']:.3f}ms p95={sc['p95_ms']:.3f}ms "
                f"dfs_exp={sc['dfs_expanded_nodes']} pruned={sc['dfs_pruned_count']} "
                f"backtracks={sc['dfs_backtrack_count']}"
            )
    lines.append("=" * 92)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    payload = run_benchmarks(runs=args.runs, seed=args.seed)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        print(_render_human_table(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
