"""Command-line runner comparing Single-Path IO/CoT vs ToT-BFS and ToT-DFS."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from fractions import Fraction
import sys

from thought_tree.llm_adapter import resolve_engine
from thought_tree.search import (
    GreedySinglePathController,
    ToTBFSController,
    ToTDFSController,
)
from thought_tree.tasks import GameOf24Task, MiniCrosswordTask

DEFAULT_GAME24_BENCHMARKS: tuple[tuple[int, ...], ...] = (
    (4, 9, 10, 13),
    (1, 5, 5, 5),
    (3, 3, 8, 8),
    (3, 3, 7, 7),
)

DEFAULT_CROSSWORD_PRESETS: tuple[str, ...] = (
    "4x4_dense",
    "5x5_blocked",
)


def _parse_numbers(raw: str) -> tuple[int, ...]:
    tokens = [tok for tok in raw.replace(",", " ").split() if tok]
    if len(tokens) < 2:
        raise ValueError("Provide at least two integers for --numbers")
    return tuple(int(tok) for tok in tokens)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thought_tree",
        description=(
            "Compare single-path IO/CoT against Deliberate Tree-of-Thoughts "
            "(ToT-BFS and ToT-DFS) on Game of 24 and Mini-Crossword tasks."
        ),
    )
    parser.add_argument(
        "--numbers",
        type=str,
        default=None,
        help="Optional custom Game-of-24 numbers, e.g. '4 9 10 13'.",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=5,
        help="Frontier width b for ToT-BFS (default: 5).",
    )
    parser.add_argument(
        "--prune-threshold",
        type=float,
        default=0.5,
        help="Score threshold v_th below which ToT-DFS prunes branches (default: 0.5).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=100,
        help="Maximum node expansion budget for ToT-DFS (default: 100).",
    )
    parser.add_argument(
        "--generator",
        choices=("propose", "sample"),
        default="propose",
        help="Candidate thought generation strategy (default: propose).",
    )
    parser.add_argument(
        "--evaluator",
        choices=("value", "vote"),
        default="value",
        help="Frontier state evaluator mode for ToT-BFS (default: value).",
    )
    parser.add_argument(
        "--use-env-llm",
        action="store_true",
        help="Use OPENAI_API_KEY or ANTHROPIC_API_KEY adapter when set in environment.",
    )
    return parser


def run_benchmark(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    puzzles = (
        (_parse_numbers(args.numbers),)
        if args.numbers is not None
        else DEFAULT_GAME24_BENCHMARKS
    )

    print("=" * 86)
    print(" Deliberate Tree-of-Thoughts (ToT) Benchmark: Single-Path IO/CoT vs ToT-BFS & ToT-DFS")
    print("=" * 86)
    print(
        f" Configuration: generator={args.generator} | evaluator={args.evaluator} | "
        f"beam_width(b)={args.beam_width} | prune_threshold(v_th)={args.prune_threshold} | "
        f"dfs_max_steps={args.max_steps}"
    )
    print("-" * 86)
    print(" [1] Game of 24 (Exact Rational Arithmetic & AST Multiset Verification)")
    print("-" * 86)

    for nums in puzzles:
        task = GameOf24Task(nums, target=24)
        gen, ev, backend = resolve_engine(
            task,
            generator_mode=args.generator,
            evaluator_mode=args.evaluator,
            use_env_llm=args.use_env_llm,
        )
        # ToT-DFS uses independent value threshold pruning (or selected evaluator).
        dfs_gen, dfs_ev, _ = resolve_engine(
            task,
            generator_mode=args.generator,
            evaluator_mode="value" if not args.use_env_llm and args.evaluator == "value" else args.evaluator,
            use_env_llm=args.use_env_llm,
        )

        io_res = GreedySinglePathController("io").search(task, gen)
        cot_res = GreedySinglePathController("cot").search(task, gen)
        bfs_res = ToTBFSController(beam_width=args.beam_width).search(task, gen, ev)
        dfs_res = ToTDFSController(
            prune_threshold=args.prune_threshold,
            max_steps=args.max_steps,
        ).search(task, dfs_gen, dfs_ev)

        print(f"\n Input: {nums} -> Target: 24  [engine: {backend}]")
        for res in (io_res, cot_res, bfs_res, dfs_res):
            status = "SOLVED" if res.solved else "FAILED"
            verified_note = ""
            if res.solved and res.solution is not None:
                ok = GameOf24Task.verify_expression(res.solution, nums, Fraction(24, 1))
                verified_note = f" | expr: {res.solution} (exact=24: {ok})"
            print(
                f"   {res.algorithm:<15} : {status:<6} | expanded={res.expanded_nodes:<3} "
                f"evaluated={res.evaluated_nodes:<3} pruned={res.pruned_count:<3} "
                f"backtracks={res.backtrack_count:<2}{verified_note}"
            )

    if args.numbers is None:
        print("\n" + "-" * 86)
        print(" [2] Mini-Crossword Constraint Puzzles (Lookahead Conflict Detection)")
        print("-" * 86)
        cw_beam = min(args.beam_width, 4)
        for preset in DEFAULT_CROSSWORD_PRESETS:
            cw_task = MiniCrosswordTask(preset)
            gen, ev, backend = resolve_engine(
                cw_task,
                generator_mode=args.generator,
                evaluator_mode=args.evaluator,
                use_env_llm=args.use_env_llm,
            )
            dfs_gen, dfs_ev, _ = resolve_engine(
                cw_task,
                generator_mode=args.generator,
                evaluator_mode="value",
                use_env_llm=args.use_env_llm,
            )
            io_res = GreedySinglePathController("io").search(cw_task, gen)
            cot_res = GreedySinglePathController("cot").search(cw_task, gen)
            bfs_res = ToTBFSController(beam_width=cw_beam).search(cw_task, gen, ev)
            dfs_res = ToTDFSController(
                prune_threshold=args.prune_threshold,
                max_steps=args.max_steps,
            ).search(cw_task, dfs_gen, dfs_ev)

            print(f"\n Puzzle: {preset} ({cw_task.max_steps} intersecting slots)  [engine: {backend}]")
            for res in (io_res, cot_res, bfs_res, dfs_res):
                status = "SOLVED" if res.solved else "FAILED"
                print(
                    f"   {res.algorithm:<15} : {status:<6} | expanded={res.expanded_nodes:<3} "
                    f"evaluated={res.evaluated_nodes:<3} pruned={res.pruned_count:<3} "
                    f"backtracks={res.backtrack_count:<2}"
                )
            chosen_sol = bfs_res.solution or dfs_res.solution
            if chosen_sol:
                indented = "\n".join(f"      {line}" for line in chosen_sol.splitlines())
                print("   Verified Grid:")
                print(indented)

    print("\n" + "=" * 86)
    return 0


def main() -> None:
    sys.exit(run_benchmark())
