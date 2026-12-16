"""Comprehensive unit tests for the Deliberate Tree-of-Thoughts solver."""

from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction
import io
import json
import os
import unittest
from unittest.mock import patch

from thought_tree.cli import run_benchmark
from thought_tree.interfaces import (
    ProposeGenerator,
    SampleGenerator,
    ThoughtState,
    ThoughtTask,
    ValueEvaluator,
    VoteEvaluator,
)
from thought_tree.llm_adapter import (
    AnthropicMessagesClient,
    LLMProposeGenerator,
    LLMSampleGenerator,
    LLMValueEvaluator,
    LLMVoteEvaluator,
    OpenAIChatClient,
    TextCompletionClient,
    resolve_engine,
)
from thought_tree.search import (
    GreedySinglePathController,
    ToTBFSController,
    ToTDFSController,
)
from thought_tree.tasks import (
    CrosswordPayload,
    GameOf24Task,
    MiniCrosswordTask,
)


def independent_rational_eval(expr: str) -> tuple[Fraction, Counter[int]]:
    """Independent test-side AST evaluator returning (exact_fraction, integer_leaf_multiset)."""
    tree = ast.parse(expr, mode="eval")
    leaves: list[int] = []

    def walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            leaves.append(node.value)
            return Fraction(node.value, 1)
        if isinstance(node, ast.BinOp):
            lhs = walk(node.left)
            rhs = walk(node.right)
            if isinstance(node.op, ast.Add):
                return lhs + rhs
            if isinstance(node.op, ast.Sub):
                return lhs - rhs
            if isinstance(node.op, ast.Mult):
                return lhs * rhs
            if isinstance(node.op, ast.Div):
                if rhs == 0:
                    raise ZeroDivisionError("division by zero")
                return lhs / rhs
        raise AssertionError(f"Unexpected AST node in solution expression: {ast.dump(node)}")

    return walk(tree), Counter(leaves)


class SyntheticBranchingTask(ThoughtTask):
    """Controlled 2-step tree to verify exact DFS pruning and backtracking invariants.

    Tree from root 'R':
      - 'R->DEAD_IMPOSSIBLE' (rated 'impossible' < v_th): has children that MUST NEVER be expanded.
      - 'R->TRAP_MAYBE' (rated 'sure' at depth 1 so explored first!): its only depth-2 children
        'TRAP->C1' and 'TRAP->C2' are rated 'impossible', forcing pruning + backtrack to sibling.
      - 'R->GOAL_BRANCH' (rated 'maybe' at depth 1): expands to 'GOAL_BRANCH->WIN' (goal!).
    """

    def __init__(self) -> None:
        self.expanded_labels: list[str] = []

    @property
    def max_steps(self) -> int:
        return 2

    def initial_state(self) -> ThoughtState:
        return ThoughtState(problem_input="synthetic", thoughts=(), payload="R")

    def is_goal(self, state: ThoughtState) -> bool:
        return state.payload == "WIN"

    def extract_solution(self, state: ThoughtState) -> str:
        return " -> ".join(state.thoughts)

    def state_key(self, state: ThoughtState) -> tuple[int, str]:
        return (state.depth, str(state.payload))

    def format_state(self, state: ThoughtState) -> str:
        return str(state.payload)

    def apply_thought(self, state: ThoughtState, thought: str) -> ThoughtState | None:
        return state.extend(thought=thought, next_payload=thought)

    def propose(self, state: ThoughtState) -> list[ThoughtState]:
        label = str(state.payload)
        self.expanded_labels.append(label)
        if label == "R":
            return [
                state.extend("DEAD_IMPOSSIBLE", "DEAD_IMPOSSIBLE"),
                state.extend("TRAP_MAYBE", "TRAP_MAYBE"),
                state.extend("GOAL_BRANCH", "GOAL_BRANCH"),
            ]
        if label == "DEAD_IMPOSSIBLE":
            return [
                state.extend("FORBIDDEN_CHILD", "FORBIDDEN_CHILD"),
            ]
        if label == "TRAP_MAYBE":
            return [
                state.extend("TRAP_C1", "TRAP_C1"),
                state.extend("TRAP_C2", "TRAP_C2"),
            ]
        if label == "GOAL_BRANCH":
            return [
                state.extend("WIN", "WIN"),
            ]
        return []

    @staticmethod
    def judge(state: ThoughtState, _idx: int) -> tuple[str, str]:
        label = str(state.payload)
        if label in ("DEAD_IMPOSSIBLE", "TRAP_C1", "TRAP_C2", "FORBIDDEN_CHILD"):
            return ("impossible", "known dead branch")
        if label in ("TRAP_MAYBE", "WIN"):
            return ("sure", "high prior score")
        return ("maybe", "plausible fallback sibling")


class ScriptedCompletionClient(TextCompletionClient):
    """Offline deterministic completion stub for testing LLM generators and evaluators."""

    provider_name = "scripted-stub"

    def __init__(self) -> None:
        self._sample_draw = 0

    def complete(self, prompt: str, temperature: float = 0.7) -> str:
        del temperature
        if "Next step:" in prompt:
            self._sample_draw += 1
            if "Remaining numbers: [4, 9, 10, 13]" in prompt:
                options = ("9 + 13 = 22", "10 - 4 = 6", "13 - 9 = 4")
                return options[(self._sample_draw - 1) % len(options)]
            if "Remaining numbers: [9, 13, 6]" in prompt or "Remaining numbers: [6, 9, 13]" in prompt:
                options = ("9 + 6 = 15", "13 - 9 = 4")
                return options[(self._sample_draw - 1) % len(options)]
            if "Remaining numbers: [4, 10, 4]" in prompt or "Remaining numbers: [4, 4, 10]" in prompt:
                return "10 - 4 = 6"
            if "Remaining numbers: [6, 4]" in prompt or "Remaining numbers: [4, 6]" in prompt:
                return "6 * 4 = 24"
            return "4 + 9 = 13"

        if "Candidate next steps:" in prompt:
            if "Remaining numbers: [4, 9, 10, 13]" in prompt:
                return "9 + 13 = 22\n10 - 4 = 6\n13 - 9 = 4"
            if "Remaining numbers: [9, 13, 6]" in prompt or "Remaining numbers: [6, 9, 13]" in prompt:
                return "13 - 9 = 4\n9 + 6 = 15"
            if "Remaining numbers: [4, 10, 4]" in prompt or "Remaining numbers: [4, 4, 10]" in prompt:
                return "10 - 4 = 6"
            if "Remaining numbers: [6, 4]" in prompt or "Remaining numbers: [4, 6]" in prompt:
                return "6 * 4 = 24"
            return "4 + 9 = 13"

        if "The best choice is" in prompt:
            lines = prompt.splitlines()
            for line in lines:
                if "Choice " in line and ("[24]" in line or "[6, 4]" in line or "[4, 6]" in line):
                    num = line.split("Choice ", 1)[1].split(":", 1)[0].strip()
                    return f"Lookahead hits 24 directly.\nThe best choice is {num}"
                if "Choice " in line and ("9, 13, 6" in line or "4, 10, 4" in line):
                    num = line.split("Choice ", 1)[1].split(":", 1)[0].strip()
                    return f"Divisor of 24 available.\nThe best choice is {num}"
            return "The best choice is 1"

        # Independent value rating prompt.
        if "Remaining numbers: [24]" in prompt:
            return "Reached target 24.\nsure"
        if "Remaining numbers: [6, 4]" in prompt or "Remaining numbers: [4, 6]" in prompt:
            return "6 * 4 = 24 in one move.\nsure"
        if "Remaining numbers: [4, 10, 22]" in prompt or "Remaining numbers: [15, 13]" in prompt:
            return "No valid completion to 24.\nimpossible"
        if "9, 13, 6" in prompt or "4, 10, 4" in prompt:
            return "Promising factors of 24.\nmaybe"
        return "Unlikely path.\nimpossible"


class TestGameOf24Solver(unittest.TestCase):
    """Requirement 1: Solve hard Game-of-24 targets via ToT-BFS and ToT-DFS with exact Fraction check."""

    HARD_TARGETS: tuple[tuple[int, int, int, int], ...] = (
        (4, 9, 10, 13),
        (1, 5, 5, 5),
        (3, 3, 8, 8),
        (3, 3, 7, 7),
    )

    def test_bfs_solves_hard_targets_with_exact_fraction_verification(self) -> None:
        bfs = ToTBFSController(beam_width=5)
        for nums in self.HARD_TARGETS:
            with self.subTest(numbers=nums):
                task = GameOf24Task(nums, target=24)
                res = bfs.search(
                    task,
                    task.build_propose_generator(),
                    task.build_value_evaluator(),
                )
                self.assertTrue(res.solved, f"ToT-BFS failed to solve {nums}")
                self.assertIsNotNone(res.solution)
                assert res.solution is not None

                value, used_multiset = independent_rational_eval(res.solution)
                self.assertEqual(value, Fraction(24, 1))
                self.assertEqual(used_multiset, Counter(nums))
                self.assertTrue(GameOf24Task.verify_expression(res.solution, nums, 24))
                self.assertEqual(len(res.frontier_history), 3)

    def test_dfs_solves_hard_targets_with_exact_fraction_verification(self) -> None:
        dfs = ToTDFSController(prune_threshold=0.5, max_steps=100)
        for nums in self.HARD_TARGETS:
            with self.subTest(numbers=nums):
                task = GameOf24Task(nums, target=24)
                res = dfs.search(
                    task,
                    task.build_propose_generator(),
                    task.build_value_evaluator(),
                )
                self.assertTrue(res.solved, f"ToT-DFS failed to solve {nums}")
                self.assertIsNotNone(res.solution)
                assert res.solution is not None

                value, used_multiset = independent_rational_eval(res.solution)
                self.assertEqual(value, Fraction(24, 1))
                self.assertEqual(used_multiset, Counter(nums))
                self.assertTrue(GameOf24Task.verify_expression(res.solution, nums, 24))

    def test_single_path_io_and_cot_fail_on_non_monotonic_traps(self) -> None:
        for nums in ((4, 9, 10, 13), (1, 5, 5, 5), (3, 3, 8, 8)):
            with self.subTest(numbers=nums):
                task = GameOf24Task(nums, target=24)
                gen = task.build_propose_generator()
                io_res = GreedySinglePathController("io").search(task, gen)
                cot_res = GreedySinglePathController("cot").search(task, gen)
                self.assertFalse(io_res.solved)
                self.assertFalse(cot_res.solved)

    def test_expression_verifier_rejects_cheating_and_malformed_inputs(self) -> None:
        nums = (4, 9, 10, 13)
        self.assertTrue(GameOf24Task.verify_expression("(10 - 4) * (13 - 9)", nums, 24))
        # Missing a number:
        self.assertFalse(GameOf24Task.verify_expression("10 + 13 + 1", nums, 24))
        # Extra duplicate number:
        self.assertFalse(GameOf24Task.verify_expression("(10 - 4) * (13 - 9) + 4 - 4", nums, 24))
        # Wrong value:
        self.assertFalse(GameOf24Task.verify_expression("(4 + 9) + (10 + 13)", nums, 24))
        # Digit concatenation:
        self.assertFalse(GameOf24Task.verify_expression("49 - 13 - 10 - 2", nums, 24))
        # Division by zero:
        self.assertFalse(GameOf24Task.verify_expression("8 / (3 - 3) + 8", (3, 3, 8, 8), 24))
        # Disallowed operators and calls:
        self.assertFalse(GameOf24Task.verify_expression("24 // 1 + 0 + 0 + 0", (24, 1, 0, 0), 24))
        self.assertFalse(GameOf24Task.verify_expression("int(24)", (24,), 24))


class TestDFSPruningAndBacktracking(unittest.TestCase):
    """Requirement 2: Immediate pruning of `< v_th` subtrees and sibling backtracking."""

    def test_synthetic_tree_prunes_impossible_without_expanding_children_and_backtracks(self) -> None:
        task = SyntheticBranchingTask()
        gen = ProposeGenerator(task.propose)
        ev = ValueEvaluator(task.judge, num_evals=1)
        dfs = ToTDFSController(prune_threshold=0.5, max_steps=20)

        res = dfs.search(task, gen, ev)

        self.assertTrue(res.solved)
        self.assertEqual(res.solution, "GOAL_BRANCH -> WIN")
        # DEAD_IMPOSSIBLE (depth 1) + TRAP_C1 & TRAP_C2 (depth 2) = 3 pruned branches.
        self.assertEqual(res.pruned_count, 3)
        # FORBIDDEN_CHILD under DEAD_IMPOSSIBLE must NEVER be generated or expanded!
        self.assertNotIn("DEAD_IMPOSSIBLE", task.expanded_labels)
        self.assertNotIn("FORBIDDEN_CHILD", task.expanded_labels)
        # TRAP_MAYBE was expanded first (score 20.0), failed at depth 2, and backtracked.
        self.assertIn("TRAP_MAYBE", task.expanded_labels)
        self.assertGreaterEqual(res.backtrack_count, 1)

        pruned_payloads = [
            entry.state.payload for entry in res.trace if entry.action == "prune"
        ]
        self.assertIn("DEAD_IMPOSSIBLE", pruned_payloads)
        self.assertIn("TRAP_C1", pruned_payloads)
        self.assertIn("TRAP_C2", pruned_payloads)

        expanded_payloads = {
            entry.state.payload for entry in res.trace if entry.action == "expand"
        }
        for pruned_p in pruned_payloads:
            self.assertNotIn(
                pruned_p,
                expanded_payloads,
                f"Pruned node {pruned_p!r} should never be expanded",
            )

    def test_game_of_24_dfs_prunes_impossible_states_and_backtracks_on_rational_puzzles(self) -> None:
        for nums in ((1, 5, 5, 5), (3, 3, 8, 8)):
            with self.subTest(numbers=nums):
                task = GameOf24Task(nums)
                dfs = ToTDFSController(prune_threshold=0.5, max_steps=100)
                res = dfs.search(
                    task,
                    task.build_propose_generator(),
                    task.build_value_evaluator(),
                )
                self.assertTrue(res.solved)
                self.assertGreater(res.pruned_count, 0)
                self.assertGreater(res.backtrack_count, 0)

                pruned_keys = {
                    task.state_key(e.state) for e in res.trace if e.action == "prune"
                }
                expanded_keys = {
                    task.state_key(e.state) for e in res.trace if e.action == "expand"
                }
                self.assertTrue(pruned_keys.isdisjoint(expanded_keys))

    def test_dfs_respects_explicit_max_steps_budget(self) -> None:
        task = GameOf24Task((3, 3, 8, 8))
        dfs = ToTDFSController(prune_threshold=0.5, max_steps=2)
        res = dfs.search(
            task,
            task.build_propose_generator(),
            task.build_value_evaluator(),
        )
        self.assertLessEqual(res.expanded_nodes, 2)


class TestEvaluatorAndGeneratorParity(unittest.TestCase):
    """Requirement 3: Value vs Vote evaluator & Sample vs Propose generator parity."""

    def test_value_and_vote_evaluators_rank_valid_paths_above_dead_ends(self) -> None:
        task = GameOf24Task((3, 3, 8, 8))
        root = task.initial_state()
        valid_step = task.apply_thought(root, "8 / 3 = 8/3")
        dead_zero = task.apply_thought(root, "3 - 3 = 0")
        dead_small = task.apply_thought(root, "8 / 8 = 1")
        assert valid_step is not None and dead_zero is not None and dead_small is not None

        # Depth 2 comparison: (3, 8, 8/3) -> 3 - 8/3 = 1/3 (left: 8, 1/3) vs dead (11, 8/3)
        winning_d2 = task.apply_thought(valid_step, "3 - 8/3 = 1/3")
        dead_d2 = task.apply_thought(valid_step, "3 + 8 = 11")
        assert winning_d2 is not None and dead_d2 is not None

        frontier_d1 = [dead_zero, valid_step, dead_small]
        val_scores_d1 = task.build_value_evaluator().evaluate_frontier(frontier_d1)
        vote_scores_d1 = task.build_vote_evaluator().evaluate_frontier(frontier_d1)

        self.assertGreater(val_scores_d1[1].score, val_scores_d1[0].score)
        self.assertGreater(val_scores_d1[1].score, val_scores_d1[2].score)
        self.assertEqual(val_scores_d1[0].label, "impossible")
        self.assertEqual(val_scores_d1[2].label, "impossible")

        self.assertGreater(vote_scores_d1[1].score, vote_scores_d1[0].score)
        self.assertGreater(vote_scores_d1[1].score, vote_scores_d1[2].score)
        self.assertEqual(vote_scores_d1[0].score, 0.0)
        self.assertEqual(vote_scores_d1[2].score, 0.0)

        frontier_d2 = [dead_d2, winning_d2]
        val_scores_d2 = task.build_value_evaluator().evaluate_frontier(frontier_d2)
        vote_scores_d2 = task.build_vote_evaluator().evaluate_frontier(frontier_d2)
        self.assertEqual(val_scores_d2[1].label, "sure")
        self.assertEqual(val_scores_d2[0].label, "impossible")
        self.assertGreater(val_scores_d2[1].score, val_scores_d2[0].score)
        self.assertGreater(vote_scores_d2[1].score, vote_scores_d2[0].score)

    def test_all_four_generator_evaluator_combinations_solve_under_tot_bfs(self) -> None:
        task = GameOf24Task((4, 9, 10, 13))
        bfs = ToTBFSController(beam_width=5)

        generators = {
            "propose": task.build_propose_generator(),
            "sample": task.build_sample_generator(num_samples=36, seed=11),
        }
        evaluators = {
            "value": task.build_value_evaluator(),
            "vote": task.build_vote_evaluator(),
        }

        for gen_name, gen in generators.items():
            for ev_name, ev in evaluators.items():
                with self.subTest(generator=gen_name, evaluator=ev_name):
                    res = bfs.search(task, gen, ev)
                    self.assertTrue(
                        res.solved,
                        f"Failed for generator={gen_name}, evaluator={ev_name}",
                    )
                    assert res.solution is not None
                    self.assertTrue(
                        GameOf24Task.verify_expression(res.solution, (4, 9, 10, 13), 24)
                    )

    def test_sample_vs_propose_operational_semantics(self) -> None:
        task = GameOf24Task((1, 5, 5, 5))
        root = task.initial_state()

        raw_sampler = SampleGenerator(
            sampler=lambda st, rng: rng.choice(task.propose_thoughts(st)),
            num_samples=25,
            seed=42,
            deduplicate=False,
        )
        dedup_sampler = SampleGenerator(
            sampler=lambda st, rng: rng.choice(task.propose_thoughts(st)),
            num_samples=25,
            seed=42,
            deduplicate=True,
            key_fn=task.state_key,
        )
        capped_proposer = task.build_propose_generator(max_proposals=4)

        raw_draws = raw_sampler.generate(root)
        dedup_draws = dedup_sampler.generate(root)
        proposed = capped_proposer.generate(root)

        self.assertEqual(len(raw_draws), 25)
        self.assertLess(len(dedup_draws), len(raw_draws))
        self.assertEqual(len(proposed), 4)


class TestMiniCrosswordTask(unittest.TestCase):
    """Verify MiniCrosswordTask across 4x4 dense and 5x5 blocked puzzles."""

    def test_crossword_presets_solved_by_bfs_and_dfs_while_greedy_fails(self) -> None:
        for preset in ("4x4_dense", "5x5_blocked"):
            with self.subTest(preset=preset):
                task = MiniCrosswordTask(preset)
                prop = task.build_propose_generator()
                samp = task.build_sample_generator(num_samples=16, seed=5)
                val_ev = task.build_value_evaluator()
                vote_ev = task.build_vote_evaluator()

                self.assertFalse(GreedySinglePathController("io").search(task, prop).solved)
                self.assertFalse(GreedySinglePathController("cot").search(task, prop).solved)

                bfs_val = ToTBFSController(beam_width=4).search(task, prop, val_ev)
                bfs_vote = ToTBFSController(beam_width=4).search(task, prop, vote_ev)
                bfs_samp = ToTBFSController(beam_width=4).search(task, samp, val_ev)
                dfs_val = ToTDFSController(prune_threshold=0.5, max_steps=60).search(
                    task, prop, val_ev
                )

                for res in (bfs_val, bfs_vote, bfs_samp, dfs_val):
                    self.assertTrue(res.solved)
                    self.assertIsNotNone(res.goal_state)
                    assert res.goal_state is not None
                    self.assertTrue(task.is_goal(res.goal_state))

                self.assertGreater(dfs_val.pruned_count, 0)
                self.assertGreater(dfs_val.backtrack_count, 0)

    def test_crossword_lookahead_detects_perpendicular_zero_candidate_conflict(self) -> None:
        task = MiniCrosswordTask("4x4_dense")
        root = task.initial_state()
        # Placing A1: MOON puts 'O' at (0,1), leaving 0 valid words for D2.
        conflict_state = task.apply_thought(root, "A1: MOON")
        valid_state = task.apply_thought(root, "A1: STAR")
        assert conflict_state is not None and valid_state is not None

        ev = task.build_value_evaluator()
        conflict_eval = ev.evaluate_state(conflict_state)
        valid_eval = ev.evaluate_state(valid_state)

        self.assertEqual(conflict_eval.label, "impossible")
        self.assertLess(conflict_eval.score, 0.5)
        self.assertGreater(valid_eval.score, 0.5)
        payload: CrosswordPayload = valid_state.payload
        self.assertEqual(payload.grid[0], ("S", "T", "A", "R"))


class TestLLMAdaptersAndCLI(unittest.TestCase):
    """Verify offline stdlib LLM adapters, HTTP transport parsing, and CLI entrypoint."""

    def test_llm_generators_and_evaluators_solve_game_of_24_with_stub_client(self) -> None:
        task = GameOf24Task((4, 9, 10, 13))
        stub = ScriptedCompletionClient()

        propose_gen, val_ev, label = resolve_engine(
            task, generator_mode="propose", evaluator_mode="value", client=stub
        )
        self.assertEqual(label, "llm:scripted-stub")
        self.assertIsInstance(propose_gen, LLMProposeGenerator)
        self.assertIsInstance(val_ev, LLMValueEvaluator)

        bfs_res = ToTBFSController(beam_width=3).search(task, propose_gen, val_ev)
        self.assertTrue(bfs_res.solved)
        assert bfs_res.solution is not None
        self.assertTrue(GameOf24Task.verify_expression(bfs_res.solution, (4, 9, 10, 13), 24))

        sample_gen = LLMSampleGenerator(task=task, client=stub, num_samples=4)
        vote_ev = LLMVoteEvaluator(task=task, client=stub, num_votes=3)
        vote_res = ToTBFSController(beam_width=3).search(task, sample_gen, vote_ev)
        self.assertTrue(vote_res.solved)

    def test_openai_and_anthropic_urllib_clients_parse_json_payloads(self) -> None:
        class FakeHTTPResponse(io.BytesIO):
            def __enter__(self) -> FakeHTTPResponse:
                return self

            def __exit__(self, *args: object) -> None:
                self.close()

        openai_body = json.dumps(
            {"choices": [{"message": {"content": "10 - 4 = 6"}}]}
        ).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(openai_body)) as mock_open:
            oa_client = OpenAIChatClient(api_key="test-oa-key", model="gpt-4o-mini")
            out = oa_client.complete("test prompt", temperature=0.2)
            self.assertEqual(out, "10 - 4 = 6")
            req = mock_open.call_args[0][0]
            self.assertEqual(req.get_header("Authorization"), "Bearer test-oa-key")

        anthropic_body = json.dumps(
            {"content": [{"type": "text", "text": "sure"}]}
        ).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(anthropic_body)) as mock_open:
            an_client = AnthropicMessagesClient(
                api_key="test-an-key",
                model="provider-test-model-v1",
            )
            out = an_client.complete("rate state", temperature=0.1)
            self.assertEqual(out, "sure")
            req = mock_open.call_args[0][0]
            self.assertEqual(req.get_header("X-api-key"), "test-an-key")

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k", "ANTHROPIC_MODEL": ""}, clear=False):
            with self.assertRaises(ValueError):
                AnthropicMessagesClient()

    def test_cli_run_benchmark_executes_cleanly(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = run_benchmark(["--numbers", "3 3 8 8", "--beam-width", "5"])
        self.assertEqual(code, 0)
        rendered = buf.getvalue()
        self.assertIn("ToT-BFS", rendered)
        self.assertIn("ToT-DFS", rendered)
        self.assertIn("SOLVED", rendered)
        self.assertIn("exact=24: True", rendered)


if __name__ == "__main__":
    unittest.main()
