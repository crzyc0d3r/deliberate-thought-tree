"""Tree-of-Thoughts search controllers (ToT-BFS, ToT-DFS) and single-path baselines.

Implements Algorithms 1 and 2 from Yao et al. (2023)
(https://arxiv.org/abs/2305.10601):
- `ToTBFSController`: maintains the top-`b` (`beam_width`) states at each step t = 1..T.
- `ToTDFSController`: explores highest-rated branches depth-first, pruning subtrees
  whose evaluated value falls below `prune_threshold` (v_th) and backtracking
  within an explicit `max_steps` node-expansion budget.
- `GreedySinglePathController`: left-to-right `IO` and `CoT` baselines without
  lookahead evaluation or backtracking.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable
from typing import Literal

from thought_tree.interfaces import (
    SearchResult,
    StateEvaluation,
    StateEvaluator,
    ThoughtGenerator,
    ThoughtState,
    ThoughtTask,
    TraceEntry,
)


class SearchController(ABC):
    """Axis 4 contract: orchestrates generator and evaluator over a ThoughtTask."""

    @abstractmethod
    def search(
        self,
        task: ThoughtTask,
        generator: ThoughtGenerator,
        evaluator: StateEvaluator,
    ) -> SearchResult:
        """Execute search over `task` and return solution + diagnostic trace."""


class ToTBFSController(SearchController):
    """Breadth-First Tree-of-Thoughts controller maintaining a top-`b` frontier."""

    def __init__(
        self,
        beam_width: int = 5,
        prune_threshold: float | None = None,
        deduplicate: bool = True,
    ) -> None:
        if beam_width < 1:
            raise ValueError("beam_width must be >= 1")
        self.beam_width = beam_width
        self.prune_threshold = prune_threshold
        self.deduplicate = deduplicate

    def search(
        self,
        task: ThoughtTask,
        generator: ThoughtGenerator,
        evaluator: StateEvaluator,
    ) -> SearchResult:
        root = task.initial_state()
        trace: list[TraceEntry] = []
        frontier_history: list[list[tuple[ThoughtState, float]]] = []
        step_counter = 0
        expanded_nodes = 0
        generated_nodes = 0
        evaluated_nodes = 0
        pruned_count = 0
        max_depth = root.depth

        if task.is_goal(root):
            trace.append(
                TraceEntry(
                    step=step_counter,
                    depth=root.depth,
                    action="goal",
                    state=root,
                    score=None,
                    label="sure",
                    detail="Initial state already satisfies goal",
                )
            )
            return SearchResult(
                solved=True,
                solution=task.extract_solution(root),
                goal_state=root,
                algorithm="ToT-BFS",
                trace=trace,
                frontier_history=frontier_history,
            )

        frontier: list[ThoughtState] = [root]

        for _depth_step in range(1, task.max_steps + 1):
            candidates: list[ThoughtState] = []
            seen_keys: set[Hashable] = set()

            for parent in frontier:
                if task.is_terminal(parent):
                    continue
                expanded_nodes += 1
                step_counter += 1
                trace.append(
                    TraceEntry(
                        step=step_counter,
                        depth=parent.depth,
                        action="expand",
                        state=parent,
                        detail=f"Expanding frontier node at depth {parent.depth}",
                    )
                )

                raw_children = generator.generate(parent)
                generated_nodes += len(raw_children)
                for child in raw_children:
                    max_depth = max(max_depth, child.depth)
                    if self.deduplicate:
                        key = task.state_key(child)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                    candidates.append(child)

            if not candidates:
                break

            evaluations = evaluator.evaluate_frontier(candidates)
            evaluated_nodes += len(candidates)

            ranked: list[tuple[int, ThoughtState, StateEvaluation]] = []
            for idx, (cand, ev) in enumerate(zip(candidates, evaluations, strict=True)):
                step_counter += 1
                trace.append(
                    TraceEntry(
                        step=step_counter,
                        depth=cand.depth,
                        action="evaluate",
                        state=cand,
                        score=ev.score,
                        label=ev.label,
                        detail=ev.rationale,
                    )
                )
                if self.prune_threshold is not None and ev.score < self.prune_threshold:
                    pruned_count += 1
                    step_counter += 1
                    trace.append(
                        TraceEntry(
                            step=step_counter,
                            depth=cand.depth,
                            action="prune",
                            state=cand,
                            score=ev.score,
                            label=ev.label,
                            detail=f"score {ev.score:.4f} < threshold {self.prune_threshold:.4f}",
                        )
                    )
                    continue
                ranked.append((idx, cand, ev))

            ranked.sort(key=lambda item: (-item[2].score, item[0]))

            selected_pairs = [(cand, ev) for _, cand, ev in ranked[: self.beam_width]]
            frontier_history.append([(cand, ev.score) for cand, ev in selected_pairs])

            for cand, ev in selected_pairs:
                step_counter += 1
                trace.append(
                    TraceEntry(
                        step=step_counter,
                        depth=cand.depth,
                        action="select",
                        state=cand,
                        score=ev.score,
                        label=ev.label,
                        detail=f"Retained in top-{self.beam_width} frontier",
                    )
                )

            for _, cand, ev in ranked:
                if task.is_goal(cand):
                    step_counter += 1
                    trace.append(
                        TraceEntry(
                            step=step_counter,
                            depth=cand.depth,
                            action="goal",
                            state=cand,
                            score=ev.score,
                            label=ev.label,
                            detail="Verified goal state found in BFS frontier",
                        )
                    )
                    return SearchResult(
                        solved=True,
                        solution=task.extract_solution(cand),
                        goal_state=cand,
                        algorithm="ToT-BFS",
                        expanded_nodes=expanded_nodes,
                        generated_nodes=generated_nodes,
                        evaluated_nodes=evaluated_nodes,
                        pruned_count=pruned_count,
                        backtrack_count=0,
                        max_depth_reached=max_depth,
                        trace=trace,
                        frontier_history=frontier_history,
                    )

            frontier = [cand for cand, _ in selected_pairs]
            if not frontier:
                break

        return SearchResult(
            solved=False,
            solution=None,
            goal_state=None,
            algorithm="ToT-BFS",
            expanded_nodes=expanded_nodes,
            generated_nodes=generated_nodes,
            evaluated_nodes=evaluated_nodes,
            pruned_count=pruned_count,
            backtrack_count=0,
            max_depth_reached=max_depth,
            trace=trace,
            frontier_history=frontier_history,
        )


class ToTDFSController(SearchController):
    """Depth-First Tree-of-Thoughts controller with threshold pruning and backtracking."""

    def __init__(
        self,
        prune_threshold: float = 0.5,
        max_steps: int = 100,
        deduplicate_siblings: bool = True,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.prune_threshold = prune_threshold
        self.max_steps = max_steps
        self.deduplicate_siblings = deduplicate_siblings

    def search(
        self,
        task: ThoughtTask,
        generator: ThoughtGenerator,
        evaluator: StateEvaluator,
    ) -> SearchResult:
        root = task.initial_state()
        trace: list[TraceEntry] = []
        step_counter = 0
        expanded_nodes = 0
        generated_nodes = 0
        evaluated_nodes = 0
        pruned_count = 0
        backtrack_count = 0
        max_depth = root.depth
        visited_states: set[Hashable] = set()

        if task.is_goal(root):
            trace.append(
                TraceEntry(
                    step=0,
                    depth=root.depth,
                    action="goal",
                    state=root,
                    label="sure",
                    detail="Initial state already satisfies goal",
                )
            )
            return SearchResult(
                solved=True,
                solution=task.extract_solution(root),
                goal_state=root,
                algorithm="ToT-DFS",
                trace=trace,
            )

        def dfs(state: ThoughtState) -> ThoughtState | None:
            nonlocal step_counter, expanded_nodes, generated_nodes
            nonlocal evaluated_nodes, pruned_count, backtrack_count, max_depth

            max_depth = max(max_depth, state.depth)
            if task.is_goal(state):
                step_counter += 1
                trace.append(
                    TraceEntry(
                        step=step_counter,
                        depth=state.depth,
                        action="goal",
                        state=state,
                        label="sure",
                        detail="Verified goal state reached",
                    )
                )
                return state

            if task.is_terminal(state):
                return None

            if expanded_nodes >= self.max_steps:
                return None

            state_key = task.state_key(state)
            visited_states.add(state_key)

            expanded_nodes += 1
            step_counter += 1
            trace.append(
                TraceEntry(
                    step=step_counter,
                    depth=state.depth,
                    action="expand",
                    state=state,
                    detail=f"DFS expansion #{expanded_nodes}/{self.max_steps}",
                )
            )

            raw_children = generator.generate(state)
            generated_nodes += len(raw_children)

            children: list[ThoughtState] = []
            sibling_keys: set[Hashable] = set()
            for child in raw_children:
                max_depth = max(max_depth, child.depth)
                ckey = task.state_key(child)
                if ckey in visited_states:
                    continue
                if self.deduplicate_siblings:
                    if ckey in sibling_keys:
                        continue
                    sibling_keys.add(ckey)
                children.append(child)

            if not children:
                return None

            evaluations = evaluator.evaluate_frontier(children)
            evaluated_nodes += len(children)

            viable: list[tuple[int, ThoughtState, StateEvaluation]] = []
            for idx, (child, ev) in enumerate(zip(children, evaluations, strict=True)):
                step_counter += 1
                trace.append(
                    TraceEntry(
                        step=step_counter,
                        depth=child.depth,
                        action="evaluate",
                        state=child,
                        score=ev.score,
                        label=ev.label,
                        detail=ev.rationale,
                    )
                )
                if ev.score < self.prune_threshold:
                    pruned_count += 1
                    step_counter += 1
                    trace.append(
                        TraceEntry(
                            step=step_counter,
                            depth=child.depth,
                            action="prune",
                            state=child,
                            score=ev.score,
                            label=ev.label,
                            detail=f"Pruned branch: score {ev.score:.4f} < v_th {self.prune_threshold:.4f}",
                        )
                    )
                else:
                    viable.append((idx, child, ev))

            viable.sort(key=lambda item: (-item[2].score, item[0]))

            for _, child, ev in viable:
                if task.is_goal(child):
                    step_counter += 1
                    trace.append(
                        TraceEntry(
                            step=step_counter,
                            depth=child.depth,
                            action="goal",
                            state=child,
                            score=ev.score,
                            label=ev.label,
                            detail="Verified goal state reached",
                        )
                    )
                    return child

                if task.is_terminal(child):
                    backtrack_count += 1
                    step_counter += 1
                    trace.append(
                        TraceEntry(
                            step=step_counter,
                            depth=child.depth,
                            action="backtrack",
                            state=child,
                            score=ev.score,
                            label=ev.label,
                            detail="Terminal non-goal state; backtracking to sibling",
                        )
                    )
                    continue

                if expanded_nodes >= self.max_steps:
                    break

                found = dfs(child)
                if found is not None:
                    return found

                if expanded_nodes < self.max_steps:
                    backtrack_count += 1
                    step_counter += 1
                    trace.append(
                        TraceEntry(
                            step=step_counter,
                            depth=child.depth,
                            action="backtrack",
                            state=child,
                            score=ev.score,
                            label=ev.label,
                            detail="Subtree exhausted without goal; backtracking to parent",
                        )
                    )

            return None

        goal_state = dfs(root)
        return SearchResult(
            solved=goal_state is not None,
            solution=task.extract_solution(goal_state) if goal_state is not None else None,
            goal_state=goal_state,
            algorithm="ToT-DFS",
            expanded_nodes=expanded_nodes,
            generated_nodes=generated_nodes,
            evaluated_nodes=evaluated_nodes,
            pruned_count=pruned_count,
            backtrack_count=backtrack_count,
            max_depth_reached=max_depth,
            trace=trace,
        )


class GreedySinglePathController(SearchController):
    """Single-path greedy `IO` / `CoT` comparator without lookahead or backtracking.

    - `mode="io"`: single left-to-right pass committing to canonical input order
      (or `direct_io_attempt` if provided by the task) with zero backtracking.
    - `mode="cot"`: step-by-step greedy chain-of-thought committing irrevocably
      to the first locally preferred proposal at each step t = 1..T.
    """

    def __init__(self, mode: Literal["io", "cot"] = "cot") -> None:
        if mode not in ("io", "cot"):
            raise ValueError("mode must be 'io' or 'cot'")
        self.mode = mode

    def search(
        self,
        task: ThoughtTask,
        generator: ThoughtGenerator,
        evaluator: StateEvaluator | None = None,
    ) -> SearchResult:
        del evaluator  # Single-path IO/CoT does not run lookahead state evaluation.
        alg_name = f"SinglePath-{self.mode.upper()}"
        current = task.initial_state()
        trace: list[TraceEntry] = []
        expanded_nodes = 0
        generated_nodes = 0
        step_counter = 0

        if self.mode == "io" and hasattr(task, "direct_io_attempt"):
            io_fn = getattr(task, "direct_io_attempt")
            expanded_nodes = 1
            generated_nodes = 1
            candidate = io_fn(current)
            if candidate is not None:
                step_counter += 1
                trace.append(
                    TraceEntry(
                        step=step_counter,
                        depth=candidate.depth,
                        action="select",
                        state=candidate,
                        detail="Direct single-pass IO commitment",
                    )
                )
                solved = task.is_goal(candidate)
                return SearchResult(
                    solved=solved,
                    solution=task.extract_solution(candidate) if solved else None,
                    goal_state=candidate if solved else None,
                    algorithm=alg_name,
                    expanded_nodes=expanded_nodes,
                    generated_nodes=generated_nodes,
                    evaluated_nodes=0,
                    max_depth_reached=candidate.depth,
                    trace=trace,
                )

        for _ in range(task.max_steps):
            if task.is_goal(current) or task.is_terminal(current):
                break
            expanded_nodes += 1
            step_counter += 1
            trace.append(
                TraceEntry(
                    step=step_counter,
                    depth=current.depth,
                    action="expand",
                    state=current,
                    detail=f"Greedy {self.mode.upper()} single-path commit",
                )
            )
            candidates = generator.generate(current)
            generated_nodes += len(candidates)
            if not candidates:
                break
            current = candidates[0]
            step_counter += 1
            trace.append(
                TraceEntry(
                    step=step_counter,
                    depth=current.depth,
                    action="select",
                    state=current,
                    detail="Irrevocably committed to top local continuation",
                )
            )

        solved = task.is_goal(current)
        if solved:
            step_counter += 1
            trace.append(
                TraceEntry(
                    step=step_counter,
                    depth=current.depth,
                    action="goal",
                    state=current,
                    detail="Greedy single path happened to land on goal",
                )
            )

        return SearchResult(
            solved=solved,
            solution=task.extract_solution(current) if solved else None,
            goal_state=current if solved else None,
            algorithm=alg_name,
            expanded_nodes=expanded_nodes,
            generated_nodes=generated_nodes,
            evaluated_nodes=0,
            max_depth_reached=current.depth,
            trace=trace,
        )
