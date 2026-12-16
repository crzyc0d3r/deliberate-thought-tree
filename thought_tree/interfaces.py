"""Core four-axis Tree-of-Thoughts (ToT) contracts and data structures.

Implements the modular decomposition from Yao et al. (2023),
"Tree of Thoughts: Deliberate Problem Solving with Large Language Models"
(https://arxiv.org/abs/2305.10601):

1. Thought Decomposition (`ThoughtState`, `ThoughtTask`): represents partial
   reasoning trajectories s = [x, z_1, ..., z_i].
2. Thought Generator (`ThoughtGenerator`, `SampleGenerator`, `ProposeGenerator`):
   expands a state via i.i.d. sampling or single-context sequential proposal.
3. State Evaluator (`StateEvaluator`, `ValueEvaluator`, `VoteEvaluator`):
   scores states either independently (`sure` / `maybe` / `impossible`) or
   comparatively by voting across the candidate frontier.
4. Search Controller (`SearchController` in `thought_tree.search`):
   explores the thought tree via BFS beam search or DFS with threshold pruning.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
import random
from typing import Any, Literal

RatingLabel = Literal["sure", "maybe", "impossible"]

DEFAULT_RATING_VALUES: dict[str, float] = {
    "sure": 20.0,
    "maybe": 1.0,
    "impossible": 0.001,
}


def normalize_rating_label(raw_text: str) -> RatingLabel:
    """Extract a canonical `sure` / `maybe` / `impossible` label from text."""
    lowered = raw_text.strip().lower()
    if "impossible" in lowered:
        return "impossible"
    if "sure" in lowered:
        return "sure"
    if "maybe" in lowered or "likely" in lowered:
        return "maybe"
    return "maybe"


@dataclass(frozen=True)
class ThoughtState:
    """Immutable node s = [x, z_1, ..., z_i] in a Tree of Thoughts.

    Attributes:
        problem_input: Original problem specification x.
        thoughts: Ordered tuple of intermediate thought strings (z_1, ..., z_i).
        payload: Domain-specific structured state at depth i.
    """

    problem_input: Any
    thoughts: tuple[str, ...] = ()
    payload: Any = None

    @property
    def depth(self) -> int:
        """Number of thought steps applied so far."""
        return len(self.thoughts)

    def extend(self, thought: str, next_payload: Any) -> ThoughtState:
        """Return s' = [x, z_1, ..., z_i, z_{i+1}]."""
        return ThoughtState(
            problem_input=self.problem_input,
            thoughts=(*self.thoughts, thought),
            payload=next_payload,
        )

    def serialize(self) -> str:
        """Render s = [x, z_1, ..., z_i] as a readable trace string."""
        if not self.thoughts:
            return f"[x={self.problem_input!r}]"
        joined = " -> ".join(self.thoughts)
        return f"[x={self.problem_input!r} | {joined}]"


@dataclass(frozen=True)
class StateEvaluation:
    """Evaluation output V(s) for a candidate ThoughtState."""

    score: float
    label: str
    rationale: str = ""
    raw_ratings: tuple[str, ...] = ()


class ThoughtTask(ABC):
    """Domain contract defining thought decomposition, transitions, and goal check."""

    @property
    @abstractmethod
    def max_steps(self) -> int:
        """Maximum thought depth T for a complete solution trajectory."""

    @abstractmethod
    def initial_state(self) -> ThoughtState:
        """Create root state s_0 = [x] with empty thought prefix."""

    def is_terminal(self, state: ThoughtState) -> bool:
        """Return True when state has reached maximum decomposition depth."""
        return state.depth >= self.max_steps

    @abstractmethod
    def is_goal(self, state: ThoughtState) -> bool:
        """Return True iff state represents a verified complete solution."""

    @abstractmethod
    def extract_solution(self, state: ThoughtState) -> str:
        """Format the final answer represented by a goal state."""

    def state_key(self, state: ThoughtState) -> Hashable:
        """Return a canonical hashable key for deduplicating equivalent states."""
        return (state.depth, state.thoughts)

    @abstractmethod
    def format_state(self, state: ThoughtState) -> str:
        """Format state s = [x, z_{1..i}] as text context for thought generation."""

    @abstractmethod
    def apply_thought(self, state: ThoughtState, thought: str) -> ThoughtState | None:
        """Parse and apply a single proposed thought string to produce s'."""


class ThoughtGenerator(ABC):
    """Axis 2 contract: generates candidate child states from parent state s."""

    mode: str

    @abstractmethod
    def generate(self, state: ThoughtState) -> list[ThoughtState]:
        """Generate candidate next states s' = [x, z_{1..i}, z_{i+1}]."""


class SampleGenerator(ThoughtGenerator):
    """Generates k i.i.d. candidate thoughts: z^(j) ~ p(z_{i+1} | s), j = 1..k."""

    mode = "sample"

    def __init__(
        self,
        sampler: Callable[[ThoughtState, random.Random], ThoughtState | None],
        num_samples: int = 8,
        seed: int | None = 0,
        deduplicate: bool = False,
        key_fn: Callable[[ThoughtState], Hashable] | None = None,
    ) -> None:
        if num_samples < 1:
            raise ValueError("num_samples must be >= 1")
        self._sampler = sampler
        self.num_samples = num_samples
        self._rng = random.Random(seed)
        self.deduplicate = deduplicate
        self._key_fn = key_fn

    def draw_one(self, state: ThoughtState) -> ThoughtState | None:
        """Draw a single independent thought sample from state s."""
        return self._sampler(state, self._rng)

    def generate(self, state: ThoughtState) -> list[ThoughtState]:
        candidates: list[ThoughtState] = []
        seen: set[Hashable] = set()
        for _ in range(self.num_samples):
            drawn = self.draw_one(state)
            if drawn is None:
                continue
            if self.deduplicate:
                key = self._key_fn(drawn) if self._key_fn is not None else drawn.thoughts
                if key in seen:
                    continue
                seen.add(key)
            candidates.append(drawn)
        return candidates


class ProposeGenerator(ThoughtGenerator):
    """Generates sequential proposals from a single shared context: [z^(1), ..., z^(m)] ~ p_propose(s)."""

    mode = "propose"

    def __init__(
        self,
        proposer: Callable[[ThoughtState], Sequence[ThoughtState]],
        max_proposals: int | None = None,
    ) -> None:
        if max_proposals is not None and max_proposals < 1:
            raise ValueError("max_proposals must be >= 1 when specified")
        self._proposer = proposer
        self.max_proposals = max_proposals

    def propose_all(self, state: ThoughtState) -> Sequence[ThoughtState]:
        """Produce ordered distinct proposals from a single context pass."""
        return self._proposer(state)

    def generate(self, state: ThoughtState) -> list[ThoughtState]:
        proposals = list(self.propose_all(state))
        if self.max_proposals is not None:
            return proposals[: self.max_proposals]
        return proposals


class StateEvaluator(ABC):
    """Axis 3 contract: scores a frontier of candidate ThoughtStates."""

    mode: str

    @abstractmethod
    def evaluate_frontier(self, states: Sequence[ThoughtState]) -> list[StateEvaluation]:
        """Evaluate every candidate state in `states` in matching index order."""


class ValueEvaluator(StateEvaluator):
    """Scores each state s independently via categorical (`sure`/`maybe`/`impossible`) or scalar ratings."""

    mode = "value"

    def __init__(
        self,
        judge: Callable[[ThoughtState, int], tuple[str, str] | str | StateEvaluation],
        rating_map: Mapping[str, float] | None = None,
        num_evals: int = 1,
        aggregate: Literal["sum", "mean"] = "sum",
    ) -> None:
        if num_evals < 1:
            raise ValueError("num_evals must be >= 1")
        self._judge = judge
        self.rating_map: dict[str, float] = dict(DEFAULT_RATING_VALUES)
        if rating_map is not None:
            self.rating_map.update(rating_map)
        self.num_evals = num_evals
        self.aggregate = aggregate

    def map_label_to_score(self, label: str) -> float:
        """Map categorical label (`sure`, `maybe`, `impossible`) to scalar value."""
        canonical = normalize_rating_label(label)
        return float(self.rating_map[canonical])

    def evaluate_state(self, state: ThoughtState) -> StateEvaluation:
        """Independently score a single state without inspecting frontier peers."""
        labels: list[str] = []
        rationales: list[str] = []
        total_score = 0.0

        for eval_idx in range(self.num_evals):
            outcome = self._judge(state, eval_idx)
            if isinstance(outcome, StateEvaluation):
                labels.append(outcome.label)
                if outcome.rationale:
                    rationales.append(outcome.rationale)
                total_score += outcome.score
                continue

            if isinstance(outcome, tuple):
                raw_label, rationale = outcome
            else:
                raw_label, rationale = outcome, ""

            canonical = normalize_rating_label(raw_label)
            labels.append(canonical)
            if rationale:
                rationales.append(rationale)
            total_score += self.map_label_to_score(canonical)

        final_score = total_score / self.num_evals if self.aggregate == "mean" else total_score
        if all(lbl == "impossible" for lbl in labels):
            summary_label = "impossible"
        elif any(lbl == "sure" for lbl in labels):
            summary_label = "sure"
        else:
            summary_label = "maybe"

        return StateEvaluation(
            score=final_score,
            label=summary_label,
            rationale="; ".join(dict.fromkeys(rationales)),
            raw_ratings=tuple(labels),
        )

    def evaluate_frontier(self, states: Sequence[ThoughtState]) -> list[StateEvaluation]:
        return [self.evaluate_state(state) for state in states]


class VoteEvaluator(StateEvaluator):
    """Scores candidate states comparatively by voting across the entire frontier S."""

    mode = "vote"

    def __init__(
        self,
        voter: Callable[[Sequence[ThoughtState], int], int | Mapping[int, float]],
        num_votes: int = 5,
    ) -> None:
        if num_votes < 1:
            raise ValueError("num_votes must be >= 1")
        self._voter = voter
        self.num_votes = num_votes

    def evaluate_frontier(self, states: Sequence[ThoughtState]) -> list[StateEvaluation]:
        if not states:
            return []

        tallies = [0.0 for _ in states]
        winner_counts = [0 for _ in states]

        for round_idx in range(self.num_votes):
            ballot = self._voter(states, round_idx)
            if isinstance(ballot, int):
                if 0 <= ballot < len(states):
                    tallies[ballot] += 1.0
                    winner_counts[ballot] += 1
            else:
                best_idx: int | None = None
                best_val = float("-inf")
                for idx, weight in ballot.items():
                    if 0 <= idx < len(states):
                        w = float(weight)
                        tallies[idx] += w
                        if w > best_val:
                            best_val = w
                            best_idx = idx
                if best_idx is not None and best_val > 0.0:
                    winner_counts[best_idx] += 1

        max_tally = max(tallies) if tallies else 0.0
        evaluations: list[StateEvaluation] = []
        for idx, tally in enumerate(tallies):
            if tally <= 0.0:
                label = "impossible"
            elif max_tally > 0.0 and tally >= 0.8 * max_tally:
                label = "sure"
            else:
                label = "maybe"
            evaluations.append(
                StateEvaluation(
                    score=tally,
                    label=label,
                    rationale=f"Comparative vote tally={tally:.3f} (top_picks={winner_counts[idx]}/{self.num_votes})",
                    raw_ratings=(f"votes:{winner_counts[idx]}",),
                )
            )
        return evaluations


@dataclass
class TraceEntry:
    """Single logged event in a Tree-of-Thoughts search execution."""

    step: int
    depth: int
    action: Literal["expand", "evaluate", "select", "prune", "backtrack", "goal"]
    state: ThoughtState
    score: float | None = None
    label: str | None = None
    detail: str = ""


@dataclass
class SearchResult:
    """Structured outcome and diagnostic trace of a search run."""

    solved: bool
    solution: str | None
    goal_state: ThoughtState | None
    algorithm: str
    expanded_nodes: int = 0
    generated_nodes: int = 0
    evaluated_nodes: int = 0
    pruned_count: int = 0
    backtrack_count: int = 0
    max_depth_reached: int = 0
    trace: list[TraceEntry] = field(default_factory=list)
    frontier_history: list[list[tuple[ThoughtState, float]]] = field(default_factory=list)
