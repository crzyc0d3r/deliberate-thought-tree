"""Deterministic combinatorial reasoning tasks for Tree-of-Thoughts search.

Includes:
1. `GameOf24Task`: arithmetic decomposition (4 -> 3 -> 2 -> 1 = 24) using exact
   `fractions.Fraction` rational arithmetic, lookahead `sure`/`maybe`/`impossible`
   value and comparative vote evaluators, and independent AST expression verification.
2. `MiniCrosswordTask`: word-grid constraint satisfaction puzzle with word-level
   thought steps and perpendicular lookahead conflict detection.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from fractions import Fraction
import math
import random
import re

from thought_tree.interfaces import (
    ProposeGenerator,
    SampleGenerator,
    ThoughtState,
    ThoughtTask,
    ValueEvaluator,
    VoteEvaluator,
)


def format_fraction(value: Fraction) -> str:
    """Render a Fraction as an integer string when denominator == 1, else p/q."""
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def parse_rational(token: str) -> Fraction:
    """Parse an integer, fraction ('8/3'), or decimal string into an exact Fraction."""
    cleaned = token.strip()
    if "/" in cleaned:
        num_str, den_str = cleaned.split("/", 1)
        return Fraction(int(num_str.strip()), int(den_str.strip()))
    return Fraction(cleaned)


@dataclass(frozen=True)
class ExprItem:
    """An intermediate value paired with the parenthesized arithmetic expression."""

    value: Fraction
    expr: str


@dataclass(frozen=True)
class GameOf24Payload:
    """Structured state payload holding remaining numbers and expressions."""

    items: tuple[ExprItem, ...]


class GameOf24Task(ThoughtTask):
    """Exact rational Game-of-24 ThoughtTask (Yao et al., 2023, Section 4.1)."""

    _THOUGHT_PATTERN = re.compile(
        r"^\s*([+-]?\d+(?:/\d+)?)\s*([+\-*/])\s*([+-]?\d+(?:/\d+)?)"
    )

    def __init__(
        self,
        numbers: Sequence[int | Fraction],
        target: int | Fraction = 24,
    ) -> None:
        if len(numbers) < 2:
            raise ValueError("GameOf24Task requires at least 2 input numbers")
        self.numbers: tuple[Fraction, ...] = tuple(Fraction(n) for n in numbers)
        self.target: Fraction = Fraction(target)

    @property
    def max_steps(self) -> int:
        return len(self.numbers) - 1

    def initial_state(self) -> ThoughtState:
        items = tuple(
            ExprItem(value=n, expr=format_fraction(n)) for n in self.numbers
        )
        return ThoughtState(
            problem_input=tuple(
                int(n) if n.denominator == 1 else format_fraction(n)
                for n in self.numbers
            ),
            thoughts=(),
            payload=GameOf24Payload(items=items),
        )

    def is_goal(self, state: ThoughtState) -> bool:
        payload: GameOf24Payload = state.payload
        if len(payload.items) != 1:
            return False
        item = payload.items[0]
        if item.value != self.target:
            return False
        return self.verify_expression(item.expr, self.numbers, self.target)

    def extract_solution(self, state: ThoughtState) -> str:
        payload: GameOf24Payload = state.payload
        if not payload.items:
            return ""
        return payload.items[0].expr

    def state_key(self, state: ThoughtState) -> Hashable:
        payload: GameOf24Payload = state.payload
        sorted_vals = tuple(sorted(item.value for item in payload.items))
        return (state.depth, sorted_vals)

    def format_state(self, state: ThoughtState) -> str:
        payload: GameOf24Payload = state.payload
        rem = ", ".join(format_fraction(item.value) for item in payload.items)
        history = "; ".join(state.thoughts) if state.thoughts else "(none)"
        return (
            f"Target: {format_fraction(self.target)} | "
            f"Remaining numbers: [{rem}] | Steps so far: {history}"
        )

    @staticmethod
    def _combine(lhs: ExprItem, op: str, rhs: ExprItem) -> ExprItem | None:
        if op == "+":
            val = lhs.value + rhs.value
        elif op == "-":
            val = lhs.value - rhs.value
        elif op == "*":
            val = lhs.value * rhs.value
        elif op == "/":
            if rhs.value == 0:
                return None
            val = lhs.value / rhs.value
        else:
            return None
        return ExprItem(value=val, expr=f"({lhs.expr} {op} {rhs.expr})")

    def propose_thoughts(self, state: ThoughtState) -> list[ThoughtState]:
        """Generate candidate 1-step arithmetic reductions ordered by local proximity."""
        payload: GameOf24Payload = state.payload
        items = payload.items
        n = len(items)
        if n <= 1:
            return []

        raw_candidates: list[tuple[tuple[int, float, int], ThoughtState]] = []
        seen_signatures: set[tuple[str, tuple[Fraction, ...]]] = set()

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                lhs, rhs = items[i], items[j]
                remaining = tuple(
                    items[k] for k in range(n) if k != i and k != j
                )
                for op_rank, op in enumerate(("+", "-", "*", "/")):
                    if op in ("+", "*") and i > j:
                        continue
                    combined = self._combine(lhs, op, rhs)
                    if combined is None:
                        continue
                    next_items = (*remaining, combined)
                    rem_sorted = tuple(sorted(it.value for it in next_items))
                    op_sig = (
                        f"{format_fraction(lhs.value)}{op}{format_fraction(rhs.value)}",
                        rem_sorted,
                    )
                    if op_sig in seen_signatures:
                        continue
                    seen_signatures.add(op_sig)

                    left_str = ", ".join(
                        format_fraction(it.value) for it in next_items
                    )
                    thought = (
                        f"{format_fraction(lhs.value)} {op} "
                        f"{format_fraction(rhs.value)} = "
                        f"{format_fraction(combined.value)} (left: {left_str})"
                    )
                    child = state.extend(
                        thought=thought,
                        next_payload=GameOf24Payload(items=next_items),
                    )
                    is_non_int = 0 if combined.value.denominator == 1 else 1
                    is_neg = 0 if combined.value >= 0 else 1
                    dist = float(abs(combined.value - self.target))
                    local_key = (is_neg + is_non_int, dist, op_rank)
                    raw_candidates.append((local_key, child))

        raw_candidates.sort(key=lambda pair: pair[0])
        return [child for _, child in raw_candidates]

    def direct_io_attempt(self, state: ThoughtState) -> ThoughtState | None:
        """Left-to-right fixed-operand single-pass baseline without reordering."""
        current = state
        for _ in range(self.max_steps):
            payload: GameOf24Payload = current.payload
            if len(payload.items) < 2:
                break
            lhs, rhs = payload.items[0], payload.items[1]
            rest = payload.items[2:]
            best_item: ExprItem | None = None
            best_op = "+"
            best_dist = float("inf")
            for op in ("+", "-", "*", "/"):
                cand = self._combine(lhs, op, rhs)
                if cand is None:
                    continue
                dist = float(abs(cand.value - self.target))
                if dist < best_dist:
                    best_dist = dist
                    best_item = cand
                    best_op = op
            if best_item is None:
                return None
            next_items = (best_item, *rest)
            left_str = ", ".join(format_fraction(it.value) for it in next_items)
            thought = (
                f"{format_fraction(lhs.value)} {best_op} "
                f"{format_fraction(rhs.value)} = "
                f"{format_fraction(best_item.value)} (left: {left_str})"
            )
            current = current.extend(
                thought=thought,
                next_payload=GameOf24Payload(items=next_items),
            )
        return current

    def apply_thought(self, state: ThoughtState, thought: str) -> ThoughtState | None:
        """Parse an arithmetic step like '10 - 4 = 6' and update state exactly."""
        match = self._THOUGHT_PATTERN.match(thought)
        if match is None:
            return None
        try:
            lhs_val = parse_rational(match.group(1))
            op = match.group(2)
            rhs_val = parse_rational(match.group(3))
        except (ValueError, ZeroDivisionError):
            return None

        payload: GameOf24Payload = state.payload
        items = list(payload.items)

        lhs_idx: int | None = None
        for idx, item in enumerate(items):
            if item.value == lhs_val:
                lhs_idx = idx
                break
        if lhs_idx is None:
            return None
        lhs_item = items.pop(lhs_idx)

        rhs_idx: int | None = None
        for idx, item in enumerate(items):
            if item.value == rhs_val:
                rhs_idx = idx
                break
        if rhs_idx is None:
            return None
        rhs_item = items.pop(rhs_idx)

        combined = self._combine(lhs_item, op, rhs_item)
        if combined is None:
            return None

        next_items = (*items, combined)
        left_str = ", ".join(format_fraction(it.value) for it in next_items)
        canonical_thought = (
            f"{format_fraction(lhs_item.value)} {op} "
            f"{format_fraction(rhs_item.value)} = "
            f"{format_fraction(combined.value)} (left: {left_str})"
        )
        return state.extend(
            thought=canonical_thought,
            next_payload=GameOf24Payload(items=next_items),
        )

    @staticmethod
    def verify_expression(
        expr: str,
        numbers: Sequence[int | Fraction],
        target: int | Fraction = 24,
    ) -> bool:
        """Independently parse `expr` via AST and verify multiset usage + exact target."""
        try:
            parsed = ast.parse(expr, mode="eval")
        except SyntaxError:
            return False

        used_literals: list[Fraction] = []

        def eval_node(node: ast.AST) -> Fraction:
            if isinstance(node, ast.Expression):
                return eval_node(node.body)
            if isinstance(node, ast.Constant):
                if isinstance(node.value, bool) or not isinstance(node.value, int):
                    raise ValueError("Only integer literals are permitted")
                lit = Fraction(node.value)
                used_literals.append(lit)
                return lit
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                if (
                    isinstance(node.operand, ast.Constant)
                    and not isinstance(node.operand.value, bool)
                    and isinstance(node.operand.value, int)
                ):
                    lit = Fraction(-node.operand.value)
                    used_literals.append(lit)
                    return lit
                raise ValueError("Arbitrary unary negation is not permitted")
            if isinstance(node, ast.BinOp):
                left = eval_node(node.left)
                right = eval_node(node.right)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    if right == 0:
                        raise ZeroDivisionError("Division by zero in expression")
                    return left / right
                raise ValueError("Unsupported binary operator")
            raise ValueError(f"Disallowed AST node: {type(node).__name__}")

        try:
            evaluated = eval_node(parsed)
        except (ValueError, ZeroDivisionError):
            return False

        expected_counter = Counter(Fraction(n) for n in numbers)
        actual_counter = Counter(used_literals)
        return actual_counter == expected_counter and evaluated == Fraction(target)

    @staticmethod
    def _one_step_outcomes(a: Fraction, b: Fraction) -> set[Fraction]:
        outcomes = {a + b, a - b, b - a, a * b}
        if b != 0:
            outcomes.add(a / b)
        if a != 0:
            outcomes.add(b / a)
        return outcomes

    @classmethod
    def _single_fraction_can_integrate(
        cls, m: int, w: int, frac: Fraction
    ) -> bool:
        """Return True if [m, w, p/q] (q > 1) can produce ANY integer in 2 operations."""
        p, q = frac.numerator, frac.denominator
        if q <= 1:
            return True
        if (
            m % q == 0
            or w % q == 0
            or (m * w) % q == 0
            or (m + w) % q == 0
            or abs(m - w) % q == 0
        ):
            return True
        for first, second in ((m, w), (w, m)):
            for denom in (first * q - p, first * q + p):
                if denom != 0 and (second * q) % abs(denom) == 0:
                    return True
        if p != 0:
            ap = abs(p)
            if (
                ((m + w) * q) % ap == 0
                or (abs(m - w) * q) % ap == 0
                or (m * w * q) % ap == 0
            ):
                return True
            for first, second in ((m, w), (w, m)):
                if first != 0 and (second * q) % abs(p * first) == 0:
                    return True
        return False

    def _algebraic_dead_end_reason(
        self, values: tuple[Fraction, ...]
    ) -> str | None:
        """Check fast algebraic impossibility rules without full tree search."""
        if any(v.denominator > 240 for v in values):
            return "excessive denominator complexity"

        if len(values) != 3:
            return None

        a, b, c = values
        # Rule 1: zero trap on 3 numbers.
        if 0 in values:
            non_zero = [v for v in values if v != 0]
            if not non_zero:
                return None if self.target == 0 else "all zeros cannot reach non-zero target"
            if len(non_zero) == 1:
                return None if non_zero[0] == self.target else "zero plus single mismatch"
            u, v = non_zero[0], non_zero[1]
            if (
                u != self.target
                and v != self.target
                and self.target not in self._one_step_outcomes(u, v)
            ):
                return "zero element leaves pair unable to hit target in 1 step"

        # Rule 2: 3 positive integers exact upper/lower bound theorem.
        if (
            self.target > 0
            and all(v.denominator == 1 and v > 0 for v in values)
        ):
            x, y, z = sorted(int(v) for v in values)
            upper = max(
                x + y + z,
                (x + y) * z,
                (x + z) * y,
                (y + z) * x,
                x * y * z,
            )
            if upper < self.target:
                return f"3-integer upper bound {upper} < {format_fraction(self.target)}"
            if (
                z - x - y > self.target
                and Fraction(z, x + y) > self.target
                and Fraction(z, max(1, x * y)) > self.target
            ):
                return "largest integer remains above target under all reductions"

        # Rule 3: 1 non-integer fraction + 2 integers integrality check.
        if self.target.denominator == 1:
            non_ints = [v for v in values if v.denominator > 1]
            ints = [int(v) for v in values if v.denominator == 1]
            if len(non_ints) == 1 and len(ints) == 2:
                if not self._single_fraction_can_integrate(
                    ints[0], ints[1], non_ints[0]
                ):
                    return (
                        f"irreducible denominator {non_ints[0].denominator} "
                        "cannot cancel to integer target"
                    )

        return None

    def _min_relative_anchor_gap(self, values: tuple[Fraction, ...]) -> float:
        """Approximate 1.5-step relative error against single-element target anchors."""
        if len(values) != 3:
            return 1.0
        best_rel = float("inf")
        for idx in range(3):
            w = values[idx]
            u, v = (values[k] for k in range(3) if k != idx)
            anchors = [self.target - w, self.target + w, w - self.target]
            if w != 0:
                anchors.append(self.target / w)
                if self.target != 0:
                    anchors.append(w / self.target)
            if self.target != 0:
                anchors.append(w * self.target)

            pair_vals = self._one_step_outcomes(u, v)
            for req in anchors:
                scale = max(float(abs(req)), 0.1)
                for pv in pair_vals:
                    rel = float(abs(pv - req)) / scale
                    if rel < best_rel:
                        best_rel = rel
                        if best_rel == 0.0:
                            return 0.0
        return best_rel

    def judge_state(self, state: ThoughtState, eval_idx: int = 0) -> tuple[str, str]:
        """Return categorical (`sure` / `maybe` / `impossible`, rationale) for pass `eval_idx`."""
        payload: GameOf24Payload = state.payload
        values = tuple(item.value for item in payload.items)
        n = len(values)

        if n == 1:
            if values[0] == self.target:
                return ("sure", f"exact target {format_fraction(self.target)} reached")
            return ("impossible", f"terminal value {format_fraction(values[0])} != target")

        if n == 2:
            if self.target in self._one_step_outcomes(values[0], values[1]):
                return ("sure", "1-step arithmetic reaches target exactly")
            return ("impossible", "2 numbers remaining with no valid 1-step operation")

        dead_reason = self._algebraic_dead_end_reason(values)
        if dead_reason is not None:
            return ("impossible", dead_reason)

        if sum(values) == self.target or math.prod(values) == self.target:
            return ("sure", "direct sum or product equals target")

        # Multi-aspect bounded lookahead criteria for feasible >=3-number states.
        criterion = eval_idx % 5
        if criterion == 0:
            return ("maybe", "passes algebraic feasibility bounds")

        if criterion == 1:
            # Target divisor or clean denominator match / unit fraction.
            has_divisor = (
                self.target.denominator == 1
                and any(
                    v.denominator == 1 and v != 0 and int(self.target) % abs(int(v)) == 0
                    for v in values
                )
            )
            non_ints = [v for v in values if v.denominator > 1]
            ints = [int(v) for v in values if v.denominator == 1]
            has_clean_frac = any(
                any(
                    frac.denominator == abs(m)
                    or abs(m * frac.denominator - frac.numerator) == 1
                    for m in ints
                )
                for frac in non_ints
            )
            if has_divisor or has_clean_frac:
                return ("maybe", "contains target divisor or cancellable unit fraction")
            return ("impossible", "lacks clean divisor or denominator pivot")

        if criterion == 2:
            if all(v > 0 and v <= abs(self.target) * 2 for v in values):
                return ("maybe", "all intermediates positive and well-bounded")
            return ("impossible", "contains negative or oversized intermediate")

        if criterion == 3:
            # Coarse mental estimation (within 25% of a required anchor).
            rel_gap = self._min_relative_anchor_gap(values)
            if rel_gap <= 0.25:
                return ("maybe", f"coarse anchor gap {rel_gap:.2%} <= 25%")
            return ("impossible", f"coarse anchor gap {rel_gap:.2%} > 25%")

        # criterion == 4: tighter mental estimation (within 7.5% of a required anchor).
        rel_gap = self._min_relative_anchor_gap(values)
        if rel_gap <= 0.075:
            return ("maybe", f"tight anchor gap {rel_gap:.2%} <= 7.5%")
        return ("impossible", f"tight anchor gap {rel_gap:.2%} > 7.5%")

    def comparative_vote(
        self, states: Sequence[ThoughtState], round_idx: int
    ) -> dict[int, float]:
        """Cast comparative frontier ballot across candidate states."""
        ballot: dict[int, float] = {}
        scored_peers: list[tuple[int, float]] = []

        for idx, st in enumerate(states):
            payload: GameOf24Payload = st.payload
            values = tuple(item.value for item in payload.items)
            n = len(values)

            if n == 1:
                raw = 100.0 if values[0] == self.target else -1.0
            elif n == 2:
                raw = (
                    80.0
                    if self.target in self._one_step_outcomes(values[0], values[1])
                    else -1.0
                )
            else:
                if self._algebraic_dead_end_reason(values) is not None:
                    raw = -1.0
                elif sum(values) == self.target or math.prod(values) == self.target:
                    raw = 60.0
                else:
                    rel_gap = self._min_relative_anchor_gap(values)
                    pos_bonus = 1.0 if all(v > 0 for v in values) else 0.2
                    focus = round_idx % 3
                    if focus == 0:
                        # Round type 0: anchor fit comparison.
                        raw = pos_bonus + 4.0 / (1.0 + 10.0 * rel_gap)
                    elif focus == 1:
                        # Round type 1: factor & clean fraction structure.
                        div_count = (
                            sum(
                                1
                                for v in values
                                if v.denominator == 1
                                and v != 0
                                and self.target.denominator == 1
                                and int(self.target) % abs(int(v)) == 0
                            )
                            * 0.8
                        )
                        raw = pos_bonus + div_count + (2.5 if rel_gap <= 0.145 else 0.0)
                    else:
                        # Round type 2: parsimony of magnitudes and denominators.
                        max_den = max(v.denominator for v in values)
                        mag_pen = max(float(abs(v)) for v in values) / 48.0
                        raw = (
                            pos_bonus
                            + (3.0 if rel_gap <= 0.10 else 0.5)
                            - 0.1 * math.log2(max_den)
                            - 0.2 * mag_pen
                        )
            if raw > 0.0:
                scored_peers.append((idx, raw))

        if not scored_peers:
            return ballot

        # Comparative Borda/top-tier ballot across viable frontier peers.
        scored_peers.sort(key=lambda item: (-item[1], item[0]))
        top_k = min(5, len(scored_peers))
        for rank in range(top_k):
            cand_idx, _ = scored_peers[rank]
            ballot[cand_idx] = float(top_k - rank) / float(top_k)
        return ballot

    def build_propose_generator(
        self, max_proposals: int | None = None
    ) -> ProposeGenerator:
        return ProposeGenerator(
            proposer=self.propose_thoughts,
            max_proposals=max_proposals,
        )

    def build_sample_generator(
        self,
        num_samples: int = 40,
        seed: int | None = 0,
        deduplicate: bool = False,
    ) -> SampleGenerator:
        def sampler(
            state: ThoughtState, rng: random.Random
        ) -> ThoughtState | None:
            proposals = self.propose_thoughts(state)
            if not proposals:
                return None
            # High-temperature rank-weighted distribution over valid arithmetic proposals.
            weights = [1.0 / (1.0 + 0.04 * idx) for idx in range(len(proposals))]
            return rng.choices(proposals, weights=weights, k=1)[0]

        return SampleGenerator(
            sampler=sampler,
            num_samples=num_samples,
            seed=seed,
            deduplicate=deduplicate,
            key_fn=self.state_key,
        )

    def build_value_evaluator(self, num_evals: int = 5) -> ValueEvaluator:
        return ValueEvaluator(
            judge=self.judge_state,
            num_evals=num_evals,
            aggregate="sum",
        )

    def build_vote_evaluator(self, num_votes: int = 5) -> VoteEvaluator:
        return VoteEvaluator(
            voter=self.comparative_vote,
            num_votes=num_votes,
        )


@dataclass(frozen=True)
class CrosswordSlot:
    """Definition of a single Across or Down word slot in a mini crossword."""

    slot_id: str
    direction: str  # "across" or "down"
    cells: tuple[tuple[int, int], ...]
    clue: str
    candidates: tuple[str, ...]

    @property
    def length(self) -> int:
        return len(self.cells)


@dataclass(frozen=True)
class MiniCrosswordPuzzle:
    """Complete specification of an R x C mini-crossword constraint puzzle."""

    name: str
    rows: int
    cols: int
    blocked_cells: frozenset[tuple[int, int]]
    slots: tuple[CrosswordSlot, ...]


@dataclass(frozen=True)
class CrosswordPayload:
    """Immutable partial crossword grid and filled slot assignments."""

    grid: tuple[tuple[str | None, ...], ...]
    filled_slots: tuple[tuple[str, str], ...]

    def filled_dict(self) -> dict[str, str]:
        return dict(self.filled_slots)


def build_4x4_crossword_puzzle() -> MiniCrosswordPuzzle:
    """Construct a dense 4x4 8-clue mini crossword with greedy synonym traps.

    Verified unique global solution:
        S T A R
        T I L E
        E D E N
        P E S T
    Across: A1=STAR, A2=TILE, A3=EDEN, A4=PEST
    Down:   D1=STEP, D2=TIDE, D3=ALES, D4=RENT
    """
    slots = (
        CrosswordSlot(
            slot_id="A1",
            direction="across",
            cells=((0, 0), (0, 1), (0, 2), (0, 3)),
            clue="Luminous celestial body",
            # "SUNS" is locally tempting and even compatible with D1..D4 at depth 1,
            # forcing lookahead pruning & backtracking at depth 2!
            candidates=("SUNS", "MOON", "STAR", "NOVA"),
        ),
        CrosswordSlot(
            slot_id="A2",
            direction="across",
            cells=((1, 0), (1, 1), (1, 2), (1, 3)),
            clue="Ceramic floor square",
            # "TIME" shares T, I, E with TILE, testing D3 lookahead conflict ("AM..").
            candidates=("SLAB", "TIME", "TILE", "PAVE"),
        ),
        CrosswordSlot(
            slot_id="A3",
            direction="across",
            cells=((2, 0), (2, 1), (2, 2), (2, 3)),
            clue="Idyllic garden paradise",
            candidates=("PARK", "EDEN", "VALE", "GLEN"),
        ),
        CrosswordSlot(
            slot_id="A4",
            direction="across",
            cells=((3, 0), (3, 1), (3, 2), (3, 3)),
            clue="Crop-damaging insect",
            candidates=("BUGS", "PEST", "MOTH", "GNAT"),
        ),
        CrosswordSlot(
            slot_id="D1",
            direction="down",
            cells=((0, 0), (1, 0), (2, 0), (3, 0)),
            clue="Single discrete search move",
            candidates=("MOVE", "STEP", "STOP", "TURN"),
        ),
        CrosswordSlot(
            slot_id="D2",
            direction="down",
            cells=((0, 1), (1, 1), (2, 1), (3, 1)),
            clue="Lunar rise and fall of the sea",
            candidates=("WAVE", "UNIT", "TIDE", "SURF"),
        ),
        CrosswordSlot(
            slot_id="D3",
            direction="down",
            cells=((0, 2), (1, 2), (2, 2), (3, 2)),
            clue="Pub malt beverages",
            candidates=("BREW", "NESS", "ALES", "MALT"),
        ),
        CrosswordSlot(
            slot_id="D4",
            direction="down",
            cells=((0, 3), (1, 3), (2, 3), (3, 3)),
            clue="Monthly apartment payment",
            candidates=("SETS", "DUES", "RENT", "LEASE"[:4]),
        ),
    )
    return MiniCrosswordPuzzle(
        name="4x4_dense",
        rows=4,
        cols=4,
        blocked_cells=frozenset(),
        slots=slots,
    )


def build_5x5_crossword_puzzle() -> MiniCrosswordPuzzle:
    """Construct a 5x5 blocked mini crossword (6 intersecting 5-letter slots).

    Verified unique global solution:
        G O A L S
        R # U # E
        A C T O R
        S # O # V
        P A S T E
    Across: A1=GOALS, A2=ACTOR, A3=PASTE
    Down:   D1=GRASP, D2=AUTOS, D3=SERVE
    """
    blocked = frozenset({(1, 1), (1, 3), (3, 1), (3, 3)})
    slots = (
        CrosswordSlot(
            slot_id="A1",
            direction="across",
            cells=((0, 0), (0, 1), (0, 2), (0, 3), (0, 4)),
            clue="Target states in a planning task",
            candidates=("PLANS", "GOALS", "MARKS", "ENDSA"[:5]),
        ),
        CrosswordSlot(
            slot_id="A2",
            direction="across",
            cells=((2, 0), (2, 1), (2, 2), (2, 3), (2, 4)),
            clue="Decision-making entity in an environment",
            candidates=("AGENT", "ACTOR", "ROBOT", "MODEL"),
        ),
        CrosswordSlot(
            slot_id="A3",
            direction="across",
            cells=((4, 0), (4, 1), (4, 2), (4, 3), (4, 4)),
            clue="Insert copied text from clipboard",
            candidates=("WRITE", "PASTE", "PATCH", "PLACE"),
        ),
        CrosswordSlot(
            slot_id="D1",
            direction="down",
            cells=((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
            clue="Understand or hold firmly",
            candidates=("PAPAW", "GRASP", "GLEAM", "GUARD"),
        ),
        CrosswordSlot(
            slot_id="D2",
            direction="down",
            cells=((0, 2), (1, 2), (2, 2), (3, 2), (4, 2)),
            clue="Motor vehicles",
            candidates=("Aegir".upper(), "AUTOS", "TRUCK", "SEDAN"),
        ),
        CrosswordSlot(
            slot_id="D3",
            direction="down",
            cells=((0, 4), (1, 4), (2, 4), (3, 4), (4, 4)),
            clue="Deliver requests or tennis openers",
            candidates=("STATE", "SERVE", "SHARE", "START"),
        ),
    )
    return MiniCrosswordPuzzle(
        name="5x5_blocked",
        rows=5,
        cols=5,
        blocked_cells=blocked,
        slots=slots,
    )


class MiniCrosswordTask(ThoughtTask):
    """Word-level Tree-of-Thoughts Mini-Crossword solver (Yao et al., 2023, Section 4.3)."""

    _SLOT_THOUGHT_RE = re.compile(r"^\s*([A-Za-z]\d+)\s*[:=]\s*([A-Za-z]+)\s*$")

    def __init__(self, puzzle: MiniCrosswordPuzzle | str = "4x4_dense") -> None:
        if isinstance(puzzle, str):
            if puzzle == "4x4_dense":
                puzzle = build_4x4_crossword_puzzle()
            elif puzzle == "5x5_blocked":
                puzzle = build_5x5_crossword_puzzle()
            else:
                raise ValueError(f"Unknown crossword preset: {puzzle!r}")
        self._validate_puzzle(puzzle)
        self.puzzle = puzzle
        self._slot_map: dict[str, CrosswordSlot] = {
            s.slot_id: s for s in puzzle.slots
        }

    @staticmethod
    def _validate_puzzle(puzzle: MiniCrosswordPuzzle) -> None:
        for slot in puzzle.slots:
            if not slot.candidates:
                raise ValueError(f"Slot {slot.slot_id} has no candidate words")
            for r, c in slot.cells:
                if not (0 <= r < puzzle.rows and 0 <= c < puzzle.cols):
                    raise ValueError(f"Cell {(r, c)} out of bounds in {slot.slot_id}")
                if (r, c) in puzzle.blocked_cells:
                    raise ValueError(f"Blocked cell {(r, c)} included in {slot.slot_id}")
            for word in slot.candidates:
                if len(word) != slot.length:
                    raise ValueError(
                        f"Candidate {word!r} length != {slot.length} for {slot.slot_id}"
                    )

    @property
    def max_steps(self) -> int:
        return len(self.puzzle.slots)

    def initial_state(self) -> ThoughtState:
        grid: list[tuple[str | None, ...]] = []
        for r in range(self.puzzle.rows):
            row: list[str | None] = []
            for c in range(self.puzzle.cols):
                row.append("#" if (r, c) in self.puzzle.blocked_cells else None)
            grid.append(tuple(row))
        return ThoughtState(
            problem_input=self.puzzle.name,
            thoughts=(),
            payload=CrosswordPayload(grid=tuple(grid), filled_slots=()),
        )

    @staticmethod
    def _word_fits_grid(
        grid: tuple[tuple[str | None, ...], ...],
        slot: CrosswordSlot,
        word: str,
    ) -> bool:
        upper = word.upper()
        if len(upper) != slot.length:
            return False
        for (r, c), ch in zip(slot.cells, upper, strict=True):
            existing = grid[r][c]
            if existing is not None and existing != ch:
                return False
        return True

    @staticmethod
    def _place_word(
        payload: CrosswordPayload, slot: CrosswordSlot, word: str
    ) -> CrosswordPayload:
        upper = word.upper()
        mutable = [list(row) for row in payload.grid]
        for (r, c), ch in zip(slot.cells, upper, strict=True):
            mutable[r][c] = ch
        filled = dict(payload.filled_slots)
        filled[slot.slot_id] = upper
        return CrosswordPayload(
            grid=tuple(tuple(row) for row in mutable),
            filled_slots=tuple(sorted(filled.items())),
        )

    def is_goal(self, state: ThoughtState) -> bool:
        payload: CrosswordPayload = state.payload
        grid = payload.grid
        # Every non-blocked cell must be filled and every slot must form a valid candidate word.
        for r in range(self.puzzle.rows):
            for c in range(self.puzzle.cols):
                if (r, c) in self.puzzle.blocked_cells:
                    if grid[r][c] != "#":
                        return False
                elif grid[r][c] is None:
                    return False

        for slot in self.puzzle.slots:
            spelled = "".join(grid[r][c] or "_" for r, c in slot.cells)
            valid_words = {w.upper() for w in slot.candidates}
            if spelled not in valid_words:
                return False
        return True

    def render_grid(self, payload: CrosswordPayload) -> str:
        lines: list[str] = []
        for row in payload.grid:
            lines.append(" ".join(ch if ch is not None else "." for ch in row))
        return "\n".join(lines)

    def extract_solution(self, state: ThoughtState) -> str:
        payload: CrosswordPayload = state.payload
        return self.render_grid(payload)

    def state_key(self, state: ThoughtState) -> Hashable:
        payload: CrosswordPayload = state.payload
        return (payload.grid, payload.filled_slots)

    def format_state(self, state: ThoughtState) -> str:
        payload: CrosswordPayload = state.payload
        filled = payload.filled_dict()
        unfilled = [
            f"{s.slot_id} ({s.clue}): "
            + "".join(payload.grid[r][c] or "_" for r, c in s.cells)
            for s in self.puzzle.slots
            if s.slot_id not in filled
        ]
        return (
            f"Puzzle: {self.puzzle.name}\n"
            f"{self.render_grid(payload)}\n"
            f"Remaining slots: {'; '.join(unfilled) if unfilled else '(complete)'}"
        )

    def _select_next_slot(
        self, payload: CrosswordPayload, sequential_only: bool = False
    ) -> CrosswordSlot | None:
        filled = payload.filled_dict()
        remaining = [s for s in self.puzzle.slots if s.slot_id not in filled]
        if not remaining:
            return None
        if sequential_only:
            return remaining[0]

        # Prefer partially constrained slots (with at least 1 intersecting letter already placed)
        # while falling back to puzzle slot order at the root.
        def slot_priority(slot: CrosswordSlot) -> tuple[int, int, int]:
            placed_letters = sum(
                1 for r, c in slot.cells if payload.grid[r][c] is not None
            )
            matching = sum(
                1
                for w in slot.candidates
                if self._word_fits_grid(payload.grid, slot, w)
            )
            has_anchor = 0 if placed_letters > 0 else 1
            return (has_anchor, matching, self.puzzle.slots.index(slot))

        return min(remaining, key=slot_priority)

    def propose_thoughts(self, state: ThoughtState) -> list[ThoughtState]:
        payload: CrosswordPayload = state.payload
        slot = self._select_next_slot(payload, sequential_only=False)
        if slot is None:
            return []

        children: list[ThoughtState] = []
        for word in slot.candidates:
            upper = word.upper()
            if self._word_fits_grid(payload.grid, slot, upper):
                next_payload = self._place_word(payload, slot, upper)
                children.append(
                    state.extend(
                        thought=f"{slot.slot_id}: {upper}",
                        next_payload=next_payload,
                    )
                )
        return children

    def direct_io_attempt(self, state: ThoughtState) -> ThoughtState | None:
        """Greedy single-pass sequential slot fill without perpendicular lookahead."""
        current = state
        for slot in self.puzzle.slots:
            payload: CrosswordPayload = current.payload
            chosen: str | None = None
            for word in slot.candidates:
                if self._word_fits_grid(payload.grid, slot, word.upper()):
                    chosen = word.upper()
                    break
            if chosen is None:
                return current
            current = current.extend(
                thought=f"{slot.slot_id}: {chosen}",
                next_payload=self._place_word(payload, slot, chosen),
            )
        return current

    def apply_thought(self, state: ThoughtState, thought: str) -> ThoughtState | None:
        match = self._SLOT_THOUGHT_RE.match(thought)
        if match is None:
            return None
        slot_id = match.group(1).upper()
        word = match.group(2).upper()
        slot = self._slot_map.get(slot_id)
        if slot is None:
            return None
        payload: CrosswordPayload = state.payload
        if slot_id in payload.filled_dict():
            return None
        valid_words = {w.upper() for w in slot.candidates}
        if word not in valid_words:
            return None
        if not self._word_fits_grid(payload.grid, slot, word):
            return None
        next_payload = self._place_word(payload, slot, word)
        return state.extend(thought=f"{slot_id}: {word}", next_payload=next_payload)

    def _slot_domain_counts(self, payload: CrosswordPayload) -> dict[str, int]:
        """Count surviving candidate words for every slot under current grid letters."""
        counts: dict[str, int] = {}
        for slot in self.puzzle.slots:
            counts[slot.slot_id] = sum(
                1
                for word in slot.candidates
                if self._word_fits_grid(payload.grid, slot, word)
            )
        return counts

    def _one_step_arc_consistent(self, payload: CrosswordPayload) -> bool:
        """Check 1-step forward arc consistency across intersecting unfilled slots."""
        filled = payload.filled_dict()
        for slot in self.puzzle.slots:
            if slot.slot_id in filled:
                continue
            viable_for_slot = False
            for word in slot.candidates:
                if not self._word_fits_grid(payload.grid, slot, word):
                    continue
                hypothetical = self._place_word(payload, slot, word)
                peer_counts = self._slot_domain_counts(hypothetical)
                if all(cnt > 0 for cnt in peer_counts.values()):
                    viable_for_slot = True
                    break
            if not viable_for_slot:
                return False
        return True

    def judge_state(self, state: ThoughtState, eval_idx: int = 0) -> tuple[str, str]:
        """Per-slot lookahead conflict detection (`sure` / `maybe` / `impossible`)."""
        if self.is_goal(state):
            return ("sure", "all horizontal and vertical clues verified")

        payload: CrosswordPayload = state.payload
        counts = self._slot_domain_counts(payload)
        zero_slots = [sid for sid, cnt in counts.items() if cnt == 0]
        if zero_slots:
            return (
                "impossible",
                f"lookahead conflict: 0 valid words remain for {', '.join(zero_slots)}",
            )

        filled = payload.filled_dict()
        unfilled_counts = [
            cnt for sid, cnt in counts.items() if sid not in filled
        ]

        criterion = eval_idx % 3
        if criterion == 0:
            if unfilled_counts and all(cnt == 1 for cnt in unfilled_counts):
                return ("sure", "every remaining slot narrowed to a single candidate")
            return ("maybe", "every intersecting clue retains >= 1 valid word")

        if criterion == 1:
            # Check that at least half of unfilled slots are tightly constrained (<= 2 words).
            tight = sum(1 for cnt in unfilled_counts if cnt <= 2)
            if not unfilled_counts or tight * 2 >= len(unfilled_counts):
                return ("maybe", "intersecting slots tightly constrained (<= 2 options)")
            return ("impossible", "many intersecting slots remain wide open")

        # criterion == 2: rewards forced singletons ("sure" sub-clues) on remaining slots.
        if any(cnt == 1 for cnt in unfilled_counts):
            return ("maybe", "constrains at least one intersecting slot to unique word")
        return ("impossible", "no intersecting slot uniquely narrowed yet")

    def comparative_vote(
        self, states: Sequence[ThoughtState], round_idx: int
    ) -> dict[int, float]:
        """Comparative crossword frontier voting ranking conflict-free tight grids highest."""
        ballot: dict[int, float] = {}
        scored: list[tuple[int, float]] = []

        for idx, st in enumerate(states):
            if self.is_goal(st):
                scored.append((idx, 100.0))
                continue
            payload: CrosswordPayload = st.payload
            counts = self._slot_domain_counts(payload)
            if any(cnt == 0 for cnt in counts.values()):
                continue
            filled = payload.filled_dict()
            unfilled_counts = [
                cnt for sid, cnt in counts.items() if sid not in filled
            ]
            arc_ok = self._one_step_arc_consistent(payload)
            singleton_count = sum(1 for c in unfilled_counts if c == 1)
            min_branch = min(unfilled_counts) if unfilled_counts else 1

            focus = round_idx % 2
            if focus == 0:
                score = (10.0 if arc_ok else 0.5) + 1.5 * singleton_count
            else:
                score = (8.0 if arc_ok else 0.5) + 2.0 / float(min_branch)
            scored.append((idx, score))

        if not scored:
            return ballot
        scored.sort(key=lambda item: (-item[1], item[0]))
        top_k = min(4, len(scored))
        for rank in range(top_k):
            cand_idx, _ = scored[rank]
            ballot[cand_idx] = float(top_k - rank) / float(top_k)
        return ballot

    def build_propose_generator(
        self, max_proposals: int | None = None
    ) -> ProposeGenerator:
        return ProposeGenerator(
            proposer=self.propose_thoughts,
            max_proposals=max_proposals,
        )

    def build_sample_generator(
        self,
        num_samples: int = 12,
        seed: int | None = 0,
        deduplicate: bool = False,
    ) -> SampleGenerator:
        def sampler(
            state: ThoughtState, rng: random.Random
        ) -> ThoughtState | None:
            proposals = self.propose_thoughts(state)
            if not proposals:
                return None
            return rng.choice(proposals)

        return SampleGenerator(
            sampler=sampler,
            num_samples=num_samples,
            seed=seed,
            deduplicate=deduplicate,
            key_fn=self.state_key,
        )

    def build_value_evaluator(self, num_evals: int = 3) -> ValueEvaluator:
        return ValueEvaluator(
            judge=self.judge_state,
            num_evals=num_evals,
            aggregate="sum",
        )

    def build_vote_evaluator(self, num_votes: int = 4) -> VoteEvaluator:
        return VoteEvaluator(
            voter=self.comparative_vote,
            num_votes=num_votes,
        )
