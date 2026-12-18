"""Practical Use Case 1: Zero-Downtime Multi-Service Rollout & Migration Planner.

Models coordinated microservice upgrades and database schema migrations as a
Tree-of-Thoughts (`ThoughtTask`) search problem under dependency DAGs,
compatibility-window locks (`forbids_after`), adjacent-step quorum cooldowns
(`cooldown_peers`), per-step deadlines, and global maintenance/risk budgets.

Why Tree-of-Thoughts excels over single-path greedy planning:
Left-to-right greedy planners (`GreedySinglePathController`) prioritize locally
safe, low-risk changes first, which starves deadline-critical migration chains
or prematurely triggers compatibility locks. `ToTBFSController` and
`ToTDFSController` pair candidate rollout proposals with lookahead critical-path
and compatibility feasibility evaluation (`ValueEvaluator` / `VoteEvaluator`),
pruning impossible branches before expanding their subtrees and backtracking to
verified rollout sequences.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
import random
import re
from typing import Any, Literal

from thought_tree.interfaces import (
    ProposeGenerator,
    SampleGenerator,
    SearchResult,
    ThoughtState,
    ThoughtTask,
    ValueEvaluator,
    VoteEvaluator,
)
from thought_tree.search import (
    GreedySinglePathController,
    ToTBFSController,
    ToTDFSController,
)
from use_cases._validation import (
    deep_snapshot,
    materialize_iterable,
    require_finite_float,
    require_int,
    require_mapping,
    require_nonempty_str,
    require_unique_str_tuple,
)

USE_CASE_SLUG = "release_rollout_planner"
USE_CASE_TITLE = "Zero-Downtime Multi-Service Rollout & Schema Migration Planner"
USE_CASE_SUMMARY = (
    "Sequences interdependent microservice upgrades and database migrations under "
    "compatibility locks, quorum cooldowns, deadlines, and risk budgets via "
    "ToT-BFS and ToT-DFS lookahead search."
)


@dataclass(frozen=True)
class RolloutStep:
    """Single atomic deployment or schema-migration step."""

    step_id: str
    service: str
    duration_min: int
    risk_points: int
    depends_on: tuple[str, ...] = ()
    deadline_min: int | None = None
    forbids_after: tuple[str, ...] = ()
    cooldown_peers: tuple[str, ...] = ()


@dataclass(frozen=True)
class RolloutScenario:
    """Complete multi-service release specification and operational budgets."""

    name: str
    steps: tuple[RolloutStep, ...]
    max_window_min: int
    max_risk_budget: int


@dataclass(frozen=True)
class RolloutPayload:
    """Immutable Tree-of-Thoughts state payload for partial rollout plans."""

    completed: tuple[str, ...]
    elapsed_min: int
    total_risk: int
    last_step: str | None


def normalize_rollout_scenario(raw: RolloutScenario | Mapping[str, Any]) -> RolloutScenario:
    """Validate and normalize a RolloutScenario or nested dict specification."""
    if isinstance(raw, RolloutScenario):
        name = require_nonempty_str(raw.name, "scenario.name")
        max_window_min = require_int(raw.max_window_min, "scenario.max_window_min", min_value=1)
        max_risk_budget = require_int(raw.max_risk_budget, "scenario.max_risk_budget", min_value=0)
        raw_steps = materialize_iterable(raw.steps, "scenario.steps", allow_empty=False)
    else:
        mapping = require_mapping(raw, "scenario")
        name = require_nonempty_str(mapping.get("name"), "scenario.name")
        max_window_min = require_int(
            mapping.get("max_window_min"), "scenario.max_window_min", min_value=1
        )
        max_risk_budget = require_int(
            mapping.get("max_risk_budget"), "scenario.max_risk_budget", min_value=0
        )
        raw_steps = materialize_iterable(
            mapping.get("steps"), "scenario.steps", allow_empty=False
        )

    parsed_steps: list[RolloutStep] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw_steps):
        prefix = f"scenario.steps[{idx}]"
        if isinstance(entry, RolloutStep):
            step_id = require_nonempty_str(entry.step_id, f"{prefix}.step_id")
            service = require_nonempty_str(entry.service, f"{prefix}.service")
            duration_min = require_int(entry.duration_min, f"{prefix}.duration_min", min_value=1)
            risk_points = require_int(entry.risk_points, f"{prefix}.risk_points", min_value=0)
            depends_on = require_unique_str_tuple(
                entry.depends_on, f"{prefix}.depends_on", allow_empty=True, sort_items=True
            )
            deadline_raw = entry.deadline_min
            forbids_after = require_unique_str_tuple(
                entry.forbids_after, f"{prefix}.forbids_after", allow_empty=True, sort_items=True
            )
            cooldown_peers = require_unique_str_tuple(
                entry.cooldown_peers,
                f"{prefix}.cooldown_peers",
                allow_empty=True,
                sort_items=True,
            )
        else:
            sm = require_mapping(entry, prefix)
            step_id = require_nonempty_str(sm.get("step_id"), f"{prefix}.step_id")
            service = require_nonempty_str(sm.get("service"), f"{prefix}.service")
            duration_min = require_int(sm.get("duration_min"), f"{prefix}.duration_min", min_value=1)
            risk_points = require_int(sm.get("risk_points"), f"{prefix}.risk_points", min_value=0)
            depends_on = require_unique_str_tuple(
                sm.get("depends_on", ()), f"{prefix}.depends_on", allow_empty=True, sort_items=True
            )
            deadline_raw = sm.get("deadline_min")
            forbids_after = require_unique_str_tuple(
                sm.get("forbids_after", ()),
                f"{prefix}.forbids_after",
                allow_empty=True,
                sort_items=True,
            )
            cooldown_peers = require_unique_str_tuple(
                sm.get("cooldown_peers", ()),
                f"{prefix}.cooldown_peers",
                allow_empty=True,
                sort_items=True,
            )

        if deadline_raw is not None:
            deadline_min: int | None = require_int(
                deadline_raw, f"{prefix}.deadline_min", min_value=1
            )
        else:
            deadline_min = None

        if step_id in seen_ids:
            raise ValueError(f"Duplicate rollout step_id {step_id!r} in scenario {name!r}")
        seen_ids.add(step_id)
        parsed_steps.append(
            RolloutStep(
                step_id=step_id,
                service=service,
                duration_min=duration_min,
                risk_points=risk_points,
                depends_on=depends_on,
                deadline_min=deadline_min,
                forbids_after=forbids_after,
                cooldown_peers=cooldown_peers,
            )
        )

    # Validate cross-step references and symmetrize cooldown pairs.
    symmetric_cooldowns: dict[str, set[str]] = {s.step_id: set() for s in parsed_steps}
    for step in parsed_steps:
        for dep in step.depends_on:
            if dep == step.step_id:
                raise ValueError(f"Step {step.step_id!r} cannot depend on itself")
            if dep not in seen_ids:
                raise ValueError(f"Step {step.step_id!r} references unknown dependency {dep!r}")
        for locked in step.forbids_after:
            if locked == step.step_id:
                raise ValueError(f"Step {step.step_id!r} cannot forbid itself")
            if locked not in seen_ids:
                raise ValueError(
                    f"Step {step.step_id!r} references unknown forbids_after target {locked!r}"
                )
        for peer in step.cooldown_peers:
            if peer == step.step_id:
                raise ValueError(f"Step {step.step_id!r} cannot declare cooldown with itself")
            if peer not in seen_ids:
                raise ValueError(f"Step {step.step_id!r} references unknown cooldown peer {peer!r}")
            symmetric_cooldowns[step.step_id].add(peer)
            symmetric_cooldowns[peer].add(step.step_id)

    normalized_steps = tuple(
        RolloutStep(
            step_id=s.step_id,
            service=s.service,
            duration_min=s.duration_min,
            risk_points=s.risk_points,
            depends_on=s.depends_on,
            deadline_min=s.deadline_min,
            forbids_after=s.forbids_after,
            cooldown_peers=tuple(sorted(symmetric_cooldowns[s.step_id])),
        )
        for s in parsed_steps
    )
    return RolloutScenario(
        name=name,
        steps=normalized_steps,
        max_window_min=max_window_min,
        max_risk_budget=max_risk_budget,
    )


def verify_rollout_plan(
    scenario: RolloutScenario | Mapping[str, Any],
    step_order: Sequence[str],
) -> tuple[bool, dict[str, Any]]:
    """Independently replay and verify a candidate rollout order against all rules."""
    norm = normalize_rollout_scenario(scenario)
    order_list = materialize_iterable(step_order, "step_order", allow_empty=True)
    step_map = {s.step_id: s for s in norm.steps}
    violations: list[str] = []

    if len(order_list) != len(norm.steps):
        violations.append(
            f"plan length {len(order_list)} != required {len(norm.steps)} steps"
        )

    completed: set[str] = set()
    elapsed_min = 0
    total_risk = 0
    prev_step_id: str | None = None
    min_deadline_slack: int | None = None

    for idx, raw_id in enumerate(order_list):
        if not isinstance(raw_id, str) or raw_id not in step_map:
            violations.append(f"position {idx}: unknown step_id {raw_id!r}")
            continue
        if raw_id in completed:
            violations.append(f"position {idx}: duplicate step_id {raw_id!r}")
            continue

        step = step_map[raw_id]
        missing_deps = [d for d in step.depends_on if d not in completed]
        if missing_deps:
            violations.append(
                f"step {step.step_id!r} executed before dependencies {missing_deps}"
            )

        violated_locks = [f for f in step.forbids_after if f in completed]
        if violated_locks:
            violations.append(
                f"step {step.step_id!r} violated forbids_after lock(s) {violated_locks}"
            )

        if prev_step_id is not None and prev_step_id in step.cooldown_peers:
            violations.append(
                f"step {step.step_id!r} ran immediately after cooldown peer {prev_step_id!r}"
            )

        elapsed_min += step.duration_min
        total_risk += step.risk_points
        if step.deadline_min is not None:
            slack = step.deadline_min - elapsed_min
            if min_deadline_slack is None or slack < min_deadline_slack:
                min_deadline_slack = slack
            if elapsed_min > step.deadline_min:
                violations.append(
                    f"step {step.step_id!r} finished at {elapsed_min}m > deadline {step.deadline_min}m"
                )

        completed.add(step.step_id)
        prev_step_id = step.step_id

    missing_steps = sorted(set(step_map) - completed)
    if missing_steps:
        violations.append(f"missing steps: {missing_steps}")

    if elapsed_min > norm.max_window_min:
        violations.append(
            f"total elapsed {elapsed_min}m exceeds max_window_min {norm.max_window_min}m"
        )
    if total_risk > norm.max_risk_budget:
        violations.append(
            f"total risk {total_risk} exceeds max_risk_budget {norm.max_risk_budget}"
        )

    summary = {
        "valid": len(violations) == 0,
        "elapsed_min": elapsed_min,
        "window_margin_min": norm.max_window_min - elapsed_min,
        "total_risk": total_risk,
        "risk_margin": norm.max_risk_budget - total_risk,
        "min_deadline_slack_min": min_deadline_slack if min_deadline_slack is not None else norm.max_window_min - elapsed_min,
        "violations": violations,
    }
    return len(violations) == 0, summary


class RolloutPlanTask(ThoughtTask):
    """Tree-of-Thoughts task for zero-downtime multi-service rollout sequencing."""

    _STEP_PREFIX_RE = re.compile(r"^\s*step\s+\d+\s*:\s*", re.IGNORECASE)
    _TRAILING_DETAIL_RE = re.compile(r"\s*\(t=[^)]*\)\s*$")

    def __init__(self, scenario: RolloutScenario | Mapping[str, Any]) -> None:
        self.scenario = normalize_rollout_scenario(scenario)
        self._step_map: dict[str, RolloutStep] = {s.step_id: s for s in self.scenario.steps}
        self._all_ids: tuple[str, ...] = tuple(s.step_id for s in self.scenario.steps)
        self._total_duration: int = sum(s.duration_min for s in self.scenario.steps)
        self._total_risk: int = sum(s.risk_points for s in self.scenario.steps)
        self._mean_step_duration: float = max(
            1.0, self._total_duration / len(self.scenario.steps)
        )
        self._healthy_slack_target: float = 1.0 * self._mean_step_duration
        self._tight_slack_target: float = 0.4 * self._mean_step_duration

        # Direct precedence edges u -> v ("u must complete before v"):
        # 1) v depends on u, OR 2) u forbids running after v (so u must run before v).
        direct_prereqs: dict[str, set[str]] = {sid: set() for sid in self._all_ids}
        for step in self.scenario.steps:
            for dep in step.depends_on:
                direct_prereqs[step.step_id].add(dep)
            for forbidden_prior in step.forbids_after:
                direct_prereqs[forbidden_prior].add(step.step_id)

        # Precompute transitive prerequisite closure and detect structural ordering cycles.
        self._transitive_prereqs: dict[str, tuple[str, ...]] = {}
        self._has_precedence_cycle = False
        for sid in self._all_ids:
            visited: set[str] = set()
            queue: deque[str] = deque(sorted(direct_prereqs[sid]))
            while queue:
                cur = queue.popleft()
                if cur == sid:
                    self._has_precedence_cycle = True
                if cur in visited:
                    continue
                visited.add(cur)
                for nxt in sorted(direct_prereqs[cur]):
                    if nxt not in visited:
                        queue.append(nxt)
            visited.discard(sid)
            self._transitive_prereqs[sid] = tuple(sorted(visited))

    @property
    def max_steps(self) -> int:
        return len(self.scenario.steps)

    def initial_state(self) -> ThoughtState:
        return ThoughtState(
            problem_input=self.scenario.name,
            thoughts=(),
            payload=RolloutPayload(
                completed=(),
                elapsed_min=0,
                total_risk=0,
                last_step=None,
            ),
        )

    def is_goal(self, state: ThoughtState) -> bool:
        payload: RolloutPayload = state.payload
        if len(payload.completed) != len(self.scenario.steps):
            return False
        valid, _ = verify_rollout_plan(self.scenario, payload.completed)
        return valid

    def extract_solution(self, state: ThoughtState) -> str:
        payload: RolloutPayload = state.payload
        return " -> ".join(payload.completed)

    def state_key(self, state: ThoughtState) -> Hashable:
        payload: RolloutPayload = state.payload
        return (tuple(sorted(payload.completed)), payload.last_step)

    def format_state(self, state: ThoughtState) -> str:
        payload: RolloutPayload = state.payload
        completed_set = set(payload.completed)
        remaining = [sid for sid in self._all_ids if sid not in completed_set]
        return (
            f"Scenario: {self.scenario.name} | Elapsed: {payload.elapsed_min}/"
            f"{self.scenario.max_window_min}m | Risk: {payload.total_risk}/"
            f"{self.scenario.max_risk_budget} | Completed: [{', '.join(payload.completed)}] | "
            f"Remaining: [{', '.join(remaining)}]"
        )

    def _can_execute_now(self, payload: RolloutPayload, step: RolloutStep) -> bool:
        completed_set = set(payload.completed)
        if step.step_id in completed_set:
            return False
        if any(dep not in completed_set for dep in step.depends_on):
            return False
        if any(locked in completed_set for locked in step.forbids_after):
            return False
        if payload.last_step is not None and payload.last_step in step.cooldown_peers:
            return False
        next_elapsed = payload.elapsed_min + step.duration_min
        if next_elapsed > self.scenario.max_window_min:
            return False
        if step.deadline_min is not None and next_elapsed > step.deadline_min:
            return False
        if payload.total_risk + step.risk_points > self.scenario.max_risk_budget:
            return False
        return True

    def _advance(self, state: ThoughtState, step: RolloutStep) -> ThoughtState:
        payload: RolloutPayload = state.payload
        start_min = payload.elapsed_min
        end_min = start_min + step.duration_min
        next_payload = RolloutPayload(
            completed=(*payload.completed, step.step_id),
            elapsed_min=end_min,
            total_risk=payload.total_risk + step.risk_points,
            last_step=step.step_id,
        )
        thought = (
            f"step {len(next_payload.completed)}: {step.step_id} "
            f"(t={start_min}..{end_min}m, risk={step.risk_points})"
        )
        return state.extend(thought=thought, next_payload=next_payload)

    def propose_thoughts(self, state: ThoughtState) -> list[ThoughtState]:
        """Generate legal next steps ordered by natural local greedy heuristic.

        Orders legal candidates by (lowest risk_points, shortest duration_min, step_id)
        without lookahead—matching standard low-risk-first greedy rollout heuristics.
        """
        payload: RolloutPayload = state.payload
        legal_steps = [
            step for step in self.scenario.steps if self._can_execute_now(payload, step)
        ]
        legal_steps.sort(key=lambda s: (s.risk_points, s.duration_min, s.step_id))
        return [self._advance(state, step) for step in legal_steps]

    def direct_io_attempt(self, state: ThoughtState) -> ThoughtState | None:
        """Single-pass manifest-order greedy commitment without lookahead."""
        current = state
        for _ in range(self.max_steps):
            payload: RolloutPayload = current.payload
            chosen: RolloutStep | None = None
            for step in self.scenario.steps:
                if self._can_execute_now(payload, step):
                    chosen = step
                    break
            if chosen is None:
                return current
            current = self._advance(current, chosen)
        return current

    def apply_thought(self, state: ThoughtState, thought: str) -> ThoughtState | None:
        raw = thought.strip()
        if not raw:
            return None
        # Check exact raw step_id first before stripping optional trace prefix/suffix annotations.
        step = self._step_map.get(raw)
        if step is None:
            cleaned = self._STEP_PREFIX_RE.sub("", raw)
            cleaned = self._TRAILING_DETAIL_RE.sub("", cleaned).strip()
            if cleaned:
                step = self._step_map.get(cleaned)
                if step is None:
                    first_token = cleaned.split(None, 1)[0]
                    step = self._step_map.get(first_token)
                    if step is None:
                        for sid in sorted(self._step_map, key=len, reverse=True):
                            if cleaned == sid or cleaned.startswith(sid + " "):
                                step = self._step_map[sid]
                                break
        if step is None:
            return None
        payload: RolloutPayload = state.payload
        if not self._can_execute_now(payload, step):
            return None
        return self._advance(state, step)

    def _lookahead_infeasibility(self, payload: RolloutPayload) -> tuple[str | None, int]:
        """Return (impossibility_reason_or_None, min_deadline_slack_min)."""
        if self._has_precedence_cycle:
            return ("cyclic precedence deadlock across dependencies/locks", -1)
        if self._total_duration > self.scenario.max_window_min:
            return (
                f"total duration {self._total_duration}m > window {self.scenario.max_window_min}m",
                -1,
            )
        if self._total_risk > self.scenario.max_risk_budget:
            return (
                f"total risk {self._total_risk} > budget {self.scenario.max_risk_budget}",
                -1,
            )

        completed_set = set(payload.completed)
        remaining_steps = [s for s in self.scenario.steps if s.step_id not in completed_set]
        if not remaining_steps:
            return (None, self.scenario.max_window_min - payload.elapsed_min)

        # 1. Compatibility-lock violation check: if any uncompleted step is locked out.
        for step in remaining_steps:
            violated = [f for f in step.forbids_after if f in completed_set]
            if violated:
                return (
                    f"compatibility lock broken: {step.step_id} cannot run after {violated[0]}",
                    -1,
                )

        # 2. Must have at least one legal immediate transition.
        legal_now = [s for s in remaining_steps if self._can_execute_now(payload, s)]
        if not legal_now:
            return ("no legal next deployment step (dependency/cooldown/deadline deadlock)", -1)

        # 3. Admissible critical-path deadline lower bound for every deadline step.
        min_slack = self.scenario.max_window_min - self._total_duration
        for step in remaining_steps:
            if step.deadline_min is None:
                continue
            uncompleted_prereqs = [
                pid for pid in self._transitive_prereqs[step.step_id] if pid not in completed_set
            ]
            prereq_dur = sum(self._step_map[pid].duration_min for pid in uncompleted_prereqs)
            spacer_dur = 0
            if (
                not uncompleted_prereqs
                and payload.last_step is not None
                and payload.last_step in step.cooldown_peers
            ):
                other_spacers = [
                    other.duration_min
                    for other in remaining_steps
                    if other.step_id != step.step_id
                    and payload.last_step not in other.cooldown_peers
                ]
                if not other_spacers:
                    return (f"cooldown deadlock prevents reaching {step.step_id}", -1)
                spacer_dur = min(other_spacers)

            min_finish = payload.elapsed_min + prereq_dur + spacer_dur + step.duration_min
            slack = step.deadline_min - min_finish
            if slack < 0:
                return (
                    f"critical path for {step.step_id} needs {min_finish}m > deadline {step.deadline_min}m",
                    slack,
                )
            if slack < min_slack:
                min_slack = slack

        # 4. Two-step cooldown parity check: if exactly 2 steps remain and they mutually cool down.
        if len(remaining_steps) == 2:
            s0, s1 = remaining_steps[0], remaining_steps[1]
            if s1.step_id in s0.cooldown_peers:
                return (
                    f"final two steps ({s0.step_id}, {s1.step_id}) mutually violate cooldown",
                    -1,
                )

        return (None, min_slack)

    def judge_state(self, state: ThoughtState, eval_idx: int = 0) -> tuple[str, str]:
        """Independent categorical lookahead rating (`sure` / `maybe` / `impossible`)."""
        if self.is_goal(state):
            return ("sure", "complete verified rollout plan")

        payload: RolloutPayload = state.payload
        dead_reason, min_slack = self._lookahead_infeasibility(payload)
        if dead_reason is not None:
            return ("impossible", dead_reason)

        completed_set = set(payload.completed)
        remaining_steps = [s for s in self.scenario.steps if s.step_id not in completed_set]
        if len(remaining_steps) == 1 and self._can_execute_now(payload, remaining_steps[0]):
            return ("sure", "final remaining rollout step is verified legal")

        criterion = eval_idx % 3
        if criterion == 0:
            return ("maybe", f"passes critical-path and lock lookahead (min_slack={min_slack}m)")

        if criterion == 1:
            # Prefer trajectories that actively advance deadline-bearing critical paths.
            deadline_ancestors: set[str] = set()
            for s in remaining_steps:
                if s.deadline_min is not None:
                    deadline_ancestors.add(s.step_id)
                    deadline_ancestors.update(self._transitive_prereqs[s.step_id])
            last_on_critical = (
                payload.last_step in deadline_ancestors
                or not deadline_ancestors
                or float(min_slack) >= self._healthy_slack_target
            )
            if last_on_critical:
                return ("maybe", "maintains critical-path momentum or healthy deadline slack")
            return ("impossible", "delays deadline-critical work under tight slack")

        # criterion == 2: preserve compatibility lock and cooldown flexibility.
        unscheduled_deadline_count = sum(1 for s in remaining_steps if s.deadline_min is not None)
        if unscheduled_deadline_count == 0 or float(min_slack) >= self._tight_slack_target:
            return ("maybe", "preserves comfortable deadline slack margin")
        return ("impossible", "tight deadline slack relative to mean step duration")

    def comparative_vote(
        self, states: Sequence[ThoughtState], round_idx: int
    ) -> dict[int, float]:
        """Comparative frontier voting prioritizing critical-path slack and flexibility."""
        ballot: dict[int, float] = {}
        scored: list[tuple[int, float, int, tuple[str, ...]]] = []

        for idx, st in enumerate(states):
            if self.is_goal(st):
                scored.append((idx, 100.0, 10**6, st.payload.completed))
                continue
            payload: RolloutPayload = st.payload
            dead_reason, min_slack = self._lookahead_infeasibility(payload)
            if dead_reason is not None:
                continue

            completed_set = set(payload.completed)
            remaining_steps = [s for s in self.scenario.steps if s.step_id not in completed_set]
            completed_deadlines = sum(
                1 for sid in payload.completed if self._step_map[sid].deadline_min is not None
            )
            legal_next = sum(1 for s in remaining_steps if self._can_execute_now(payload, s))

            norm_slack = float(min_slack) / self._mean_step_duration
            focus = round_idx % 3
            if focus == 0:
                score = 10.0 + 9.0 * norm_slack + 3.0 * completed_deadlines
            elif focus == 1:
                score = 8.0 + 4.0 * completed_deadlines + 0.5 * legal_next
            else:
                score = 8.0 + 5.5 * norm_slack + float(legal_next)
            scored.append((idx, score, min_slack, payload.completed))

        if not scored:
            return ballot
        scored.sort(key=lambda item: (-round(item[1], 9), -item[2], item[3], item[0]))
        top_k = min(5, len(scored))
        for rank in range(top_k):
            cand_idx = scored[rank][0]
            ballot[cand_idx] = float(top_k - rank) / float(top_k)
        return ballot

    def build_propose_generator(self, max_proposals: int | None = None) -> ProposeGenerator:
        return ProposeGenerator(proposer=self.propose_thoughts, max_proposals=max_proposals)

    def build_sample_generator(
        self,
        num_samples: int = 24,
        seed: int | None = 42,
        deduplicate: bool = True,
    ) -> SampleGenerator:
        def sampler(state: ThoughtState, rng: random.Random) -> ThoughtState | None:
            proposals = self.propose_thoughts(state)
            if not proposals:
                return None
            weights = [1.0 / (1.0 + 0.08 * idx) for idx in range(len(proposals))]
            return rng.choices(proposals, weights=weights, k=1)[0]

        return SampleGenerator(
            sampler=sampler,
            num_samples=num_samples,
            seed=seed,
            deduplicate=deduplicate,
            key_fn=self.state_key,
        )

    def build_value_evaluator(self, num_evals: int = 3) -> ValueEvaluator:
        return ValueEvaluator(judge=self.judge_state, num_evals=num_evals, aggregate="sum")

    def build_vote_evaluator(self, num_votes: int = 5) -> VoteEvaluator:
        return VoteEvaluator(voter=self.comparative_vote, num_votes=num_votes)


def build_default_rollout_scenarios() -> tuple[RolloutScenario, ...]:
    """Return 3 realistic zero-downtime service rollout and migration scenarios."""
    payments_ledger = RolloutScenario(
        name="payments_ledger_migration",
        max_window_min=90,
        max_risk_budget=25,
        steps=(
            RolloutStep(
                step_id="metrics_agent_upgrade",
                service="observability",
                duration_min=12,
                risk_points=1,
            ),
            RolloutStep(
                step_id="cdn_header_tune",
                service="edge-cdn",
                duration_min=10,
                risk_points=1,
            ),
            RolloutStep(
                step_id="schema_expand_v2",
                service="ledger-db",
                duration_min=14,
                risk_points=4,
                cooldown_peers=("ledger_cutover",),
            ),
            RolloutStep(
                step_id="api_dual_read",
                service="payments-api",
                duration_min=12,
                risk_points=3,
                depends_on=("schema_expand_v2",),
            ),
            RolloutStep(
                step_id="ledger_cutover",
                service="ledger-db",
                duration_min=15,
                risk_points=5,
                depends_on=("api_dual_read",),
                deadline_min=46,
                cooldown_peers=("schema_expand_v2", "billing_worker_v2"),
            ),
            RolloutStep(
                step_id="retire_v1_flag",
                service="feature-flags",
                duration_min=6,
                risk_points=1,
                depends_on=("api_dual_read",),
            ),
            RolloutStep(
                step_id="billing_worker_v2",
                service="billing-worker",
                duration_min=11,
                risk_points=3,
                depends_on=("api_dual_read",),
                forbids_after=("retire_v1_flag",),
                cooldown_peers=("ledger_cutover",),
            ),
        ),
    )

    k8s_control_plane = RolloutScenario(
        name="k8s_control_plane_upgrade",
        max_window_min=95,
        max_risk_budget=28,
        steps=(
            RolloutStep(
                step_id="audit_log_shipper",
                service="logging",
                duration_min=9,
                risk_points=1,
            ),
            RolloutStep(
                step_id="node_exporter_patch",
                service="monitoring",
                duration_min=11,
                risk_points=1,
            ),
            RolloutStep(
                step_id="cni_preflight_sync",
                service="cni",
                duration_min=6,
                risk_points=1,
            ),
            RolloutStep(
                step_id="etcd_snapshot_quorum",
                service="etcd",
                duration_min=10,
                risk_points=3,
                cooldown_peers=("apiserver_rollout",),
            ),
            RolloutStep(
                step_id="apiserver_rollout",
                service="kube-apiserver",
                duration_min=14,
                risk_points=5,
                depends_on=("etcd_snapshot_quorum",),
                deadline_min=36,
                cooldown_peers=("etcd_snapshot_quorum", "ingress_drain"),
            ),
            RolloutStep(
                step_id="cert_rotate_legacy",
                service="cert-manager",
                duration_min=7,
                risk_points=2,
                depends_on=("apiserver_rollout",),
                forbids_after=("disable_legacy_ca",),
            ),
            RolloutStep(
                step_id="disable_legacy_ca",
                service="pki",
                duration_min=5,
                risk_points=1,
                depends_on=("apiserver_rollout",),
            ),
            RolloutStep(
                step_id="ingress_drain",
                service="ingress-nginx",
                duration_min=12,
                risk_points=4,
                depends_on=("apiserver_rollout", "cni_preflight_sync"),
                deadline_min=56,
                cooldown_peers=("apiserver_rollout",),
            ),
        ),
    )

    event_bus = RolloutScenario(
        name="event_bus_schema_cutover",
        max_window_min=65,
        max_risk_budget=20,
        steps=(
            RolloutStep(
                step_id="dashboard_widgets_v2",
                service="analytics-ui",
                duration_min=10,
                risk_points=1,
            ),
            RolloutStep(
                step_id="registry_schema_v2",
                service="schema-registry",
                duration_min=8,
                risk_points=3,
            ),
            RolloutStep(
                step_id="producer_dual_emit",
                service="order-producer",
                duration_min=10,
                risk_points=4,
                depends_on=("registry_schema_v2",),
                deadline_min=24,
                cooldown_peers=("stream_checkpoint",),
            ),
            RolloutStep(
                step_id="dlq_consumer_upgrade",
                service="dlq-worker",
                duration_min=9,
                risk_points=3,
                depends_on=("producer_dual_emit",),
                forbids_after=("drop_schema_v1",),
            ),
            RolloutStep(
                step_id="drop_schema_v1",
                service="schema-registry",
                duration_min=5,
                risk_points=1,
                depends_on=("producer_dual_emit",),
            ),
            RolloutStep(
                step_id="stream_checkpoint",
                service="flink-processor",
                duration_min=11,
                risk_points=4,
                depends_on=("producer_dual_emit",),
                deadline_min=46,
                cooldown_peers=("producer_dual_emit",),
            ),
        ),
    )
    return (payments_ledger, k8s_control_plane, event_bus)


def _summarize_controller_run(
    scenario: RolloutScenario,
    res: SearchResult,
) -> dict[str, Any]:
    plan = list(res.goal_state.payload.completed) if res.solved and res.goal_state else []
    verified = False
    verification: dict[str, Any] = {
        "valid": False,
        "elapsed_min": 0,
        "window_margin_min": 0,
        "total_risk": 0,
        "risk_margin": 0,
        "min_deadline_slack_min": 0,
        "violations": ["no solution found"],
    }
    if res.solved and res.goal_state is not None:
        verified, verification = verify_rollout_plan(scenario, plan)
    return {
        "algorithm": res.algorithm,
        "solved": bool(res.solved),
        "verified": bool(verified),
        "plan": plan,
        "expanded_nodes": int(res.expanded_nodes),
        "generated_nodes": int(res.generated_nodes),
        "evaluated_nodes": int(res.evaluated_nodes),
        "pruned_count": int(res.pruned_count),
        "backtrack_count": int(res.backtrack_count),
        "elapsed_min": int(verification["elapsed_min"]),
        "window_margin_min": int(verification["window_margin_min"]),
        "total_risk": int(verification["total_risk"]),
        "min_deadline_slack_min": int(verification["min_deadline_slack_min"]),
    }


def plan_single_rollout(
    scenario: RolloutScenario | Mapping[str, Any],
    *,
    beam_width: int = 5,
    prune_threshold: float = 0.5,
    max_steps: int = 120,
    evaluator_mode: Literal["value", "vote"] = "value",
    seed: int = 42,
) -> dict[str, Any]:
    """Solve one rollout scenario comparing Greedy IO/CoT vs ToT-BFS and ToT-DFS."""
    beam_width = require_int(beam_width, "beam_width", min_value=1)
    prune_threshold = require_finite_float(prune_threshold, "prune_threshold", min_value=0.0)
    max_steps = require_int(max_steps, "max_steps", min_value=1)
    seed = require_int(seed, "seed")
    if evaluator_mode not in ("value", "vote"):
        raise ValueError(f"evaluator_mode must be 'value' or 'vote' (got {evaluator_mode!r})")

    norm = normalize_rollout_scenario(scenario)
    task = RolloutPlanTask(norm)
    proposer = task.build_propose_generator()
    val_ev = task.build_value_evaluator()
    vote_ev = task.build_vote_evaluator()
    bfs_ev = val_ev if evaluator_mode == "value" else vote_ev

    io_res = GreedySinglePathController("io").search(task, proposer)
    cot_res = GreedySinglePathController("cot").search(task, proposer)
    bfs_res = ToTBFSController(
        beam_width=beam_width,
        prune_threshold=prune_threshold if evaluator_mode == "value" else 0.0001,
    ).search(task, proposer, bfs_ev)
    bfs_vote_res = ToTBFSController(
        beam_width=beam_width, prune_threshold=0.0001
    ).search(task, proposer, vote_ev)
    dfs_res = ToTDFSController(
        prune_threshold=prune_threshold, max_steps=max_steps
    ).search(task, proposer, val_ev)

    # Also verify seeded sample-generator parity with ToT-BFS.
    sampler = task.build_sample_generator(num_samples=24, seed=seed, deduplicate=True)
    bfs_sample_res = ToTBFSController(
        beam_width=beam_width, prune_threshold=prune_threshold
    ).search(task, sampler, val_ev)

    return deep_snapshot(
        {
            "scenario": norm.name,
            "step_count": len(norm.steps),
            "max_window_min": norm.max_window_min,
            "max_risk_budget": norm.max_risk_budget,
            "controllers": {
                "greedy_io": _summarize_controller_run(norm, io_res),
                "greedy_cot": _summarize_controller_run(norm, cot_res),
                "tot_bfs": _summarize_controller_run(norm, bfs_res),
                "tot_bfs_vote": _summarize_controller_run(norm, bfs_vote_res),
                "tot_dfs": _summarize_controller_run(norm, dfs_res),
                "tot_bfs_sample": _summarize_controller_run(norm, bfs_sample_res),
            },
        }
    )


def run_use_case(
    scenarios: Sequence[RolloutScenario | Mapping[str, Any]] | None = None,
    *,
    beam_width: int = 5,
    prune_threshold: float = 0.5,
    max_steps: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the full zero-downtime rollout planning portfolio and return structured metrics."""
    beam_width = require_int(beam_width, "beam_width", min_value=1)
    prune_threshold = require_finite_float(prune_threshold, "prune_threshold", min_value=0.0)
    max_steps = require_int(max_steps, "max_steps", min_value=1)
    seed = require_int(seed, "seed")

    if scenarios is None:
        scenario_list: list[RolloutScenario | Mapping[str, Any]] = list(
            build_default_rollout_scenarios()
        )
    else:
        scenario_list = materialize_iterable(scenarios, "scenarios", allow_empty=False)

    # Validate unique scenario names and defensive copy before running.
    normalized = [normalize_rollout_scenario(item) for item in scenario_list]
    seen_names: set[str] = set()
    for sc in normalized:
        if sc.name in seen_names:
            raise ValueError(f"Duplicate scenario name {sc.name!r}")
        seen_names.add(sc.name)

    reports = [
        plan_single_rollout(
            sc,
            beam_width=beam_width,
            prune_threshold=prune_threshold,
            max_steps=max_steps,
            evaluator_mode="value",
            seed=seed + idx,
        )
        for idx, sc in enumerate(normalized)
    ]

    total = len(reports)
    metrics = {
        "scenarios_total": total,
        "greedy_io_solved": sum(1 for r in reports if r["controllers"]["greedy_io"]["solved"]),
        "greedy_cot_solved": sum(1 for r in reports if r["controllers"]["greedy_cot"]["solved"]),
        "tot_bfs_solved": sum(1 for r in reports if r["controllers"]["tot_bfs"]["solved"]),
        "tot_bfs_verified": sum(1 for r in reports if r["controllers"]["tot_bfs"]["verified"]),
        "tot_bfs_vote_solved": sum(
            1 for r in reports if r["controllers"]["tot_bfs_vote"]["solved"]
        ),
        "tot_dfs_solved": sum(1 for r in reports if r["controllers"]["tot_dfs"]["solved"]),
        "tot_dfs_verified": sum(1 for r in reports if r["controllers"]["tot_dfs"]["verified"]),
        "tot_bfs_sample_solved": sum(
            1 for r in reports if r["controllers"]["tot_bfs_sample"]["solved"]
        ),
        "tot_dfs_total_pruned": sum(
            r["controllers"]["tot_dfs"]["pruned_count"] for r in reports
        ),
        "tot_dfs_total_backtracks": sum(
            r["controllers"]["tot_dfs"]["backtrack_count"] for r in reports
        ),
        "tot_bfs_total_expanded": sum(
            r["controllers"]["tot_bfs"]["expanded_nodes"] for r in reports
        ),
        "tot_dfs_total_expanded": sum(
            r["controllers"]["tot_dfs"]["expanded_nodes"] for r in reports
        ),
    }

    return deep_snapshot(
        {
            "slug": USE_CASE_SLUG,
            "title": USE_CASE_TITLE,
            "summary": USE_CASE_SUMMARY,
            "metrics": metrics,
            "result": {
                "seed": seed,
                "beam_width": beam_width,
                "prune_threshold": prune_threshold,
                "scenarios": reports,
            },
        }
    )
