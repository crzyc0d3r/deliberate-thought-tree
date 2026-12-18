"""Practical Use Case 2: Multi-Region Cloud Workload Placement & N+1 Failover Planner.

Formulates multi-dimensional cloud workload placement (CPU, RAM, GPU, latency/
residency eligibility, steady-state anti-affinity, monthly budget, and exact
N+1 single-region failover survival) as a `ThoughtTask` for `thought_tree`.

Demonstrates all four axes of Tree-of-Thoughts:
- `ThoughtState` / `FailoverPlacementTask(ThoughtTask)`
- `ProposeGenerator` & `SampleGenerator` (seeded stochastic proposal sampling)
- `ValueEvaluator` (independent lookahead domain, pigeonhole capacity, and
  monotone N+1 failover evacuation pruning) & `VoteEvaluator` (multi-round
  comparative frontier ballots balancing failover headroom and cost)
- `ToTBFSController` & `ToTDFSController` vs `GreedySinglePathController`
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
import math
import random
import re
from typing import Any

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
    require_bool,
    require_finite_float,
    require_int,
    require_mapping,
    require_nonempty_str,
    require_unique_str_tuple,
)

USE_CASE_SLUG = "cloud_failover_packer"
USE_CASE_TITLE = "Multi-Region Cloud Workload Placement & N+1 Failover Planner"
USE_CASE_SUMMARY = (
    "Places heterogeneous CPU/RAM/GPU services across cloud regions under "
    "eligibility, anti-affinity, cost budgets, and N+1 failover evacuation "
    "constraints via ToT-BFS/DFS with Value and Vote evaluators."
)


@dataclass(frozen=True)
class RegionSpec:
    """Cloud region compute capacity and relative monthly cost multiplier."""

    region_id: str
    cpu_capacity: int
    ram_gb_capacity: int
    gpu_capacity: int
    cost_multiplier: float = 1.0


@dataclass(frozen=True)
class WorkloadSpec:
    """Service workload resource demands, residency rules, and failover tier."""

    workload_id: str
    cpu: int
    ram_gb: int
    gpu: int
    base_monthly_cost: float
    eligible_regions: tuple[str, ...]
    anti_affinity: tuple[str, ...] = ()
    critical: bool = False


@dataclass(frozen=True)
class PlacementScenario:
    """Complete multi-region cloud placement scenario."""

    name: str
    regions: tuple[RegionSpec, ...]
    workloads: tuple[WorkloadSpec, ...]
    max_monthly_budget: float | None = None
    require_n_plus_1: bool = True


@dataclass(frozen=True)
class PlacementPayload:
    """Immutable partial placement state for Tree-of-Thoughts search."""

    assignments: tuple[tuple[str, str], ...]  # sorted (workload_id, region_id)
    next_index: int
    total_cost: float

    def assignment_dict(self) -> dict[str, str]:
        return dict(self.assignments)


def normalize_placement_scenario(
    raw: PlacementScenario | Mapping[str, Any],
) -> PlacementScenario:
    """Validate and normalize a PlacementScenario or nested dict specification."""
    if isinstance(raw, PlacementScenario):
        name = require_nonempty_str(raw.name, "scenario.name")
        raw_regions = materialize_iterable(raw.regions, "scenario.regions", allow_empty=False)
        raw_workloads = materialize_iterable(raw.workloads, "scenario.workloads", allow_empty=False)
        budget_raw = raw.max_monthly_budget
        require_n_plus_1 = require_bool(raw.require_n_plus_1, "scenario.require_n_plus_1")
    else:
        mapping = require_mapping(raw, "scenario")
        name = require_nonempty_str(mapping.get("name"), "scenario.name")
        raw_regions = materialize_iterable(
            mapping.get("regions"), "scenario.regions", allow_empty=False
        )
        raw_workloads = materialize_iterable(
            mapping.get("workloads"), "scenario.workloads", allow_empty=False
        )
        budget_raw = mapping.get("max_monthly_budget")
        require_n_plus_1 = require_bool(
            mapping.get("require_n_plus_1", True), "scenario.require_n_plus_1"
        )

    max_monthly_budget: float | None = None
    if budget_raw is not None:
        max_monthly_budget = require_finite_float(
            budget_raw, "scenario.max_monthly_budget", strictly_positive=True
        )

    regions: list[RegionSpec] = []
    region_ids: set[str] = set()
    for idx, entry in enumerate(raw_regions):
        prefix = f"scenario.regions[{idx}]"
        if isinstance(entry, RegionSpec):
            rid = require_nonempty_str(entry.region_id, f"{prefix}.region_id")
            cpu_cap = require_int(entry.cpu_capacity, f"{prefix}.cpu_capacity", min_value=1)
            ram_cap = require_int(entry.ram_gb_capacity, f"{prefix}.ram_gb_capacity", min_value=1)
            gpu_cap = require_int(entry.gpu_capacity, f"{prefix}.gpu_capacity", min_value=0)
            mult = require_finite_float(
                entry.cost_multiplier, f"{prefix}.cost_multiplier", strictly_positive=True
            )
        else:
            rm = require_mapping(entry, prefix)
            rid = require_nonempty_str(rm.get("region_id"), f"{prefix}.region_id")
            cpu_cap = require_int(rm.get("cpu_capacity"), f"{prefix}.cpu_capacity", min_value=1)
            ram_cap = require_int(
                rm.get("ram_gb_capacity"), f"{prefix}.ram_gb_capacity", min_value=1
            )
            gpu_cap = require_int(rm.get("gpu_capacity", 0), f"{prefix}.gpu_capacity", min_value=0)
            mult = require_finite_float(
                rm.get("cost_multiplier", 1.0),
                f"{prefix}.cost_multiplier",
                strictly_positive=True,
            )
        if rid in region_ids:
            raise ValueError(f"Duplicate region_id {rid!r} in scenario {name!r}")
        region_ids.add(rid)
        regions.append(
            RegionSpec(
                region_id=rid,
                cpu_capacity=cpu_cap,
                ram_gb_capacity=ram_cap,
                gpu_capacity=gpu_cap,
                cost_multiplier=mult,
            )
        )

    parsed_workloads: list[WorkloadSpec] = []
    workload_ids: set[str] = set()
    for idx, entry in enumerate(raw_workloads):
        prefix = f"scenario.workloads[{idx}]"
        if isinstance(entry, WorkloadSpec):
            wid = require_nonempty_str(entry.workload_id, f"{prefix}.workload_id")
            cpu = require_int(entry.cpu, f"{prefix}.cpu", min_value=1)
            ram_gb = require_int(entry.ram_gb, f"{prefix}.ram_gb", min_value=1)
            gpu = require_int(entry.gpu, f"{prefix}.gpu", min_value=0)
            base_cost = require_finite_float(
                entry.base_monthly_cost, f"{prefix}.base_monthly_cost", strictly_positive=True
            )
            eligible = require_unique_str_tuple(
                entry.eligible_regions, f"{prefix}.eligible_regions", allow_empty=False
            )
            anti = require_unique_str_tuple(
                entry.anti_affinity, f"{prefix}.anti_affinity", allow_empty=True, sort_items=True
            )
            critical = require_bool(entry.critical, f"{prefix}.critical")
        else:
            wm = require_mapping(entry, prefix)
            wid = require_nonempty_str(wm.get("workload_id"), f"{prefix}.workload_id")
            cpu = require_int(wm.get("cpu"), f"{prefix}.cpu", min_value=1)
            ram_gb = require_int(wm.get("ram_gb"), f"{prefix}.ram_gb", min_value=1)
            gpu = require_int(wm.get("gpu", 0), f"{prefix}.gpu", min_value=0)
            base_cost = require_finite_float(
                wm.get("base_monthly_cost"), f"{prefix}.base_monthly_cost", strictly_positive=True
            )
            eligible = require_unique_str_tuple(
                wm.get("eligible_regions"), f"{prefix}.eligible_regions", allow_empty=False
            )
            anti = require_unique_str_tuple(
                wm.get("anti_affinity", ()),
                f"{prefix}.anti_affinity",
                allow_empty=True,
                sort_items=True,
            )
            critical = require_bool(wm.get("critical", False), f"{prefix}.critical")

        if wid in workload_ids:
            raise ValueError(f"Duplicate workload_id {wid!r} in scenario {name!r}")
        for rid in eligible:
            if rid not in region_ids:
                raise ValueError(f"Workload {wid!r} references unknown eligible region {rid!r}")
        workload_ids.add(wid)
        parsed_workloads.append(
            WorkloadSpec(
                workload_id=wid,
                cpu=cpu,
                ram_gb=ram_gb,
                gpu=gpu,
                base_monthly_cost=base_cost,
                eligible_regions=tuple(sorted(eligible)),
                anti_affinity=anti,
                critical=critical,
            )
        )

    # Validate and symmetrize anti-affinity peers.
    sym_anti: dict[str, set[str]] = {w.workload_id: set() for w in parsed_workloads}
    for w in parsed_workloads:
        for peer in w.anti_affinity:
            if peer == w.workload_id:
                raise ValueError(f"Workload {w.workload_id!r} cannot have anti-affinity with itself")
            if peer not in workload_ids:
                raise ValueError(
                    f"Workload {w.workload_id!r} references unknown anti_affinity peer {peer!r}"
                )
            sym_anti[w.workload_id].add(peer)
            sym_anti[peer].add(w.workload_id)

    normalized_workloads = tuple(
        WorkloadSpec(
            workload_id=w.workload_id,
            cpu=w.cpu,
            ram_gb=w.ram_gb,
            gpu=w.gpu,
            base_monthly_cost=w.base_monthly_cost,
            eligible_regions=w.eligible_regions,
            anti_affinity=tuple(sorted(sym_anti[w.workload_id])),
            critical=w.critical,
        )
        for w in parsed_workloads
    )

    return PlacementScenario(
        name=name,
        regions=tuple(regions),
        workloads=normalized_workloads,
        max_monthly_budget=max_monthly_budget,
        require_n_plus_1=require_n_plus_1,
    )


def _can_evacuate_region(
    failed_region_id: str,
    displaced: Sequence[WorkloadSpec],
    spare: Mapping[str, tuple[int, int, int]],
) -> bool:
    """Exact simultaneous evacuation check for all critical workloads from a failed region."""
    if not displaced:
        return True

    surviving_ids = sorted(rid for rid in spare if rid != failed_region_id)
    if not surviving_ids:
        return False

    # Quick aggregate lower-bound rejection before backtracking.
    need_cpu = sum(w.cpu for w in displaced)
    need_ram = sum(w.ram_gb for w in displaced)
    need_gpu = sum(w.gpu for w in displaced)
    avail_cpu = sum(spare[rid][0] for rid in surviving_ids)
    avail_ram = sum(spare[rid][1] for rid in surviving_ids)
    avail_gpu = sum(spare[rid][2] for rid in surviving_ids)
    if need_cpu > avail_cpu or need_ram > avail_ram or need_gpu > avail_gpu:
        return False

    # Order displaced workloads by tightest demand first (GPU, then CPU, RAM, id).
    ordered = sorted(displaced, key=lambda w: (-w.gpu, -w.cpu, -w.ram_gb, w.workload_id))
    rem = {rid: list(spare[rid]) for rid in surviving_ids}

    def backtrack(idx: int) -> bool:
        if idx == len(ordered):
            return True
        w = ordered[idx]
        for rid in w.eligible_regions:
            if rid == failed_region_id:
                continue
            cap = rem[rid]
            if cap[0] >= w.cpu and cap[1] >= w.ram_gb and cap[2] >= w.gpu:
                cap[0] -= w.cpu
                cap[1] -= w.ram_gb
                cap[2] -= w.gpu
                if backtrack(idx + 1):
                    return True
                cap[0] += w.cpu
                cap[1] += w.ram_gb
                cap[2] += w.gpu
        return False

    return backtrack(0)


def _compute_region_usage(
    scenario: PlacementScenario,
    assignments: Mapping[str, str],
) -> tuple[dict[str, tuple[int, int, int]], dict[str, tuple[int, int, int]], dict[str, list[WorkloadSpec]]]:
    """Return (used_map, spare_map, critical_by_region) for current assignments."""
    used_mut: dict[str, list[int]] = {r.region_id: [0, 0, 0] for r in scenario.regions}
    crit_by_reg: dict[str, list[WorkloadSpec]] = {r.region_id: [] for r in scenario.regions}
    w_map = {w.workload_id: w for w in scenario.workloads}

    for wid, rid in assignments.items():
        w = w_map[wid]
        u = used_mut[rid]
        u[0] += w.cpu
        u[1] += w.ram_gb
        u[2] += w.gpu
        if w.critical:
            crit_by_reg[rid].append(w)

    used: dict[str, tuple[int, int, int]] = {}
    spare: dict[str, tuple[int, int, int]] = {}
    for r in scenario.regions:
        u = used_mut[r.region_id]
        used[r.region_id] = (u[0], u[1], u[2])
        spare[r.region_id] = (
            r.cpu_capacity - u[0],
            r.ram_gb_capacity - u[1],
            r.gpu_capacity - u[2],
        )
    return used, spare, crit_by_reg


def _budget_tolerance(budget: float) -> float:
    """Scale-aware relative floating-point tolerance for exact budget boundary comparisons."""
    return 1e-12 * abs(budget)


def verify_placement_plan(
    scenario: PlacementScenario | Mapping[str, Any],
    assignments: Mapping[str, str],
) -> tuple[bool, dict[str, Any]]:
    """Independently verify all placement, anti-affinity, budget, and N+1 failover rules."""
    norm = normalize_placement_scenario(scenario)
    asgn_map = require_mapping(assignments, "assignments")
    region_map = {r.region_id: r for r in norm.regions}
    workload_map = {w.workload_id: w for w in norm.workloads}
    violations: list[str] = []

    clean_asgn: dict[str, str] = {}
    for wid, rid in asgn_map.items():
        if not isinstance(wid, str) or wid not in workload_map:
            violations.append(f"unknown workload_id {wid!r}")
            continue
        if not isinstance(rid, str) or rid not in region_map:
            violations.append(f"workload {wid!r} assigned to unknown region {rid!r}")
            continue
        clean_asgn[wid] = rid

    missing = sorted(set(workload_map) - set(clean_asgn))
    if missing:
        violations.append(f"unplaced workloads: {missing}")

    step_costs: list[float] = []
    for wid, rid in sorted(clean_asgn.items()):
        w = workload_map[wid]
        r = region_map[rid]
        if rid not in w.eligible_regions:
            violations.append(f"workload {wid!r} placed in ineligible region {rid!r}")
        step_costs.append(w.base_monthly_cost * r.cost_multiplier)
        for peer in w.anti_affinity:
            if clean_asgn.get(peer) == rid and wid < peer:
                violations.append(
                    f"anti-affinity violation: {wid!r} and {peer!r} both placed in {rid!r}"
                )
    total_cost = math.fsum(step_costs)

    _, spare, crit_by_reg = _compute_region_usage(norm, clean_asgn)
    for r in norm.regions:
        s_cpu, s_ram, s_gpu = spare[r.region_id]
        if s_cpu < 0 or s_ram < 0 or s_gpu < 0:
            violations.append(
                f"region {r.region_id!r} capacity exceeded (spare cpu={s_cpu}, ram={s_ram}, gpu={s_gpu})"
            )

    if norm.max_monthly_budget is not None and total_cost > norm.max_monthly_budget + _budget_tolerance(
        norm.max_monthly_budget
    ):
        violations.append(
            f"total_cost {total_cost:.2f} exceeds max_monthly_budget {norm.max_monthly_budget:.2f}"
        )

    n_plus_1_ok = True
    worst_cpu_headroom = min(spare[r.region_id][0] for r in norm.regions)
    for r in norm.regions:
        if not _can_evacuate_region(r.region_id, crit_by_reg[r.region_id], spare):
            n_plus_1_ok = False
            if norm.require_n_plus_1:
                violations.append(
                    f"N+1 failover failure: critical workloads in {r.region_id!r} cannot evacuate"
                )

    total_cost_rounded = round(total_cost, 2)
    budget_margin = (
        round(norm.max_monthly_budget - total_cost, 2)
        if norm.max_monthly_budget is not None
        else 0.0
    )
    summary = {
        "valid": len(violations) == 0,
        "total_monthly_cost": total_cost_rounded,
        "budget_margin": budget_margin,
        "n_plus_1_verified": bool(n_plus_1_ok and len(violations) == 0),
        "min_region_spare_cpu": int(worst_cpu_headroom),
        "violations": violations,
    }
    return len(violations) == 0, summary


class FailoverPlacementTask(ThoughtTask):
    """Tree-of-Thoughts task for multi-region cloud workload placement."""

    _TRAILING_COST_RE = re.compile(r"\s*\(\$[^)]*\)\s*$")

    def __init__(self, scenario: PlacementScenario | Mapping[str, Any]) -> None:
        self.scenario = normalize_placement_scenario(scenario)
        self._region_map: dict[str, RegionSpec] = {r.region_id: r for r in self.scenario.regions}
        self._workload_map: dict[str, WorkloadSpec] = {
            w.workload_id: w for w in self.scenario.workloads
        }
        self._min_workload_cost: dict[str, float] = {
            w.workload_id: min(
                w.base_monthly_cost * self._region_map[rid].cost_multiplier
                for rid in w.eligible_regions
            )
            for w in self.scenario.workloads
        }
        self._suffix_min_cost: tuple[float, ...] = self._build_suffix_min_costs()
        # Scenario-relative scale targets so heuristics remain calibrated across arbitrary scales.
        crit_cpus = [w.cpu for w in self.scenario.workloads if w.critical]
        all_cpus = [w.cpu for w in self.scenario.workloads]
        gpu_cpus = [w.cpu for w in self.scenario.workloads if w.gpu > 0]
        self._mean_region_cpu: float = max(
            1.0, sum(r.cpu_capacity for r in self.scenario.regions) / len(self.scenario.regions)
        )
        self._min_spare_target: float = max(
            1.0,
            float(min(crit_cpus)) if crit_cpus else float(min(all_cpus)),
        )
        self._gpu_slack_target: float = max(
            1.0,
            2.0 * float(max(gpu_cpus)) if gpu_cpus else self._min_spare_target,
        )
        self._max_crit_target: float = max(
            1.0,
            1.5 * (sum(crit_cpus) / len(self.scenario.regions))
            if crit_cpus
            else self._mean_region_cpu,
        )
        self._budget_scale: float = max(
            1.0,
            self.scenario.max_monthly_budget
            if self.scenario.max_monthly_budget is not None
            else self._suffix_min_cost[0],
        )

    def _build_suffix_min_costs(self) -> tuple[float, ...]:
        n = len(self.scenario.workloads)
        suffix = [0.0] * (n + 1)
        for idx in range(n - 1, -1, -1):
            suffix[idx] = math.fsum(
                self._min_workload_cost[w.workload_id]
                for w in self.scenario.workloads[idx:]
            )
        return tuple(suffix)

    @property
    def max_steps(self) -> int:
        return len(self.scenario.workloads)

    def initial_state(self) -> ThoughtState:
        return ThoughtState(
            problem_input=self.scenario.name,
            thoughts=(),
            payload=PlacementPayload(assignments=(), next_index=0, total_cost=0.0),
        )

    def is_goal(self, state: ThoughtState) -> bool:
        payload: PlacementPayload = state.payload
        if payload.next_index != len(self.scenario.workloads):
            return False
        valid, _ = verify_placement_plan(self.scenario, payload.assignment_dict())
        return valid

    def extract_solution(self, state: ThoughtState) -> str:
        payload: PlacementPayload = state.payload
        return ", ".join(f"{wid}->{rid}" for wid, rid in payload.assignments)

    def state_key(self, state: ThoughtState) -> Hashable:
        payload: PlacementPayload = state.payload
        return (payload.next_index, payload.assignments)

    def format_state(self, state: ThoughtState) -> str:
        payload: PlacementPayload = state.payload
        placed = ", ".join(f"{wid}->{rid}" for wid, rid in payload.assignments) or "(none)"
        rem = [w.workload_id for w in self.scenario.workloads[payload.next_index :]]
        return (
            f"Scenario: {self.scenario.name} | Cost: ${payload.total_cost:.2f} | "
            f"Placed: [{placed}] | Remaining: [{', '.join(rem)}]"
        )

    def _feasible_regions_for(
        self,
        workload: WorkloadSpec,
        asgn: Mapping[str, str],
        spare: Mapping[str, tuple[int, int, int]],
    ) -> list[RegionSpec]:
        forbidden_regions = {asgn[p] for p in workload.anti_affinity if p in asgn}
        candidates: list[RegionSpec] = []
        for rid in workload.eligible_regions:
            if rid in forbidden_regions:
                continue
            s_cpu, s_ram, s_gpu = spare[rid]
            if s_cpu >= workload.cpu and s_ram >= workload.ram_gb and s_gpu >= workload.gpu:
                candidates.append(self._region_map[rid])
        return candidates

    def _place_workload(
        self,
        state: ThoughtState,
        workload: WorkloadSpec,
        region: RegionSpec,
    ) -> ThoughtState:
        payload: PlacementPayload = state.payload
        asgn = payload.assignment_dict()
        asgn[workload.workload_id] = region.region_id
        sorted_asgn = tuple(sorted(asgn.items()))
        step_cost = workload.base_monthly_cost * region.cost_multiplier
        # Sum unrounded IEEE-754 floats with math.fsum in canonical order to match verify_placement_plan.
        exact_total = math.fsum(
            self._workload_map[wid].base_monthly_cost * self._region_map[rid].cost_multiplier
            for wid, rid in sorted_asgn
        )
        next_payload = PlacementPayload(
            assignments=sorted_asgn,
            next_index=payload.next_index + 1,
            total_cost=exact_total,
        )
        thought = f"{workload.workload_id} -> {region.region_id} (${step_cost:.2f}/mo)"
        return state.extend(thought=thought, next_payload=next_payload)

    def propose_thoughts(self, state: ThoughtState) -> list[ThoughtState]:
        """Propose legal regional placements ordered by natural cost-first greedy ranking."""
        payload: PlacementPayload = state.payload
        if payload.next_index >= len(self.scenario.workloads):
            return []
        workload = self.scenario.workloads[payload.next_index]
        asgn = payload.assignment_dict()
        _, spare, _ = _compute_region_usage(self.scenario, asgn)
        feasible = self._feasible_regions_for(workload, asgn, spare)

        # Standard cost-first, then highest remaining CPU headroom, then deterministic region_id.
        feasible.sort(
            key=lambda r: (
                workload.base_monthly_cost * r.cost_multiplier,
                -(spare[r.region_id][0] - workload.cpu),
                r.region_id,
            )
        )
        return [self._place_workload(state, workload, r) for r in feasible]

    def direct_io_attempt(self, state: ThoughtState) -> ThoughtState | None:
        """Single-pass first-fit region placement in manifest/region order without lookahead."""
        current = state
        for _ in range(self.max_steps):
            payload: PlacementPayload = current.payload
            if payload.next_index >= len(self.scenario.workloads):
                break
            workload = self.scenario.workloads[payload.next_index]
            asgn = payload.assignment_dict()
            _, spare, _ = _compute_region_usage(self.scenario, asgn)
            feasible = self._feasible_regions_for(workload, asgn, spare)
            if not feasible:
                return current
            # Pick first region in scenario declaration order.
            reg_order = {r.region_id: i for i, r in enumerate(self.scenario.regions)}
            feasible.sort(key=lambda r: reg_order[r.region_id])
            current = self._place_workload(current, workload, feasible[0])
        return current

    def apply_thought(self, state: ThoughtState, thought: str) -> ThoughtState | None:
        payload: PlacementPayload = state.payload
        if payload.next_index >= len(self.scenario.workloads):
            return None
        expected = self.scenario.workloads[payload.next_index]
        raw = thought.strip()
        if not raw:
            return None
        wid: str | None = None
        rid: str | None = None
        # Try exact raw text first, then with trailing formatted cost suffix removed.
        for candidate_text in (raw, self._TRAILING_COST_RE.sub("", raw).strip()):
            if candidate_text.startswith(expected.workload_id):
                rest = candidate_text[len(expected.workload_id) :].strip()
                for sep in ("->", "@", ":"):
                    if rest.startswith(sep):
                        cand_rid = rest[len(sep) :].strip()
                        if cand_rid in self._region_map:
                            wid, rid = expected.workload_id, cand_rid
                            break
            if rid is not None:
                break
        if wid is None or rid is None:
            return None
        asgn = payload.assignment_dict()
        _, spare, _ = _compute_region_usage(self.scenario, asgn)
        feasible_ids = {r.region_id for r in self._feasible_regions_for(expected, asgn, spare)}
        if rid not in feasible_ids:
            return None
        return self._place_workload(state, expected, self._region_map[rid])

    def _lookahead_audit(self, payload: PlacementPayload) -> tuple[str | None, dict[str, float]]:
        """Run admissible lookahead feasibility checks and return heuristic margins."""
        asgn = payload.assignment_dict()
        _, spare, crit_by_reg = _compute_region_usage(self.scenario, asgn)
        remaining = self.scenario.workloads[payload.next_index :]

        # 1. Exact lower-bound monthly budget check using scale-aware tolerance.
        if self.scenario.max_monthly_budget is not None:
            min_final_cost = math.fsum(
                [payload.total_cost, self._suffix_min_cost[payload.next_index]]
            )
            if min_final_cost > self.scenario.max_monthly_budget + _budget_tolerance(
                self.scenario.max_monthly_budget
            ):
                return (
                    f"minimum achievable cost ${min_final_cost:.2f} > budget ${self.scenario.max_monthly_budget:.2f}",
                    {},
                )

        # 2. Monotone N+1 failover check on already-placed critical workloads.
        if self.scenario.require_n_plus_1:
            for r in self.scenario.regions:
                if not _can_evacuate_region(r.region_id, crit_by_reg[r.region_id], spare):
                    return (
                        f"N+1 failover already infeasible for region {r.region_id}",
                        {},
                    )

        # 3. Per-workload domain survival + subset pigeonhole conservation.
        min_options = len(self.scenario.regions)
        subset_groups: dict[tuple[str, ...], list[WorkloadSpec]] = {}
        for w in remaining:
            opts = self._feasible_regions_for(w, asgn, spare)
            if not opts:
                return (f"0 viable regions remain for unplaced workload {w.workload_id}", {})
            if len(opts) < min_options:
                min_options = len(opts)
            elig_key = tuple(sorted(r.region_id for r in opts))
            subset_groups.setdefault(elig_key, []).append(w)

        # Check aggregate demand conservation across all remaining workloads and each eligibility subset.
        total_rem_cpu = sum(w.cpu for w in remaining)
        total_rem_ram = sum(w.ram_gb for w in remaining)
        total_rem_gpu = sum(w.gpu for w in remaining)
        total_spare_cpu = sum(v[0] for v in spare.values())
        total_spare_ram = sum(v[1] for v in spare.values())
        total_spare_gpu = sum(v[2] for v in spare.values())
        if (
            total_rem_cpu > total_spare_cpu
            or total_rem_ram > total_spare_ram
            or total_rem_gpu > total_spare_gpu
        ):
            return ("remaining resource demand exceeds aggregate cluster spare capacity", {})

        for elig_key in sorted(subset_groups):
            elig_set = set(elig_key)
            # Include all remaining workloads whose viable options are a subset of elig_set.
            sub_ws = [
                w
                for k, ws in subset_groups.items()
                if set(k).issubset(elig_set)
                for w in ws
            ]
            sub_cpu = sum(w.cpu for w in sub_ws)
            sub_ram = sum(w.ram_gb for w in sub_ws)
            sub_gpu = sum(w.gpu for w in sub_ws)
            cap_cpu = sum(spare[rid][0] for rid in elig_key)
            cap_ram = sum(spare[rid][1] for rid in elig_key)
            cap_gpu = sum(spare[rid][2] for rid in elig_key)
            if sub_cpu > cap_cpu or sub_ram > cap_ram or sub_gpu > cap_gpu:
                return (
                    f"pigeonhole capacity exhaustion on region subset {list(elig_key)}",
                    {},
                )

        # 4. GPU-region CPU/RAM preservation check (remaining GPU workloads need CPU+RAM in GPU hubs).
        rem_gpu_ws = [w for w in remaining if w.gpu > 0]
        gpu_rids = [r.region_id for r in self.scenario.regions if r.gpu_capacity > 0]
        gpu_spare_cpu = sum(spare[rid][0] for rid in gpu_rids)
        gpu_spare_ram = sum(spare[rid][1] for rid in gpu_rids)
        gpu_spare_gpu = sum(spare[rid][2] for rid in gpu_rids)
        need_gpu_cpu = sum(w.cpu for w in rem_gpu_ws)
        need_gpu_ram = sum(w.ram_gb for w in rem_gpu_ws)
        need_gpu_cnt = sum(w.gpu for w in rem_gpu_ws)
        if rem_gpu_ws:
            if (
                need_gpu_cpu > gpu_spare_cpu
                or need_gpu_ram > gpu_spare_ram
                or need_gpu_cnt > gpu_spare_gpu
            ):
                return ("insufficient CPU/RAM/GPU headroom left in GPU-capable regions", {})
            gpu_cpu_slack = float(gpu_spare_cpu - need_gpu_cpu)
        else:
            gpu_cpu_slack = float(total_spare_cpu - total_rem_cpu)

        # 5. Admissible N+1 global & GPU evacuation reserve lower bound:
        # When the region hosting the largest critical (or critical GPU) workload fails,
        # surviving eligible regions must retain at least that workload's demand after all placements.
        if self.scenario.require_n_plus_1:
            all_crit = [w for w in self.scenario.workloads if w.critical]
            if all_crit:
                max_crit_cpu = max(w.cpu for w in all_crit)
                max_crit_ram = max(w.ram_gb for w in all_crit)
                if (total_spare_cpu - total_rem_cpu) < max_crit_cpu or (
                    total_spare_ram - total_rem_ram
                ) < max_crit_ram:
                    return ("remaining cluster headroom falls below N+1 single-workload evacuation reserve", {})
            all_crit_gpu = [w for w in all_crit if w.gpu > 0]
            if all_crit_gpu:
                max_cg_cpu = max(w.cpu for w in all_crit_gpu)
                max_cg_ram = max(w.ram_gb for w in all_crit_gpu)
                max_cg_gpu = max(w.gpu for w in all_crit_gpu)
                if (
                    (gpu_spare_cpu - need_gpu_cpu) < max_cg_cpu
                    or (gpu_spare_ram - need_gpu_ram) < max_cg_ram
                    or (gpu_spare_gpu - need_gpu_cnt) < max_cg_gpu
                ):
                    return ("GPU-region headroom falls below N+1 critical GPU evacuation reserve", {})

        # Heuristic quality signals for ranking feasible states.
        crit_loads = [sum(w.cpu for w in crit_by_reg[r.region_id]) for r in self.scenario.regions]
        max_crit_load = float(max(crit_loads)) if crit_loads else 0.0
        min_spare_cpu = float(min(v[0] for v in spare.values()))
        budget_slack = (
            self.scenario.max_monthly_budget
            - (payload.total_cost + self._suffix_min_cost[payload.next_index])
            if self.scenario.max_monthly_budget is not None
            else 1000.0
        )

        # Count non-critical CPU-only workloads placed into GPU hubs when a CPU-only hub was eligible.
        cpu_only_rids = {r.region_id for r in self.scenario.regions if r.gpu_capacity == 0}
        gpu_hub_rids = {r.region_id for r in self.scenario.regions if r.gpu_capacity > 0}
        gpu_hub_spill = sum(
            1
            for wid, rid in asgn.items()
            if self._workload_map[wid].gpu == 0
            and not self._workload_map[wid].critical
            and rid in gpu_hub_rids
            and bool(set(self._workload_map[wid].eligible_regions) & cpu_only_rids)
        )

        return (
            None,
            {
                "min_options": float(min_options),
                "gpu_cpu_slack": gpu_cpu_slack,
                "max_crit_load": max_crit_load,
                "min_spare_cpu": min_spare_cpu,
                "budget_slack": budget_slack,
                "total_spare_cpu_after": float(total_spare_cpu - total_rem_cpu),
                "gpu_hub_spill": float(gpu_hub_spill),
            },
        )

    def judge_state(self, state: ThoughtState, eval_idx: int = 0) -> tuple[str, str]:
        """Independent lookahead rating (`sure` / `maybe` / `impossible`)."""
        if self.is_goal(state):
            return ("sure", "verified N+1 failover and budget-compliant placement")

        payload: PlacementPayload = state.payload
        dead_reason, signals = self._lookahead_audit(payload)
        if dead_reason is not None:
            return ("impossible", dead_reason)

        # At depth N-1, verify exact 1-step goal reachability (O(R) check) before rating 'sure'.
        if payload.next_index == len(self.scenario.workloads) - 1:
            children = self.propose_thoughts(state)
            if any(self.is_goal(child) for child in children):
                return ("sure", "final workload has verified goal-compliant placement")
            return ("impossible", "final workload cannot satisfy N+1 failover and budget constraints")

        criterion = eval_idx % 4
        if criterion == 0:
            return ("maybe", "passes N+1 failover, pigeonhole capacity, and budget lookahead")

        if criterion == 1:
            # Prefer offloading non-critical CPU-only workloads onto CPU-only regions
            # without starving any region's relative failover spare headroom.
            if signals["gpu_hub_spill"] == 0.0 and signals["min_spare_cpu"] >= self._min_spare_target:
                return ("maybe", "keeps non-critical CPU workloads off scarce GPU hubs with safe headroom")
            return ("impossible", "spills onto GPU hub or squeezes regional failover headroom")

        if criterion == 2:
            if signals["gpu_cpu_slack"] >= self._gpu_slack_target:
                return ("maybe", "preserves ample GPU-region CPU headroom")
            return ("impossible", "tight GPU-region CPU headroom")

        # criterion == 3: reward balanced regional headroom and critical-load dispersion.
        if (
            signals["min_spare_cpu"] >= self._min_spare_target
            and signals["max_crit_load"] <= self._max_crit_target
        ):
            return ("maybe", "balanced regional headroom and bounded per-region critical load")
        return ("impossible", "concentrated critical load or narrow regional headroom")

    def comparative_vote(
        self, states: Sequence[ThoughtState], round_idx: int
    ) -> dict[int, float]:
        """Comparative frontier voting balancing GPU slack, failover headroom, and cost."""
        ballot: dict[int, float] = {}
        scored: list[tuple[int, float, float, float, float, tuple[tuple[str, str], ...]]] = []

        for idx, st in enumerate(states):
            payload: PlacementPayload = st.payload
            if self.is_goal(st):
                scored.append((idx, 100.0, 1e9, 1e9, payload.total_cost, payload.assignments))
                continue
            dead_reason, signals = self._lookahead_audit(payload)
            if dead_reason is not None:
                continue
            if payload.next_index == len(self.scenario.workloads) - 1:
                if not any(self.is_goal(child) for child in self.propose_thoughts(st)):
                    continue

            norm_gpu_slack = signals["gpu_cpu_slack"] / self._mean_region_cpu
            norm_spare = signals["min_spare_cpu"] / self._mean_region_cpu
            norm_crit = signals["max_crit_load"] / self._mean_region_cpu
            norm_budget = signals["budget_slack"] / self._budget_scale

            focus = round_idx % 4
            if focus == 0:
                score = 10.0 + 16.0 * norm_gpu_slack + 12.0 * norm_spare
            elif focus == 1:
                score = 10.0 + 2.0 * signals["min_options"] - 8.0 * norm_crit
            elif focus == 2:
                score = 10.0 + 20.0 * norm_budget + 10.0 * norm_gpu_slack
            else:
                score = 10.0 + 11.0 * norm_spare + 1.5 * signals["min_options"]
            scored.append(
                (
                    idx,
                    score,
                    signals["gpu_cpu_slack"],
                    signals["min_spare_cpu"],
                    payload.total_cost,
                    payload.assignments,
                )
            )

        if not scored:
            return ballot
        # Deterministic domain + canonical-state tie-break independent of candidate list order.
        scored.sort(
            key=lambda item: (
                -round(item[1], 9),
                -item[2],
                -item[3],
                round(item[4], 9),
                item[5],
                item[0],
            )
        )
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
            weights = [1.0 / (1.0 + 0.06 * idx) for idx in range(len(proposals))]
            return rng.choices(proposals, weights=weights, k=1)[0]

        return SampleGenerator(
            sampler=sampler,
            num_samples=num_samples,
            seed=seed,
            deduplicate=deduplicate,
            key_fn=self.state_key,
        )

    def build_value_evaluator(self, num_evals: int = 4) -> ValueEvaluator:
        return ValueEvaluator(judge=self.judge_state, num_evals=num_evals, aggregate="sum")

    def build_vote_evaluator(self, num_votes: int = 4) -> VoteEvaluator:
        return VoteEvaluator(voter=self.comparative_vote, num_votes=num_votes)


def build_default_placement_scenarios() -> tuple[PlacementScenario, ...]:
    """Return 3 multi-region cloud placement scenarios spanning small, medium, and large scales."""
    saas_core = PlacementScenario(
        name="saas_core_3region",
        max_monthly_budget=14500.0,
        require_n_plus_1=True,
        regions=(
            RegionSpec("us-east", cpu_capacity=24, ram_gb_capacity=64, gpu_capacity=2, cost_multiplier=1.00),
            RegionSpec("us-west", cpu_capacity=24, ram_gb_capacity=64, gpu_capacity=2, cost_multiplier=1.18),
            RegionSpec("eu-central", cpu_capacity=28, ram_gb_capacity=68, gpu_capacity=0, cost_multiplier=1.12),
        ),
        workloads=(
            WorkloadSpec("web-edge", 6, 12, 0, 1200.0, ("us-east", "us-west", "eu-central"), (), False),
            WorkloadSpec("analytics-etl", 6, 16, 0, 1400.0, ("us-east", "us-west", "eu-central"), (), False),
            WorkloadSpec("checkout-primary", 8, 16, 0, 1800.0, ("us-east", "us-west", "eu-central"), ("checkout-replica",), True),
            WorkloadSpec("checkout-replica", 8, 16, 0, 1800.0, ("us-east", "us-west", "eu-central"), ("checkout-primary",), True),
            WorkloadSpec("fraud-gpu-a", 8, 24, 1, 2400.0, ("us-east", "us-west"), ("fraud-gpu-b",), True),
            WorkloadSpec("fraud-gpu-b", 8, 24, 1, 2400.0, ("us-east", "us-west"), ("fraud-gpu-a",), True),
            WorkloadSpec("eu-ledger-api", 6, 16, 0, 1300.0, ("eu-central", "us-west"), (), True),
        ),
    )

    global_ai = PlacementScenario(
        name="global_ai_platform_4region",
        max_monthly_budget=23500.0,
        require_n_plus_1=True,
        regions=(
            RegionSpec("us-east-1", cpu_capacity=32, ram_gb_capacity=96, gpu_capacity=2, cost_multiplier=1.00),
            RegionSpec("us-west-2", cpu_capacity=32, ram_gb_capacity=96, gpu_capacity=2, cost_multiplier=1.16),
            RegionSpec("eu-west-1", cpu_capacity=32, ram_gb_capacity=96, gpu_capacity=2, cost_multiplier=1.22),
            RegionSpec("ap-south-1", cpu_capacity=36, ram_gb_capacity=96, gpu_capacity=0, cost_multiplier=1.08),
        ),
        workloads=(
            WorkloadSpec("search-indexer", 10, 24, 0, 1500.0, ("us-east-1", "us-west-2", "eu-west-1", "ap-south-1"), (), False),
            WorkloadSpec("log-aggregator", 10, 24, 0, 1400.0, ("us-east-1", "us-west-2", "eu-west-1", "ap-south-1"), (), False),
            WorkloadSpec("reporting-batch", 8, 20, 0, 1200.0, ("us-east-1", "us-west-2", "eu-west-1", "ap-south-1"), (), False),
            WorkloadSpec("payments-db-a", 8, 24, 0, 2200.0, ("us-east-1", "us-west-2", "eu-west-1"), ("payments-db-b",), True),
            WorkloadSpec("payments-db-b", 8, 24, 0, 2200.0, ("us-east-1", "us-west-2", "eu-west-1"), ("payments-db-a",), True),
            WorkloadSpec("llm-serve-us-a", 10, 32, 1, 3200.0, ("us-east-1", "us-west-2"), ("llm-serve-us-b",), True),
            WorkloadSpec("llm-serve-us-b", 10, 32, 1, 3200.0, ("us-east-1", "us-west-2"), ("llm-serve-us-a",), True),
            WorkloadSpec("llm-serve-eu", 10, 32, 1, 3100.0, ("eu-west-1", "us-east-1"), (), True),
            WorkloadSpec("eu-vault-api", 6, 16, 0, 1600.0, ("eu-west-1", "ap-south-1"), (), True),
        ),
    )

    enterprise_mesh = PlacementScenario(
        name="enterprise_mesh_4region",
        max_monthly_budget=32000.0,
        require_n_plus_1=True,
        regions=(
            RegionSpec("us-east-1", cpu_capacity=40, ram_gb_capacity=128, gpu_capacity=3, cost_multiplier=1.00),
            RegionSpec("us-west-2", cpu_capacity=40, ram_gb_capacity=128, gpu_capacity=3, cost_multiplier=1.15),
            RegionSpec("eu-west-1", cpu_capacity=40, ram_gb_capacity=128, gpu_capacity=2, cost_multiplier=1.22),
            RegionSpec("ap-south-1", cpu_capacity=40, ram_gb_capacity=128, gpu_capacity=0, cost_multiplier=1.07),
        ),
        workloads=(
            WorkloadSpec("clickstream-etl", 10, 24, 0, 1500.0, ("us-east-1", "us-west-2", "eu-west-1", "ap-south-1"), (), False),
            WorkloadSpec("metrics-rollup", 10, 24, 0, 1400.0, ("us-east-1", "us-west-2", "eu-west-1", "ap-south-1"), (), False),
            WorkloadSpec("warehouse-sync", 10, 24, 0, 1450.0, ("us-east-1", "us-west-2", "eu-west-1", "ap-south-1"), (), False),
            WorkloadSpec("cdn-cache-warm", 8, 20, 0, 1200.0, ("us-east-1", "us-west-2", "eu-west-1", "ap-south-1"), (), False),
            WorkloadSpec("ledger-db-a", 8, 24, 0, 2300.0, ("us-east-1", "us-west-2", "eu-west-1"), ("ledger-db-b",), True),
            WorkloadSpec("ledger-db-b", 8, 24, 0, 2300.0, ("us-east-1", "us-west-2", "eu-west-1"), ("ledger-db-a",), True),
            WorkloadSpec("auth-core-a", 6, 16, 0, 1800.0, ("us-east-1", "us-west-2", "eu-west-1"), ("auth-core-b",), True),
            WorkloadSpec("auth-core-b", 6, 16, 0, 1800.0, ("us-east-1", "us-west-2", "eu-west-1"), ("auth-core-a",), True),
            WorkloadSpec("embed-gpu-a", 10, 32, 1, 3100.0, ("us-east-1", "us-west-2"), ("embed-gpu-b",), True),
            WorkloadSpec("embed-gpu-b", 10, 32, 1, 3100.0, ("us-east-1", "us-west-2"), ("embed-gpu-a",), True),
            WorkloadSpec("rerank-gpu-eu", 10, 32, 1, 3000.0, ("eu-west-1", "us-east-1"), (), True),
            WorkloadSpec("apac-gateway", 8, 20, 0, 1700.0, ("ap-south-1", "eu-west-1"), (), True),
        ),
    )
    return (saas_core, global_ai, enterprise_mesh)


def _summarize_placement_run(
    scenario: PlacementScenario,
    res: SearchResult,
) -> dict[str, Any]:
    assignments: dict[str, str] = {}
    verified = False
    verification: dict[str, Any] = {
        "valid": False,
        "total_monthly_cost": 0.0,
        "budget_margin": 0.0,
        "n_plus_1_verified": False,
        "min_region_spare_cpu": 0,
        "violations": ["no solution found"],
    }
    if res.solved and res.goal_state is not None:
        assignments = res.goal_state.payload.assignment_dict()
        verified, verification = verify_placement_plan(scenario, assignments)
    return {
        "algorithm": res.algorithm,
        "solved": bool(res.solved),
        "verified": bool(verified),
        "n_plus_1_verified": bool(verification["n_plus_1_verified"]),
        "assignments": dict(sorted(assignments.items())),
        "total_monthly_cost": float(verification["total_monthly_cost"]),
        "budget_margin": float(verification["budget_margin"]),
        "min_region_spare_cpu": int(verification["min_region_spare_cpu"]),
        "expanded_nodes": int(res.expanded_nodes),
        "generated_nodes": int(res.generated_nodes),
        "evaluated_nodes": int(res.evaluated_nodes),
        "pruned_count": int(res.pruned_count),
        "backtrack_count": int(res.backtrack_count),
    }


def plan_single_placement(
    scenario: PlacementScenario | Mapping[str, Any],
    *,
    beam_width: int = 8,
    prune_threshold: float = 0.5,
    max_steps: int = 160,
    seed: int = 42,
) -> dict[str, Any]:
    """Solve one cloud placement scenario across Greedy IO/CoT, ToT-BFS (Value/Vote/Sample), and ToT-DFS."""
    beam_width = require_int(beam_width, "beam_width", min_value=1)
    prune_threshold = require_finite_float(prune_threshold, "prune_threshold", min_value=0.0)
    max_steps = require_int(max_steps, "max_steps", min_value=1)
    seed = require_int(seed, "seed")

    norm = normalize_placement_scenario(scenario)
    task = FailoverPlacementTask(norm)
    proposer = task.build_propose_generator()
    sampler = task.build_sample_generator(num_samples=24, seed=seed, deduplicate=True)
    val_ev = task.build_value_evaluator()
    vote_ev = task.build_vote_evaluator()

    io_res = GreedySinglePathController("io").search(task, proposer)
    cot_res = GreedySinglePathController("cot").search(task, proposer)
    bfs_val_res = ToTBFSController(
        beam_width=beam_width, prune_threshold=prune_threshold
    ).search(task, proposer, val_ev)
    bfs_vote_res = ToTBFSController(
        beam_width=beam_width, prune_threshold=0.0001
    ).search(task, proposer, vote_ev)
    bfs_sample_vote_res = ToTBFSController(
        beam_width=beam_width, prune_threshold=0.0001
    ).search(task, sampler, vote_ev)
    dfs_val_res = ToTDFSController(
        prune_threshold=prune_threshold, max_steps=max_steps
    ).search(task, proposer, val_ev)

    return deep_snapshot(
        {
            "scenario": norm.name,
            "region_count": len(norm.regions),
            "workload_count": len(norm.workloads),
            "max_monthly_budget": norm.max_monthly_budget,
            "controllers": {
                "greedy_io": _summarize_placement_run(norm, io_res),
                "greedy_cot": _summarize_placement_run(norm, cot_res),
                "tot_bfs_value": _summarize_placement_run(norm, bfs_val_res),
                "tot_bfs_vote": _summarize_placement_run(norm, bfs_vote_res),
                "tot_bfs_sample_vote": _summarize_placement_run(norm, bfs_sample_vote_res),
                "tot_dfs_value": _summarize_placement_run(norm, dfs_val_res),
            },
        }
    )


def run_use_case(
    scenarios: Sequence[PlacementScenario | Mapping[str, Any]] | None = None,
    *,
    beam_width: int = 8,
    prune_threshold: float = 0.5,
    max_steps: int = 160,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the multi-region cloud placement portfolio and return structured metrics."""
    beam_width = require_int(beam_width, "beam_width", min_value=1)
    prune_threshold = require_finite_float(prune_threshold, "prune_threshold", min_value=0.0)
    max_steps = require_int(max_steps, "max_steps", min_value=1)
    seed = require_int(seed, "seed")

    if scenarios is None:
        scenario_list: list[PlacementScenario | Mapping[str, Any]] = list(
            build_default_placement_scenarios()
        )
    else:
        scenario_list = materialize_iterable(scenarios, "scenarios", allow_empty=False)

    normalized = [normalize_placement_scenario(item) for item in scenario_list]
    seen_names: set[str] = set()
    for sc in normalized:
        if sc.name in seen_names:
            raise ValueError(f"Duplicate scenario name {sc.name!r}")
        seen_names.add(sc.name)

    reports = [
        plan_single_placement(
            sc,
            beam_width=beam_width,
            prune_threshold=prune_threshold,
            max_steps=max_steps,
            seed=seed + idx,
        )
        for idx, sc in enumerate(normalized)
    ]

    total = len(reports)
    metrics = {
        "scenarios_total": total,
        "greedy_io_solved": sum(1 for r in reports if r["controllers"]["greedy_io"]["solved"]),
        "greedy_cot_solved": sum(1 for r in reports if r["controllers"]["greedy_cot"]["solved"]),
        "tot_bfs_value_solved": sum(
            1 for r in reports if r["controllers"]["tot_bfs_value"]["solved"]
        ),
        "tot_bfs_vote_solved": sum(
            1 for r in reports if r["controllers"]["tot_bfs_vote"]["solved"]
        ),
        "tot_bfs_sample_vote_solved": sum(
            1 for r in reports if r["controllers"]["tot_bfs_sample_vote"]["solved"]
        ),
        "tot_dfs_value_solved": sum(
            1 for r in reports if r["controllers"]["tot_dfs_value"]["solved"]
        ),
        "tot_bfs_vote_verified": sum(
            1 for r in reports if r["controllers"]["tot_bfs_vote"]["verified"]
        ),
        "tot_dfs_value_verified": sum(
            1 for r in reports if r["controllers"]["tot_dfs_value"]["verified"]
        ),
        "tot_bfs_vote_n_plus_1_verified": sum(
            1 for r in reports if r["controllers"]["tot_bfs_vote"]["n_plus_1_verified"]
        ),
        "tot_dfs_value_n_plus_1_verified": sum(
            1 for r in reports if r["controllers"]["tot_dfs_value"]["n_plus_1_verified"]
        ),
        "tot_dfs_total_pruned": sum(
            r["controllers"]["tot_dfs_value"]["pruned_count"] for r in reports
        ),
        "tot_dfs_total_backtracks": sum(
            r["controllers"]["tot_dfs_value"]["backtrack_count"] for r in reports
        ),
        "tot_bfs_vote_total_cost": round(
            sum(r["controllers"]["tot_bfs_vote"]["total_monthly_cost"] for r in reports), 2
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
