"""Practical Use Case 3: Follow-the-Sun On-Call Shift & Skill-Coverage Roster Planner.

Models multi-day global on-call shift scheduling as a `ThoughtTask` under hard
specialty-skill requirements, availability blackouts, mandatory rest-gap
cooldowns (`min_slot_gap`), per-engineer shift caps (`max_shifts`), and
out-of-timezone fatigue limits (`max_off_tz_assignments`).

Why Tree-of-Thoughts excels over single-path greedy rostering:
Chronological fair-greedy schedulers (`GreedySinglePathController`) assign
preferred-timezone engineers with the lightest current load to early generalist
shifts, accidentally placing scarce multi-skill specialists (`db`/`sec`/`net`)
on rest cooldown or exhausting their shift cap right before critical specialist
windows arrive. `OnCallRosterTask` pairs `ToT-BFS` and `ToT-DFS` with an
admissible interval-packing Hall-capacity lookahead (`ValueEvaluator`) and
comparative specialist-slack frontier voting (`VoteEvaluator`).
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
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
    require_finite_float,
    require_int,
    require_mapping,
    require_nonempty_str,
    require_unique_str_tuple,
)

USE_CASE_SLUG = "oncall_roster_scheduler"
USE_CASE_TITLE = "Follow-the-Sun On-Call Shift & Skill-Coverage Roster Planner"
USE_CASE_SUMMARY = (
    "Constructs fatigue-safe, skill-compliant global on-call rosters under "
    "cooldown gaps, blackouts, shift caps, and specialist scarcity via "
    "ToT-BFS and ToT-DFS with interval-packing Hall-capacity lookahead."
)


@dataclass(frozen=True)
class EngineerSpec:
    """On-call engineer profile with skills, capacity cap, timezone preferences, and blackouts."""

    engineer_id: str
    skills: tuple[str, ...]
    max_shifts: int
    preferred_timezones: tuple[str, ...] = ()
    unavailable_shifts: tuple[str, ...] = ()


@dataclass(frozen=True)
class ShiftSpec:
    """Single chronological on-call shift window."""

    shift_id: str
    slot_index: int
    timezone: str
    required_skills: tuple[str, ...]
    severity_tier: str = "standard"


@dataclass(frozen=True)
class RosterScenario:
    """Complete follow-the-sun on-call rostering scenario."""

    name: str
    engineers: tuple[EngineerSpec, ...]
    shifts: tuple[ShiftSpec, ...]
    min_slot_gap: int = 2
    max_off_tz_assignments: int | None = None


@dataclass(frozen=True)
class RosterPayload:
    """Immutable partial roster state for Tree-of-Thoughts search."""

    assignments: tuple[tuple[str, str], ...]  # (shift_id, engineer_id) in chronological order
    next_index: int
    off_tz_count: int

    def assignment_dict(self) -> dict[str, str]:
        return dict(self.assignments)


def normalize_roster_scenario(raw: RosterScenario | Mapping[str, Any]) -> RosterScenario:
    """Validate and normalize a RosterScenario or nested dict specification."""
    if isinstance(raw, RosterScenario):
        name = require_nonempty_str(raw.name, "scenario.name")
        raw_engineers = materialize_iterable(raw.engineers, "scenario.engineers", allow_empty=False)
        raw_shifts = materialize_iterable(raw.shifts, "scenario.shifts", allow_empty=False)
        min_slot_gap = require_int(raw.min_slot_gap, "scenario.min_slot_gap", min_value=1)
        max_off_raw = raw.max_off_tz_assignments
    else:
        mapping = require_mapping(raw, "scenario")
        name = require_nonempty_str(mapping.get("name"), "scenario.name")
        raw_engineers = materialize_iterable(
            mapping.get("engineers"), "scenario.engineers", allow_empty=False
        )
        raw_shifts = materialize_iterable(
            mapping.get("shifts"), "scenario.shifts", allow_empty=False
        )
        min_slot_gap = require_int(
            mapping.get("min_slot_gap", 2), "scenario.min_slot_gap", min_value=1
        )
        max_off_raw = mapping.get("max_off_tz_assignments")

    max_off_tz: int | None = None
    if max_off_raw is not None:
        max_off_tz = require_int(max_off_raw, "scenario.max_off_tz_assignments", min_value=0)

    parsed_shifts: list[ShiftSpec] = []
    shift_ids: set[str] = set()
    slot_indices: set[int] = set()
    for idx, entry in enumerate(raw_shifts):
        prefix = f"scenario.shifts[{idx}]"
        if isinstance(entry, ShiftSpec):
            sid = require_nonempty_str(entry.shift_id, f"{prefix}.shift_id")
            slot_idx = require_int(entry.slot_index, f"{prefix}.slot_index", min_value=0)
            tz = require_nonempty_str(entry.timezone, f"{prefix}.timezone").lower()
            req_skills = require_unique_str_tuple(
                entry.required_skills,
                f"{prefix}.required_skills",
                allow_empty=False,
                sort_items=True,
                lowercase=True,
            )
            sev = require_nonempty_str(entry.severity_tier, f"{prefix}.severity_tier").lower()
        else:
            sm = require_mapping(entry, prefix)
            sid = require_nonempty_str(sm.get("shift_id"), f"{prefix}.shift_id")
            slot_idx = require_int(sm.get("slot_index"), f"{prefix}.slot_index", min_value=0)
            tz = require_nonempty_str(sm.get("timezone"), f"{prefix}.timezone").lower()
            req_skills = require_unique_str_tuple(
                sm.get("required_skills"),
                f"{prefix}.required_skills",
                allow_empty=False,
                sort_items=True,
                lowercase=True,
            )
            sev = require_nonempty_str(
                sm.get("severity_tier", "standard"), f"{prefix}.severity_tier"
            ).lower()

        if sev not in ("standard", "critical"):
            raise ValueError(
                f"{prefix}.severity_tier must be 'standard' or 'critical' (got {sev!r})"
            )
        if sid in shift_ids:
            raise ValueError(f"Duplicate shift_id {sid!r} in scenario {name!r}")
        if slot_idx in slot_indices:
            raise ValueError(f"Duplicate slot_index {slot_idx} in scenario {name!r}")
        shift_ids.add(sid)
        slot_indices.add(slot_idx)
        parsed_shifts.append(
            ShiftSpec(
                shift_id=sid,
                slot_index=slot_idx,
                timezone=tz,
                required_skills=req_skills,
                severity_tier=sev,
            )
        )

    parsed_shifts.sort(key=lambda s: (s.slot_index, s.shift_id))

    parsed_engineers: list[EngineerSpec] = []
    engineer_ids: set[str] = set()
    for idx, entry in enumerate(raw_engineers):
        prefix = f"scenario.engineers[{idx}]"
        if isinstance(entry, EngineerSpec):
            eid = require_nonempty_str(entry.engineer_id, f"{prefix}.engineer_id")
            skills = require_unique_str_tuple(
                entry.skills,
                f"{prefix}.skills",
                allow_empty=False,
                sort_items=True,
                lowercase=True,
            )
            max_shifts = require_int(entry.max_shifts, f"{prefix}.max_shifts", min_value=0)
            pref_tz = require_unique_str_tuple(
                entry.preferred_timezones,
                f"{prefix}.preferred_timezones",
                allow_empty=True,
                sort_items=True,
                lowercase=True,
            )
            unavail = require_unique_str_tuple(
                entry.unavailable_shifts,
                f"{prefix}.unavailable_shifts",
                allow_empty=True,
                sort_items=True,
            )
        else:
            em = require_mapping(entry, prefix)
            eid = require_nonempty_str(em.get("engineer_id"), f"{prefix}.engineer_id")
            skills = require_unique_str_tuple(
                em.get("skills"),
                f"{prefix}.skills",
                allow_empty=False,
                sort_items=True,
                lowercase=True,
            )
            max_shifts = require_int(em.get("max_shifts"), f"{prefix}.max_shifts", min_value=0)
            pref_tz = require_unique_str_tuple(
                em.get("preferred_timezones", ()),
                f"{prefix}.preferred_timezones",
                allow_empty=True,
                sort_items=True,
                lowercase=True,
            )
            unavail = require_unique_str_tuple(
                em.get("unavailable_shifts", ()),
                f"{prefix}.unavailable_shifts",
                allow_empty=True,
                sort_items=True,
            )

        if eid in engineer_ids:
            raise ValueError(f"Duplicate engineer_id {eid!r} in scenario {name!r}")
        for blk_sid in unavail:
            if blk_sid not in shift_ids:
                raise ValueError(
                    f"Engineer {eid!r} references unknown unavailable shift {blk_sid!r}"
                )
        engineer_ids.add(eid)
        parsed_engineers.append(
            EngineerSpec(
                engineer_id=eid,
                skills=skills,
                max_shifts=max_shifts,
                preferred_timezones=pref_tz,
                unavailable_shifts=unavail,
            )
        )

    return RosterScenario(
        name=name,
        engineers=tuple(parsed_engineers),
        shifts=tuple(parsed_shifts),
        min_slot_gap=min_slot_gap,
        max_off_tz_assignments=max_off_tz,
    )


def verify_roster_plan(
    scenario: RosterScenario | Mapping[str, Any],
    assignments: Mapping[str, str],
) -> tuple[bool, dict[str, Any]]:
    """Independently verify every shift, skill, blackout, cooldown, cap, and timezone rule."""
    norm = normalize_roster_scenario(scenario)
    asgn_map = require_mapping(assignments, "assignments")
    shift_map = {s.shift_id: s for s in norm.shifts}
    eng_map = {e.engineer_id: e for e in norm.engineers}
    violations: list[str] = []

    clean_asgn: dict[str, str] = {}
    for sid, eid in asgn_map.items():
        if not isinstance(sid, str) or sid not in shift_map:
            violations.append(f"unknown shift_id {sid!r}")
            continue
        if not isinstance(eid, str) or eid not in eng_map:
            violations.append(f"shift {sid!r} assigned to unknown engineer {eid!r}")
            continue
        clean_asgn[sid] = eid

    missing = [s.shift_id for s in norm.shifts if s.shift_id not in clean_asgn]
    if missing:
        violations.append(f"uncovered shifts: {missing}")

    eng_slots: dict[str, list[int]] = {e.engineer_id: [] for e in norm.engineers}
    off_tz_count = 0
    in_tz_count = 0

    for shift in norm.shifts:
        eid = clean_asgn.get(shift.shift_id)
        if eid is None:
            continue
        eng = eng_map[eid]
        if not set(shift.required_skills).issubset(set(eng.skills)):
            missing_sk = sorted(set(shift.required_skills) - set(eng.skills))
            violations.append(
                f"engineer {eid!r} lacks required skills {missing_sk} for {shift.shift_id!r}"
            )
        if shift.shift_id in eng.unavailable_shifts:
            violations.append(
                f"engineer {eid!r} is blacked out on shift {shift.shift_id!r}"
            )
        if shift.timezone in eng.preferred_timezones:
            in_tz_count += 1
        else:
            off_tz_count += 1
        eng_slots[eid].append(shift.slot_index)

    min_observed_gap: int | None = None
    loads: list[int] = []
    for eng in norm.engineers:
        slots = sorted(eng_slots[eng.engineer_id])
        loads.append(len(slots))
        if len(slots) > eng.max_shifts:
            violations.append(
                f"engineer {eng.engineer_id!r} assigned {len(slots)} shifts > max_shifts {eng.max_shifts}"
            )
        for prev_slot, next_slot in zip(slots, slots[1:]):
            gap = next_slot - prev_slot
            if min_observed_gap is None or gap < min_observed_gap:
                min_observed_gap = gap
            if gap < norm.min_slot_gap:
                violations.append(
                    f"engineer {eng.engineer_id!r} violated rest gap ({gap} < {norm.min_slot_gap}) "
                    f"between slots {prev_slot} and {next_slot}"
                )

    if norm.max_off_tz_assignments is not None and off_tz_count > norm.max_off_tz_assignments:
        violations.append(
            f"off_tz_assignments {off_tz_count} > max_off_tz_assignments {norm.max_off_tz_assignments}"
        )

    tz_match_rate = round(in_tz_count / len(norm.shifts), 4) if norm.shifts else 0.0
    load_spread = (max(loads) - min(loads)) if loads else 0
    summary = {
        "valid": len(violations) == 0,
        "shifts_covered": len(clean_asgn),
        "in_tz_count": in_tz_count,
        "off_tz_count": off_tz_count,
        "tz_match_rate": tz_match_rate,
        "load_spread": int(load_spread),
        "min_observed_gap": int(min_observed_gap) if min_observed_gap is not None else norm.min_slot_gap,
        "violations": violations,
    }
    return len(violations) == 0, summary


def _max_interval_pack(sorted_slots: Sequence[int], min_gap: int, cap: int) -> int:
    """Exact maximum subset of sorted slot indices with pairwise gap >= min_gap, capped at cap."""
    if cap <= 0 or not sorted_slots:
        return 0
    taken = 0
    last: int | None = None
    for slot in sorted_slots:
        if last is None or slot - last >= min_gap:
            taken += 1
            last = slot
            if taken >= cap:
                break
    return taken


class OnCallRosterTask(ThoughtTask):
    """Tree-of-Thoughts task for global follow-the-sun on-call shift rostering."""

    _TRAILING_TAG_RE = re.compile(r"\s*\((?:in-tz|off-tz)[^)]*\)\s*$")

    def __init__(self, scenario: RosterScenario | Mapping[str, Any]) -> None:
        self.scenario = normalize_roster_scenario(scenario)
        self._eng_map: dict[str, EngineerSpec] = {
            e.engineer_id: e for e in self.scenario.engineers
        }
        self._eng_skills: dict[str, frozenset[str]] = {
            e.engineer_id: frozenset(e.skills) for e in self.scenario.engineers
        }
        self._eng_unavail: dict[str, frozenset[str]] = {
            e.engineer_id: frozenset(e.unavailable_shifts) for e in self.scenario.engineers
        }
        self._eng_pref_tz: dict[str, frozenset[str]] = {
            e.engineer_id: frozenset(e.preferred_timezones) for e in self.scenario.engineers
        }
        self._shift_map: dict[str, ShiftSpec] = {s.shift_id: s for s in self.scenario.shifts}
        self._all_skills: tuple[str, ...] = tuple(
            sorted({sk for s in self.scenario.shifts for sk in s.required_skills})
        )
        # Identify scarce skills (held by strictly fewer than half of engineers, or <= 2).
        skill_holders: dict[str, int] = {
            sk: sum(1 for e in self.scenario.engineers if sk in self._eng_skills[e.engineer_id])
            for sk in self._all_skills
        }
        self._scarce_skills: frozenset[str] = frozenset(
            sk
            for sk, cnt in skill_holders.items()
            if cnt <= max(2, len(self.scenario.engineers) // 2)
        )

    @property
    def max_steps(self) -> int:
        return len(self.scenario.shifts)

    def initial_state(self) -> ThoughtState:
        return ThoughtState(
            problem_input=self.scenario.name,
            thoughts=(),
            payload=RosterPayload(assignments=(), next_index=0, off_tz_count=0),
        )

    def is_goal(self, state: ThoughtState) -> bool:
        payload: RosterPayload = state.payload
        if payload.next_index != len(self.scenario.shifts):
            return False
        valid, _ = verify_roster_plan(self.scenario, payload.assignment_dict())
        return valid

    def extract_solution(self, state: ThoughtState) -> str:
        payload: RosterPayload = state.payload
        return ", ".join(f"{sid}={eid}" for sid, eid in payload.assignments)

    def _engineer_stats(
        self, payload: RosterPayload
    ) -> tuple[dict[str, int], dict[str, int | None]]:
        counts = {e.engineer_id: 0 for e in self.scenario.engineers}
        last_slot: dict[str, int | None] = {e.engineer_id: None for e in self.scenario.engineers}
        for sid, eid in payload.assignments:
            counts[eid] += 1
            slot = self._shift_map[sid].slot_index
            prev = last_slot[eid]
            if prev is None or slot > prev:
                last_slot[eid] = slot
        return counts, last_slot

    def state_key(self, state: ThoughtState) -> Hashable:
        """Exact Markovian state key for shift-by-shift rostering.

        Future feasibility depends only on (next_index, off_tz_count, per-engineer remaining
        shift counts and recent slot index within the min_slot_gap cooldown horizon).
        """
        payload: RosterPayload = state.payload
        counts, last_slot = self._engineer_stats(payload)
        if payload.next_index >= len(self.scenario.shifts):
            eng_sig = tuple((e.engineer_id, counts[e.engineer_id], None) for e in self.scenario.engineers)
            return (payload.next_index, payload.off_tz_count, eng_sig)
        next_slot = self.scenario.shifts[payload.next_index].slot_index
        eng_sig = tuple(
            (
                e.engineer_id,
                counts[e.engineer_id],
                last_slot[e.engineer_id]
                if (
                    last_slot[e.engineer_id] is not None
                    and next_slot - last_slot[e.engineer_id] < self.scenario.min_slot_gap
                )
                else None,
            )
            for e in self.scenario.engineers
        )
        return (payload.next_index, payload.off_tz_count, eng_sig)

    def format_state(self, state: ThoughtState) -> str:
        payload: RosterPayload = state.payload
        assigned = ", ".join(f"{sid}={eid}" for sid, eid in payload.assignments) or "(none)"
        rem = [s.shift_id for s in self.scenario.shifts[payload.next_index :]]
        return (
            f"Scenario: {self.scenario.name} | Off-TZ: {payload.off_tz_count} | "
            f"Assigned: [{assigned}] | Remaining: [{', '.join(rem)}]"
        )

    def _is_eligible(
        self,
        eng: EngineerSpec,
        shift: ShiftSpec,
        counts: Mapping[str, int],
        last_slot: Mapping[str, int | None],
        off_tz_count: int,
        *,
        enforce_off_tz: bool = True,
    ) -> bool:
        if counts[eng.engineer_id] >= eng.max_shifts:
            return False
        if shift.shift_id in self._eng_unavail[eng.engineer_id]:
            return False
        if not set(shift.required_skills).issubset(self._eng_skills[eng.engineer_id]):
            return False
        prev = last_slot[eng.engineer_id]
        if prev is not None and (shift.slot_index - prev) < self.scenario.min_slot_gap:
            return False
        if enforce_off_tz and self.scenario.max_off_tz_assignments is not None:
            inc = 0 if shift.timezone in self._eng_pref_tz[eng.engineer_id] else 1
            if off_tz_count + inc > self.scenario.max_off_tz_assignments:
                return False
        return True

    def _assign_shift(
        self, state: ThoughtState, shift: ShiftSpec, eng: EngineerSpec
    ) -> ThoughtState:
        payload: RosterPayload = state.payload
        is_off_tz = shift.timezone not in self._eng_pref_tz[eng.engineer_id]
        next_payload = RosterPayload(
            assignments=(*payload.assignments, (shift.shift_id, eng.engineer_id)),
            next_index=payload.next_index + 1,
            off_tz_count=payload.off_tz_count + (1 if is_off_tz else 0),
        )
        tz_tag = "in-tz" if not is_off_tz else "off-tz"
        thought = f"{shift.shift_id}: {eng.engineer_id} ({tz_tag}, slot={shift.slot_index})"
        return state.extend(thought=thought, next_payload=next_payload)

    def propose_thoughts(self, state: ThoughtState) -> list[ThoughtState]:
        """Propose eligible engineers ordered by natural fair-greedy timezone preference."""
        payload: RosterPayload = state.payload
        if payload.next_index >= len(self.scenario.shifts):
            return []
        shift = self.scenario.shifts[payload.next_index]
        counts, last_slot = self._engineer_stats(payload)
        eligible = [
            eng
            for eng in self.scenario.engineers
            if self._is_eligible(eng, shift, counts, last_slot, payload.off_tz_count)
        ]
        # Natural fair-greedy ordering: preferred timezone first, lightest load, alphabetical ID.
        eligible.sort(
            key=lambda e: (
                0 if shift.timezone in self._eng_pref_tz[e.engineer_id] else 1,
                counts[e.engineer_id],
                e.engineer_id,
            )
        )
        return [self._assign_shift(state, shift, eng) for eng in eligible]

    def direct_io_attempt(self, state: ThoughtState) -> ThoughtState | None:
        """Single-pass roster-order first-fit assignment without lookahead."""
        current = state
        for _ in range(self.max_steps):
            payload: RosterPayload = current.payload
            if payload.next_index >= len(self.scenario.shifts):
                break
            shift = self.scenario.shifts[payload.next_index]
            counts, last_slot = self._engineer_stats(payload)
            chosen: EngineerSpec | None = None
            for eng in self.scenario.engineers:
                if self._is_eligible(eng, shift, counts, last_slot, payload.off_tz_count):
                    chosen = eng
                    break
            if chosen is None:
                return current
            current = self._assign_shift(current, shift, chosen)
        return current

    def apply_thought(self, state: ThoughtState, thought: str) -> ThoughtState | None:
        payload: RosterPayload = state.payload
        if payload.next_index >= len(self.scenario.shifts):
            return None
        shift = self.scenario.shifts[payload.next_index]
        raw = thought.strip()
        if not raw:
            return None
        eid: str | None = None
        # Check exact raw text before stripping optional formatted (in-tz)/(off-tz) annotation suffix.
        for candidate_text in (raw, self._TRAILING_TAG_RE.sub("", raw).strip()):
            if candidate_text.startswith(shift.shift_id):
                rest = candidate_text[len(shift.shift_id) :].strip()
                for sep in ("->", ":", "="):
                    if rest.startswith(sep):
                        cand_eid = rest[len(sep) :].strip()
                        if cand_eid in self._eng_map:
                            eid = cand_eid
                            break
            if eid is not None:
                break
        if eid is None:
            return None
        counts, last_slot = self._engineer_stats(payload)
        eng = self._eng_map[eid]
        if not self._is_eligible(eng, shift, counts, last_slot, payload.off_tz_count):
            return None
        return self._assign_shift(state, shift, eng)

    def _lookahead_audit(self, payload: RosterPayload) -> tuple[str | None, dict[str, float]]:
        """Admissible per-shift, off-TZ, and interval-packing Hall-capacity lookahead."""
        if (
            self.scenario.max_off_tz_assignments is not None
            and payload.off_tz_count > self.scenario.max_off_tz_assignments
        ):
            return ("off-timezone assignment limit exceeded", {})

        counts, last_slot = self._engineer_stats(payload)
        remaining = self.scenario.shifts[payload.next_index :]
        if not remaining:
            loads = list(counts.values())
            return (
                None,
                {
                    "min_shift_options": 1.0,
                    "min_skill_surplus": 1.0,
                    "load_spread": float(max(loads) - min(loads)) if loads else 0.0,
                    "off_tz_slack": float(
                        (self.scenario.max_off_tz_assignments - payload.off_tz_count)
                        if self.scenario.max_off_tz_assignments is not None
                        else 5
                    ),
                    "specialist_waste": 0.0,
                },
            )

        # 1. Per-shift candidate survival and forced off-timezone lower bound.
        min_options = len(self.scenario.engineers)
        forced_off_tz = 0
        for shift in remaining:
            cands = [
                eng
                for eng in self.scenario.engineers
                if self._is_eligible(
                    eng, shift, counts, last_slot, payload.off_tz_count, enforce_off_tz=True
                )
            ]
            if not cands:
                return (f"0 eligible engineers remain for future shift {shift.shift_id}", {})
            if len(cands) < min_options:
                min_options = len(cands)
            if not any(shift.timezone in self._eng_pref_tz[e.engineer_id] for e in cands):
                forced_off_tz += 1

        if (
            self.scenario.max_off_tz_assignments is not None
            and payload.off_tz_count + forced_off_tz > self.scenario.max_off_tz_assignments
        ):
            return (
                f"forced future off-TZ shifts ({forced_off_tz}) exceed remaining off-TZ budget",
                {},
            )

        # 2. Exact interval-packing Hall-capacity check across:
        #    (a) all remaining shifts,
        #    (b) each individual required skill,
        #    (c) each exact required-skill signature present in remaining shifts.
        def subset_supply(sub_shifts: Sequence[ShiftSpec]) -> int:
            total = 0
            for eng in self.scenario.engineers:
                rem_cap = eng.max_shifts - counts[eng.engineer_id]
                if rem_cap <= 0:
                    continue
                prev = last_slot[eng.engineer_id]
                elig_slots = [
                    s.slot_index
                    for s in sub_shifts
                    if s.shift_id not in self._eng_unavail[eng.engineer_id]
                    and set(s.required_skills).issubset(self._eng_skills[eng.engineer_id])
                    and (prev is None or s.slot_index - prev >= self.scenario.min_slot_gap)
                ]
                total += _max_interval_pack(elig_slots, self.scenario.min_slot_gap, rem_cap)
            return total

        total_sup = subset_supply(remaining)
        if total_sup < len(remaining):
            return (
                f"total remaining interval-packed shift capacity {total_sup} < {len(remaining)}",
                {},
            )

        min_skill_surplus = float(total_sup - len(remaining))
        for sk in self._all_skills:
            sk_shifts = [s for s in remaining if sk in s.required_skills]
            if not sk_shifts:
                continue
            sup = subset_supply(sk_shifts)
            surplus = sup - len(sk_shifts)
            if surplus < 0:
                return (
                    f"skill '{sk}' interval-packed supply {sup} < remaining demand {len(sk_shifts)}",
                    {},
                )
            if float(surplus) < min_skill_surplus:
                min_skill_surplus = float(surplus)

        sig_groups: dict[tuple[str, ...], list[ShiftSpec]] = {}
        for s in remaining:
            sig_groups.setdefault(s.required_skills, []).append(s)
        for sig in sorted(sig_groups):
            grp = sig_groups[sig]
            sup = subset_supply(grp)
            surplus = sup - len(grp)
            if surplus < 0:
                return (
                    f"skill-set {list(sig)} supply {sup} < remaining demand {len(grp)}",
                    {},
                )
            if float(surplus) < min_skill_surplus:
                min_skill_surplus = float(surplus)

        # Heuristic signals for ranking feasible rosters.
        specialist_waste = 0
        for sid, eid in payload.assignments:
            sh = self._shift_map[sid]
            eng_sk = self._eng_skills[eid]
            # Count generalist shifts given to scarce-skill specialists when scarce skills were unused.
            if not (set(sh.required_skills) & self._scarce_skills) and (
                eng_sk & self._scarce_skills
            ):
                specialist_waste += 1

        loads = list(counts.values())
        off_tz_slack = (
            float(self.scenario.max_off_tz_assignments - payload.off_tz_count - forced_off_tz)
            if self.scenario.max_off_tz_assignments is not None
            else 5.0
        )

        return (
            None,
            {
                "min_shift_options": float(min_options),
                "min_skill_surplus": min_skill_surplus,
                "load_spread": float(max(loads) - min(loads)) if loads else 0.0,
                "off_tz_slack": off_tz_slack,
                "specialist_waste": float(specialist_waste),
            },
        )

    def judge_state(self, state: ThoughtState, eval_idx: int = 0) -> tuple[str, str]:
        """Independent lookahead rating (`sure` / `maybe` / `impossible`)."""
        if self.is_goal(state):
            return ("sure", "complete verified fatigue-safe and skill-compliant roster")

        payload: RosterPayload = state.payload
        dead_reason, signals = self._lookahead_audit(payload)
        if dead_reason is not None:
            return ("impossible", dead_reason)

        # At depth N-1, verify at least one legal completion satisfies is_goal before rating 'sure'.
        if payload.next_index == len(self.scenario.shifts) - 1:
            if any(self.is_goal(child) for child in self.propose_thoughts(state)):
                return ("sure", "final shift has verified goal-compliant engineer")
            return ("impossible", "final shift cannot satisfy all roster constraints")

        criterion = eval_idx % 4
        if criterion == 0:
            return ("maybe", "passes Hall skill-capacity, cooldown, and off-TZ lookahead")

        if criterion == 1:
            if signals["min_skill_surplus"] >= 1.0:
                return ("maybe", "maintains >=1 specialist capacity surplus across all skills")
            return ("impossible", "zero remaining slack for at least one required skill")

        if criterion == 2:
            if signals["specialist_waste"] == 0.0:
                return ("maybe", "preserves scarce specialists for specialist shifts")
            return ("impossible", "assigns scarce specialist to non-specialist shift")

        # criterion == 3: healthy off-timezone slack and balanced load spread.
        if signals["off_tz_slack"] >= 1.0 and signals["load_spread"] <= 2.0:
            return ("maybe", "healthy timezone alignment slack and fair load spread")
        return ("impossible", "tight off-timezone slack or uneven shift load")

    def comparative_vote(
        self, states: Sequence[ThoughtState], round_idx: int
    ) -> dict[int, float]:
        """Comparative frontier voting across feasible partial rosters."""
        ballot: dict[int, float] = {}
        scored: list[tuple[int, float, float, float, tuple[tuple[str, str], ...]]] = []

        for idx, st in enumerate(states):
            payload: RosterPayload = st.payload
            if self.is_goal(st):
                scored.append((idx, 100.0, 1e9, 1e9, payload.assignments))
                continue
            dead_reason, signals = self._lookahead_audit(payload)
            if dead_reason is not None:
                continue
            if payload.next_index == len(self.scenario.shifts) - 1:
                if not any(self.is_goal(child) for child in self.propose_thoughts(st)):
                    continue

            focus = round_idx % 3
            if focus == 0:
                score = (
                    10.0
                    + 3.0 * signals["min_skill_surplus"]
                    - 1.5 * signals["specialist_waste"]
                )
            elif focus == 1:
                score = (
                    10.0
                    + 2.0 * signals["min_shift_options"]
                    + 1.5 * signals["off_tz_slack"]
                )
            else:
                score = (
                    10.0
                    + 2.0 * signals["min_skill_surplus"]
                    - 1.0 * signals["load_spread"]
                    + 1.0 * signals["off_tz_slack"]
                )
            scored.append(
                (
                    idx,
                    score,
                    signals["min_skill_surplus"],
                    signals["off_tz_slack"],
                    payload.assignments,
                )
            )

        if not scored:
            return ballot
        scored.sort(
            key=lambda item: (-round(item[1], 9), -item[2], -item[3], item[4], item[0])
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

    def build_vote_evaluator(self, num_votes: int = 5) -> VoteEvaluator:
        return VoteEvaluator(voter=self.comparative_vote, num_votes=num_votes)


def build_default_roster_scenarios() -> tuple[RosterScenario, ...]:
    """Return 3 realistic follow-the-sun on-call rostering scenarios.

    Scenarios are designed so timezone-first fair-greedy assignment fails
    regardless of engineer ID alphabetical ordering (generalists prefer
    complementary zones on early generalist slots), while interval-packing
    Hall-capacity lookahead and DFS backtracking resolve coupled specialist
    windows cleanly.
    """
    # Scenario 1 (8 shifts): two consecutive critical DB windows (slots 2 & 3)
    # under min_slot_gap=3 trigger interval-packing Hall-capacity pruning when
    # a DB specialist is burned on slot 1 (both slots 2 & 3 still have >= 1
    # individual candidate, yet packed DB supply drops to 1 < 2).
    weekly_platform = RosterScenario(
        name="weekly_platform_oncall",
        min_slot_gap=3,
        max_off_tz_assignments=3,
        engineers=(
            EngineerSpec("devon", ("core",), max_shifts=2, preferred_timezones=("apac",)),
            EngineerSpec("elena", ("core",), max_shifts=2, preferred_timezones=("amer",)),
            EngineerSpec(
                "zara",
                ("core", "db", "sec"),
                max_shifts=2,
                preferred_timezones=("emea",),
            ),
            EngineerSpec(
                "yusuf",
                ("core", "db"),
                max_shifts=2,
                preferred_timezones=("amer",),
                unavailable_shifts=("S5-EMEA",),
            ),
            EngineerSpec(
                "wren",
                ("core", "sec"),
                max_shifts=2,
                preferred_timezones=("apac", "amer"),
                unavailable_shifts=("S6-APAC",),
            ),
        ),
        shifts=(
            ShiftSpec("S0-AMER", 0, "amer", ("core",), "standard"),
            ShiftSpec("S1-EMEA", 1, "emea", ("core",), "standard"),
            ShiftSpec("S2-DB-CRIT", 2, "amer", ("core", "db"), "critical"),
            ShiftSpec("S3-DB-CRIT", 3, "emea", ("core", "db"), "critical"),
            ShiftSpec("S4-SEC-CRIT", 4, "apac", ("core", "sec"), "critical"),
            ShiftSpec("S5-EMEA", 5, "emea", ("core", "db"), "critical"),
            ShiftSpec("S6-APAC", 6, "apac", ("core",), "standard"),
            ShiftSpec("S7-AMER", 7, "amer", ("core", "sec"), "critical"),
        ),
    )

    # Scenario 2 (10 shifts): timezone-first fair-greedy assigns specialists on
    # L0-EMEA because generalists prefer complementary zones; back-to-back
    # DB windows (L5 & L6) trigger Hall interval-packing pruning.
    peak_launch = RosterScenario(
        name="peak_launch_coverage",
        min_slot_gap=2,
        max_off_tz_assignments=3,
        engineers=(
            EngineerSpec("evan", ("core",), max_shifts=2, preferred_timezones=("apac",)),
            EngineerSpec("fiona", ("core",), max_shifts=2, preferred_timezones=("amer",)),
            EngineerSpec(
                "vikram",
                ("core", "db", "net"),
                max_shifts=2,
                preferred_timezones=("amer",),
                unavailable_shifts=("L7-EMEA",),
            ),
            EngineerSpec(
                "tessa",
                ("core", "sec", "net"),
                max_shifts=2,
                preferred_timezones=("emea",),
                unavailable_shifts=("L6-APAC",),
            ),
            EngineerSpec(
                "soren",
                ("core", "db"),
                max_shifts=2,
                preferred_timezones=("apac",),
                unavailable_shifts=("L2-AMER",),
            ),
            EngineerSpec(
                "riley",
                ("core", "sec"),
                max_shifts=2,
                preferred_timezones=("apac", "amer"),
                unavailable_shifts=("L0-EMEA",),
            ),
        ),
        shifts=(
            ShiftSpec("L0-EMEA", 0, "emea", ("core",), "standard"),
            ShiftSpec("L1-NET-CRIT", 1, "emea", ("core", "net"), "critical"),
            ShiftSpec("L2-AMER", 2, "amer", ("core", "db"), "critical"),
            ShiftSpec("L3-APAC", 3, "apac", ("core",), "standard"),
            ShiftSpec("L4-EMEA", 4, "emea", ("core", "sec"), "critical"),
            ShiftSpec("L5-DB-CRIT", 5, "amer", ("core", "db"), "critical"),
            ShiftSpec("L6-APAC", 6, "apac", ("core", "db"), "critical"),
            ShiftSpec("L7-EMEA", 7, "emea", ("core", "net"), "critical"),
            ShiftSpec("L8-AMER", 8, "amer", ("core", "sec"), "critical"),
            ShiftSpec("L9-APAC", 9, "apac", ("core",), "standard"),
        ),
    )

    # Scenario 3 (12 shifts): cross-trained (db,net)/(db,sec)/(sec,net) triangle
    # in slots 3..6 under min_slot_gap=3 passes single-skill Hall checks at depth 4
    # when a tempting branch takes slot 3, forcing genuine ToT-DFS subtree
    # backtracking and failing greedy regardless of engineer ID order.
    follow_the_sun = RosterScenario(
        name="follow_the_sun_global",
        min_slot_gap=3,
        max_off_tz_assignments=4,
        engineers=(
            EngineerSpec("farah", ("core",), max_shifts=2, preferred_timezones=("emea",)),
            EngineerSpec("gavin", ("core",), max_shifts=2, preferred_timezones=("amer",)),
            EngineerSpec(
                "quinn",
                ("core", "db", "net"),
                max_shifts=2,
                preferred_timezones=("amer",),
                unavailable_shifts=("G8-EMEA",),
            ),
            EngineerSpec(
                "nadia",
                ("core", "db", "sec"),
                max_shifts=2,
                preferred_timezones=("emea",),
                unavailable_shifts=("G9-APAC",),
            ),
            EngineerSpec(
                "mateo",
                ("core", "sec", "net"),
                max_shifts=2,
                preferred_timezones=("apac",),
                unavailable_shifts=("G6-SEC",),
            ),
            EngineerSpec(
                "lin",
                ("core", "db"),
                max_shifts=2,
                preferred_timezones=("amer",),
                unavailable_shifts=("G0-APAC", "G4-DB", "G5-NET"),
            ),
            EngineerSpec(
                "kofi",
                ("core", "sec"),
                max_shifts=2,
                preferred_timezones=("amer",),
                unavailable_shifts=("G3-DB", "G4-DB", "G5-NET", "G6-SEC"),
            ),
        ),
        shifts=(
            ShiftSpec("G0-APAC", 0, "apac", ("core",), "standard"),
            ShiftSpec("G1-EMEA", 1, "emea", ("core",), "standard"),
            ShiftSpec("G2-AMER", 2, "amer", ("core",), "standard"),
            ShiftSpec("G3-DB", 3, "amer", ("core", "db"), "critical"),
            ShiftSpec("G4-DB", 4, "emea", ("core", "db"), "critical"),
            ShiftSpec("G5-NET", 5, "apac", ("core", "net"), "critical"),
            ShiftSpec("G6-SEC", 6, "emea", ("core", "sec"), "critical"),
            ShiftSpec("G7-AMER-DB", 7, "amer", ("core", "db"), "critical"),
            ShiftSpec("G8-EMEA", 8, "emea", ("core", "net"), "critical"),
            ShiftSpec("G9-APAC", 9, "apac", ("core",), "standard"),
            ShiftSpec("G10-AMER", 10, "amer", ("core", "db"), "critical"),
            ShiftSpec("G11-AMER", 11, "amer", ("core", "sec"), "critical"),
        ),
    )
    return (weekly_platform, peak_launch, follow_the_sun)


def _summarize_roster_run(scenario: RosterScenario, res: SearchResult) -> dict[str, Any]:
    assignments: dict[str, str] = {}
    verified = False
    verification: dict[str, Any] = {
        "valid": False,
        "shifts_covered": 0,
        "in_tz_count": 0,
        "off_tz_count": 0,
        "tz_match_rate": 0.0,
        "load_spread": 0,
        "min_observed_gap": 0,
        "violations": ["no solution found"],
    }
    if res.solved and res.goal_state is not None:
        assignments = res.goal_state.payload.assignment_dict()
        verified, verification = verify_roster_plan(scenario, assignments)
    return {
        "algorithm": res.algorithm,
        "solved": bool(res.solved),
        "verified": bool(verified),
        "assignments": assignments,
        "tz_match_rate": float(verification["tz_match_rate"]),
        "off_tz_count": int(verification["off_tz_count"]),
        "load_spread": int(verification["load_spread"]),
        "min_observed_gap": int(verification["min_observed_gap"]),
        "expanded_nodes": int(res.expanded_nodes),
        "generated_nodes": int(res.generated_nodes),
        "evaluated_nodes": int(res.evaluated_nodes),
        "pruned_count": int(res.pruned_count),
        "backtrack_count": int(res.backtrack_count),
    }


def plan_single_roster(
    scenario: RosterScenario | Mapping[str, Any],
    *,
    beam_width: int = 6,
    prune_threshold: float = 0.5,
    max_steps: int = 160,
    seed: int = 42,
) -> dict[str, Any]:
    """Solve one on-call rostering scenario across Greedy IO/CoT, ToT-BFS, and ToT-DFS."""
    beam_width = require_int(beam_width, "beam_width", min_value=1)
    prune_threshold = require_finite_float(prune_threshold, "prune_threshold", min_value=0.0)
    max_steps = require_int(max_steps, "max_steps", min_value=1)
    seed = require_int(seed, "seed")

    norm = normalize_roster_scenario(scenario)
    task = OnCallRosterTask(norm)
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
    bfs_sample_res = ToTBFSController(
        beam_width=beam_width, prune_threshold=prune_threshold
    ).search(task, sampler, val_ev)
    dfs_val_res = ToTDFSController(
        prune_threshold=prune_threshold, max_steps=max_steps
    ).search(task, proposer, val_ev)

    return deep_snapshot(
        {
            "scenario": norm.name,
            "engineer_count": len(norm.engineers),
            "shift_count": len(norm.shifts),
            "min_slot_gap": norm.min_slot_gap,
            "controllers": {
                "greedy_io": _summarize_roster_run(norm, io_res),
                "greedy_cot": _summarize_roster_run(norm, cot_res),
                "tot_bfs_value": _summarize_roster_run(norm, bfs_val_res),
                "tot_bfs_vote": _summarize_roster_run(norm, bfs_vote_res),
                "tot_bfs_sample": _summarize_roster_run(norm, bfs_sample_res),
                "tot_dfs_value": _summarize_roster_run(norm, dfs_val_res),
            },
        }
    )


def run_use_case(
    scenarios: Sequence[RosterScenario | Mapping[str, Any]] | None = None,
    *,
    beam_width: int = 6,
    prune_threshold: float = 0.5,
    max_steps: int = 160,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the global on-call rostering portfolio and return structured metrics."""
    beam_width = require_int(beam_width, "beam_width", min_value=1)
    prune_threshold = require_finite_float(prune_threshold, "prune_threshold", min_value=0.0)
    max_steps = require_int(max_steps, "max_steps", min_value=1)
    seed = require_int(seed, "seed")

    if scenarios is None:
        scenario_list: list[RosterScenario | Mapping[str, Any]] = list(
            build_default_roster_scenarios()
        )
    else:
        scenario_list = materialize_iterable(scenarios, "scenarios", allow_empty=False)

    normalized = [normalize_roster_scenario(item) for item in scenario_list]
    seen_names: set[str] = set()
    for sc in normalized:
        if sc.name in seen_names:
            raise ValueError(f"Duplicate scenario name {sc.name!r}")
        seen_names.add(sc.name)

    reports = [
        plan_single_roster(
            sc,
            beam_width=beam_width,
            prune_threshold=prune_threshold,
            max_steps=max_steps,
            seed=seed + idx,
        )
        for idx, sc in enumerate(normalized)
    ]

    total = len(reports)
    avg_tz_match = round(
        sum(r["controllers"]["tot_dfs_value"]["tz_match_rate"] for r in reports) / total,
        4,
    )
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
        "tot_bfs_sample_solved": sum(
            1 for r in reports if r["controllers"]["tot_bfs_sample"]["solved"]
        ),
        "tot_dfs_value_solved": sum(
            1 for r in reports if r["controllers"]["tot_dfs_value"]["solved"]
        ),
        "tot_dfs_value_verified": sum(
            1 for r in reports if r["controllers"]["tot_dfs_value"]["verified"]
        ),
        "tot_dfs_total_pruned": sum(
            r["controllers"]["tot_dfs_value"]["pruned_count"] for r in reports
        ),
        "tot_dfs_total_backtracks": sum(
            r["controllers"]["tot_dfs_value"]["backtrack_count"] for r in reports
        ),
        "tot_dfs_mean_tz_match_rate": avg_tz_match,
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
