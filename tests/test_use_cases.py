"""Comprehensive unit tests for practical Tree-of-Thoughts use cases and benchmarks."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tracemalloc
import unittest

from benchmarks.bench_use_cases import _measure_peak_memory_kb, run_benchmarks
from thought_tree.search import (
    GreedySinglePathController,
    ToTBFSController,
    ToTDFSController,
)
from use_cases import USE_CASE_REGISTRY, run_all_use_cases
from use_cases._validation import deep_snapshot
from use_cases.cloud_failover_packer import (
    USE_CASE_SLUG as CLOUD_SLUG,
    FailoverPlacementTask,
    PlacementScenario,
    RegionSpec,
    WorkloadSpec,
    _can_evacuate_region,
    _compute_region_usage,
    build_default_placement_scenarios,
    plan_single_placement,
    run_use_case as run_cloud_use_case,
    verify_placement_plan,
)
from use_cases.oncall_roster_scheduler import (
    USE_CASE_SLUG as ROSTER_SLUG,
    EngineerSpec,
    OnCallRosterTask,
    RosterScenario,
    ShiftSpec,
    _max_interval_pack,
    build_default_roster_scenarios,
    plan_single_roster,
    run_use_case as run_roster_use_case,
    verify_roster_plan,
)
from use_cases.release_rollout_planner import (
    USE_CASE_SLUG as ROLLOUT_SLUG,
    RolloutPlanTask,
    RolloutScenario,
    RolloutStep,
    build_default_rollout_scenarios,
    plan_single_rollout,
    run_use_case as run_rollout_use_case,
    verify_rollout_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _clean_offline_env(hash_seed: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "PYTHONWARNINGS",
    ):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = hash_seed
    return env


def _independent_check_rollout(scenario: RolloutScenario, plan: list[str]) -> None:
    """Test-side independent replay of a rollout plan without trusting verify_rollout_plan."""
    step_map = {s.step_id: s for s in scenario.steps}
    assert len(plan) == len(scenario.steps), f"Expected {len(scenario.steps)} steps, got {len(plan)}"
    assert set(plan) == set(step_map), "Plan must cover every step exactly once"
    completed: set[str] = set()
    elapsed = 0
    risk = 0
    prev: str | None = None
    for sid in plan:
        step = step_map[sid]
        for dep in step.depends_on:
            assert dep in completed, f"Dependency {dep} missing before {sid}"
        for locked in step.forbids_after:
            assert locked not in completed, f"Lock {locked} violated before {sid}"
        if prev is not None:
            assert prev not in step.cooldown_peers, f"Cooldown violated: {prev} -> {sid}"
        elapsed += step.duration_min
        risk += step.risk_points
        if step.deadline_min is not None:
            assert elapsed <= step.deadline_min, f"Deadline missed on {sid}: {elapsed} > {step.deadline_min}"
        completed.add(sid)
        prev = sid
    assert elapsed <= scenario.max_window_min
    assert risk <= scenario.max_risk_budget


def _independent_evacuate_exact(
    failed_rid: str,
    displaced: list[WorkloadSpec],
    spare: dict[str, tuple[int, int, int]],
) -> bool:
    """Independent test-side simultaneous eligible-region 3D bin-packing evacuation oracle."""
    if not displaced:
        return True
    rem = {rid: list(cap) for rid, cap in spare.items() if rid != failed_rid}
    if not rem:
        return False

    def solve(idx: int) -> bool:
        if idx == len(displaced):
            return True
        w = displaced[idx]
        for rid in w.eligible_regions:
            if rid == failed_rid or rid not in rem:
                continue
            cap = rem[rid]
            if cap[0] >= w.cpu and cap[1] >= w.ram_gb and cap[2] >= w.gpu:
                cap[0] -= w.cpu
                cap[1] -= w.ram_gb
                cap[2] -= w.gpu
                if solve(idx + 1):
                    return True
                cap[0] += w.cpu
                cap[1] += w.ram_gb
                cap[2] += w.gpu
        return False

    return solve(0)


def _independent_check_placement(scenario: PlacementScenario, asgn: dict[str, str]) -> None:
    """Test-side independent verification of cloud placement + simultaneous N+1 failover."""
    reg_map = {r.region_id: r for r in scenario.regions}
    w_map = {w.workload_id: w for w in scenario.workloads}
    assert set(asgn.keys()) == set(w_map.keys())
    used = {r.region_id: [0, 0, 0] for r in scenario.regions}
    total_cost = 0.0
    for wid, rid in asgn.items():
        w = w_map[wid]
        r = reg_map[rid]
        assert rid in w.eligible_regions
        for peer in w.anti_affinity:
            assert asgn[peer] != rid
        used[rid][0] += w.cpu
        used[rid][1] += w.ram_gb
        used[rid][2] += w.gpu
        total_cost += w.base_monthly_cost * r.cost_multiplier
    spare = {}
    for r in scenario.regions:
        u = used[r.region_id]
        assert u[0] <= r.cpu_capacity and u[1] <= r.ram_gb_capacity and u[2] <= r.gpu_capacity
        spare[r.region_id] = (
            r.cpu_capacity - u[0],
            r.ram_gb_capacity - u[1],
            r.gpu_capacity - u[2],
        )
    if scenario.max_monthly_budget is not None:
        assert total_cost <= scenario.max_monthly_budget + 1e-9
    if scenario.require_n_plus_1:
        for r in scenario.regions:
            displaced = [
                w for w in scenario.workloads if w.critical and asgn[w.workload_id] == r.region_id
            ]
            assert _independent_evacuate_exact(r.region_id, displaced, spare), (
                f"Simultaneous N+1 evacuation failed when region {r.region_id} goes offline"
            )


def _independent_check_roster(scenario: RosterScenario, asgn: dict[str, str]) -> None:
    """Test-side independent verification of on-call roster invariants."""
    eng_map = {e.engineer_id: e for e in scenario.engineers}
    assert set(asgn.keys()) == {s.shift_id for s in scenario.shifts}
    eng_slots: dict[str, list[int]] = {e.engineer_id: [] for e in scenario.engineers}
    off_tz = 0
    for sh in scenario.shifts:
        eid = asgn[sh.shift_id]
        eng = eng_map[eid]
        assert set(sh.required_skills).issubset(set(eng.skills))
        assert sh.shift_id not in eng.unavailable_shifts
        if sh.timezone not in eng.preferred_timezones:
            off_tz += 1
        eng_slots[eid].append(sh.slot_index)
    for eng in scenario.engineers:
        slots = sorted(eng_slots[eng.engineer_id])
        assert len(slots) <= eng.max_shifts
        for a, b in zip(slots, slots[1:]):
            assert b - a >= scenario.min_slot_gap
    if scenario.max_off_tz_assignments is not None:
        assert off_tz <= scenario.max_off_tz_assignments


class TestReleaseRolloutPlanner(unittest.TestCase):
    """End-to-end, invariant, pruning/backtracking, and validation tests for Use Case 1."""

    def test_default_portfolio_greedy_fails_and_tot_solves_and_verifies(self) -> None:
        out = run_rollout_use_case(seed=42)
        self.assertEqual(out["slug"], ROLLOUT_SLUG)
        metrics = out["metrics"]
        self.assertEqual(metrics["scenarios_total"], 3)
        self.assertEqual(metrics["greedy_io_solved"], 0)
        self.assertEqual(metrics["greedy_cot_solved"], 0)
        self.assertEqual(metrics["tot_bfs_solved"], 3)
        self.assertEqual(metrics["tot_bfs_verified"], 3)
        self.assertEqual(metrics["tot_bfs_vote_solved"], 3)
        self.assertEqual(metrics["tot_dfs_solved"], 3)
        self.assertEqual(metrics["tot_dfs_verified"], 3)
        self.assertEqual(metrics["tot_bfs_sample_solved"], 3)
        self.assertGreater(metrics["tot_dfs_total_pruned"], 0)
        self.assertGreater(metrics["tot_dfs_total_backtracks"], 0)
        self.assertLess(metrics["tot_dfs_total_expanded"], metrics["tot_bfs_total_expanded"])

        scenarios = {sc.name: sc for sc in build_default_rollout_scenarios()}
        for rep in out["result"]["scenarios"]:
            sc = scenarios[rep["scenario"]]
            self.assertFalse(rep["controllers"]["greedy_io"]["solved"])
            self.assertFalse(rep["controllers"]["greedy_cot"]["solved"])
            for key in ("tot_bfs", "tot_bfs_vote", "tot_dfs", "tot_bfs_sample"):
                ctrl = rep["controllers"][key]
                self.assertTrue(ctrl["solved"], f"{key} failed on {sc.name}")
                self.assertTrue(ctrl["verified"], f"{key} unverified on {sc.name}")
                _independent_check_rollout(sc, ctrl["plan"])

    def test_dfs_pruned_nodes_never_expanded_and_special_id_roundtrip(self) -> None:
        sc = build_default_rollout_scenarios()[1]  # k8s_control_plane_upgrade
        task = RolloutPlanTask(sc)
        prop = task.build_propose_generator()
        val_ev = task.build_value_evaluator()
        vote_ev = task.build_vote_evaluator()

        dfs_res = ToTDFSController(prune_threshold=0.5, max_steps=120).search(task, prop, val_ev)
        self.assertTrue(dfs_res.solved)
        self.assertGreater(dfs_res.pruned_count, 0)
        self.assertGreater(dfs_res.backtrack_count, 0)
        pruned_keys = {task.state_key(e.state) for e in dfs_res.trace if e.action == "prune"}
        expanded_keys = {task.state_key(e.state) for e in dfs_res.trace if e.action == "expand"}
        self.assertTrue(pruned_keys.isdisjoint(expanded_keys))

        bfs_vote = ToTBFSController(beam_width=5, prune_threshold=0.0001).search(task, prop, vote_ev)
        self.assertTrue(bfs_vote.solved)
        assert bfs_vote.goal_state is not None
        _independent_check_rollout(sc, list(bfs_vote.goal_state.payload.completed))

        # Special-character step_id (including embedded trace syntax) round-trips cleanly.
        special_sc = RolloutScenario(
            name="special_ids",
            max_window_min=30,
            max_risk_budget=10,
            steps=(
                RolloutStep("db/migrate@v2", "ledger-db", 5, 2),
                RolloutStep("step 2: cutover (t=1)", "payments-api", 5, 1, depends_on=("db/migrate@v2",)),
            ),
        )
        t_sp = RolloutPlanTask(special_sc)
        s0 = t_sp.initial_state()
        c1 = t_sp.propose_thoughts(s0)[0]
        rt1 = t_sp.apply_thought(s0, c1.thoughts[-1])
        self.assertIsNotNone(rt1)
        assert rt1 is not None
        self.assertEqual(rt1.payload, c1.payload)
        # Raw unformatted step_id containing trace syntax must also apply cleanly.
        rt2_raw = t_sp.apply_thought(rt1, "step 2: cutover (t=1)")
        self.assertIsNotNone(rt2_raw)
        assert rt2_raw is not None
        self.assertTrue(t_sp.is_goal(rt2_raw))

        # 10x duration scale invariance on k8s_control_plane_upgrade at tight beam_width=2.
        scaled_k8s = RolloutScenario(
            name="k8s_10x",
            max_window_min=sc.max_window_min * 10,
            max_risk_budget=sc.max_risk_budget,
            steps=tuple(
                RolloutStep(
                    s.step_id,
                    s.service,
                    s.duration_min * 10,
                    s.risk_points,
                    s.depends_on,
                    s.deadline_min * 10 if s.deadline_min is not None else None,
                    s.forbids_after,
                    s.cooldown_peers,
                )
                for s in sc.steps
            ),
        )
        rep_1x = plan_single_rollout(sc, beam_width=2, seed=42)
        rep_10x = plan_single_rollout(scaled_k8s, beam_width=2, seed=42)
        self.assertTrue(rep_1x["controllers"]["tot_bfs"]["solved"])
        self.assertTrue(rep_10x["controllers"]["tot_bfs"]["solved"])
        self.assertEqual(
            rep_10x["controllers"]["tot_dfs"]["expanded_nodes"],
            rep_1x["controllers"]["tot_dfs"]["expanded_nodes"],
        )

    def test_lookahead_and_verifier_reject_invalid_rollout_states(self) -> None:
        sc = build_default_rollout_scenarios()[0]  # payments_ledger_migration
        task = RolloutPlanTask(sc)
        root = task.initial_state()

        # Leading with slow low-risk steps violates ledger_cutover deadline=46:
        s1 = task.apply_thought(root, "metrics_agent_upgrade")
        assert s1 is not None
        s2 = task.apply_thought(s1, "cdn_header_tune")
        assert s2 is not None
        good = task.apply_thought(root, "schema_expand_v2")
        assert good is not None

        val_ev = task.build_value_evaluator()
        vote_ev = task.build_vote_evaluator()
        dead_eval = val_ev.evaluate_state(s2)
        good_eval = val_ev.evaluate_state(good)
        self.assertEqual(dead_eval.label, "impossible")
        self.assertLess(dead_eval.score, 0.5)
        self.assertGreater(good_eval.score, dead_eval.score)

        vote_scores = vote_ev.evaluate_frontier([s2, good])
        self.assertEqual(vote_scores[0].score, 0.0)
        self.assertGreater(vote_scores[1].score, vote_scores[0].score)

        # Isolated compatibility-lock lookahead check: running retire_v1_flag after api_dual_read
        # leaves other steps immediately legal (cdn_header_tune, metrics_agent_upgrade, ledger_cutover)
        # yet locks out billing_worker_v2 -> ValueEvaluator MUST return 'impossible' with lock rationale,
        # AND _can_execute_now / apply_thought / propose_thoughts MUST reject billing_worker_v2 directly.
        st_a = task.apply_thought(good, "api_dual_read")
        assert st_a is not None
        st_lock = task.apply_thought(st_a, "retire_v1_flag")
        assert st_lock is not None
        self.assertIsNone(task.apply_thought(st_lock, "billing_worker_v2"))
        self.assertNotIn("billing_worker_v2", [c.payload.last_step for c in task.propose_thoughts(st_lock)])
        self.assertIsNone(task.apply_thought(root, "api_dual_read"))
        self.assertIsNone(task.apply_thought(good, "schema_expand_v2"))
        # Direct _can_execute_now guardrails for deadline_min, max_window_min, and max_risk_budget.
        for g_name, g_step, g_win, g_risk in (
            ("deadline_guard", RolloutStep("s_dl", "svc", 10, 1, deadline_min=5), 20, 10),
            ("window_guard", RolloutStep("s_win", "svc", 15, 1), 10, 10),
            ("risk_guard", RolloutStep("s_risk", "svc", 5, 8), 20, 5),
        ):
            t_g = RolloutPlanTask(RolloutScenario(g_name, (g_step,), g_win, g_risk))
            self.assertIsNone(t_g.apply_thought(t_g.initial_state(), g_step.step_id))
            self.assertEqual(t_g.propose_thoughts(t_g.initial_state()), [])
        lock_eval = val_ev.evaluate_state(st_lock)
        self.assertEqual(lock_eval.label, "impossible")
        self.assertLess(lock_eval.score, 0.5)
        self.assertIn("compatibility lock", lock_eval.rationale)

        # Feasible-state VoteEvaluator (comparative_vote) ranking check: among two feasible states,
        # advancing the deadline-bearing step MUST strictly outrank delaying it.
        vote_sc = RolloutScenario(
            name="feasible_vote_slack_ranking",
            max_window_min=25,
            max_risk_budget=10,
            steps=(
                RolloutStep("step_dl", "svc-a", 5, 1, deadline_min=15),
                RolloutStep("step_other", "svc-b", 5, 1),
                RolloutStep("step_tail", "svc-c", 5, 1),
            ),
        )
        t_vsc = RolloutPlanTask(vote_sc)
        st_v_other = t_vsc.apply_thought(t_vsc.initial_state(), "step_other")
        st_v_dl = t_vsc.apply_thought(t_vsc.initial_state(), "step_dl")
        assert st_v_other is not None and st_v_dl is not None
        self.assertIsNone(t_vsc._lookahead_infeasibility(st_v_other.payload)[0])
        self.assertIsNone(t_vsc._lookahead_infeasibility(st_v_dl.payload)[0])
        feas_votes = t_vsc.build_vote_evaluator().evaluate_frontier([st_v_other, st_v_dl])
        self.assertGreater(feas_votes[1].score, feas_votes[0].score)

        # Isolated Check 3 spacer_dur lookahead test (4 steps so Check 4 2-step parity does NOT fire,
        # and Check 2 legal_now passes via step_spacer/step_tail; only spacer_dur=6 pushes finish to 16m > 14m).
        spacer_sc = RolloutScenario(
            name="lookahead_spacer_dur_only",
            max_window_min=30,
            max_risk_budget=10,
            steps=(
                RolloutStep("step_prev", "svc-a", 5, 1, cooldown_peers=("step_dl",)),
                RolloutStep("step_dl", "svc-b", 5, 1, deadline_min=14, cooldown_peers=("step_prev",)),
                RolloutStep("step_spacer", "svc-c", 6, 1),
                RolloutStep("step_tail", "svc-d", 6, 1),
            ),
        )
        t_sp_la = RolloutPlanTask(spacer_sc)
        st_sp_bad = t_sp_la.apply_thought(t_sp_la.initial_state(), "step_prev")
        st_sp_good = t_sp_la.apply_thought(t_sp_la.initial_state(), "step_dl")
        assert st_sp_bad is not None and st_sp_good is not None
        ev_sp_bad = t_sp_la.build_value_evaluator().evaluate_state(st_sp_bad)
        self.assertEqual(ev_sp_bad.label, "impossible")
        self.assertIn("needs 16m > deadline 14m", ev_sp_bad.rationale)
        self.assertNotEqual(t_sp_la.build_value_evaluator().evaluate_state(st_sp_good).label, "impossible")

        # Isolated Check 4 two-step cooldown parity lookahead test (no deadlines; both remaining steps legal now).
        parity_sc = RolloutScenario(
            name="lookahead_2step_cooldown_parity",
            max_window_min=40,
            max_risk_budget=10,
            steps=(
                RolloutStep("step_first", "svc-a", 5, 1),
                RolloutStep("step_x", "svc-b", 5, 1, cooldown_peers=("step_y",)),
                RolloutStep("step_y", "svc-c", 5, 1, cooldown_peers=("step_x",)),
            ),
        )
        t_par = RolloutPlanTask(parity_sc)
        st_par_bad = t_par.apply_thought(t_par.initial_state(), "step_first")
        st_par_good = t_par.apply_thought(t_par.initial_state(), "step_x")
        assert st_par_bad is not None and st_par_good is not None
        ev_par_bad = t_par.build_value_evaluator().evaluate_state(st_par_bad)
        self.assertEqual(ev_par_bad.label, "impossible")
        self.assertIn("final two steps", ev_par_bad.rationale)
        self.assertNotEqual(t_par.build_value_evaluator().evaluate_state(st_par_good).label, "impossible")

        # Verifier negative checks: missing step, dependency violation, lock violation, cooldown,
        # deadline, and global max_window_min / max_risk_budget guardrails.
        valid_plan = plan_single_rollout(sc, seed=42)["controllers"]["tot_dfs"]["plan"]
        ok_valid, info_valid = verify_rollout_plan(sc, valid_plan)
        self.assertTrue(ok_valid)

        tight_win_sc = RolloutScenario(
            name="tight_window_only",
            steps=sc.steps,
            max_window_min=info_valid["elapsed_min"] - 1,
            max_risk_budget=sc.max_risk_budget,
        )
        ok_win, info_win = verify_rollout_plan(tight_win_sc, valid_plan)
        self.assertFalse(ok_win)
        self.assertTrue(any("max_window_min" in v for v in info_win["violations"]))

        tight_risk_sc = RolloutScenario(
            name="tight_risk_only",
            steps=sc.steps,
            max_window_min=sc.max_window_min,
            max_risk_budget=info_valid["total_risk"] - 1,
        )
        ok_risk, info_risk = verify_rollout_plan(tight_risk_sc, valid_plan)
        self.assertFalse(ok_risk)
        self.assertTrue(any("max_risk_budget" in v for v in info_risk["violations"]))

        bad_missing, info_m = verify_rollout_plan(sc, ["schema_expand_v2"])
        self.assertFalse(bad_missing)
        self.assertTrue(info_m["violations"])

        # Isolated dependency violation ONLY (no cooldown, lock, or deadline violations).
        bad_dep, info_dep = verify_rollout_plan(
            sc,
            [
                "api_dual_read",
                "cdn_header_tune",
                "ledger_cutover",
                "metrics_agent_upgrade",
                "schema_expand_v2",
                "billing_worker_v2",
                "retire_v1_flag",
            ],
        )
        self.assertFalse(bad_dep)
        self.assertTrue(any("before dependencies" in v for v in info_dep["violations"]))
        self.assertFalse(any("cooldown peer" in v for v in info_dep["violations"]))

        # Isolated compatibility-lock violation ONLY (forbids_after).
        bad_lock, info_lock = verify_rollout_plan(
            sc,
            [
                "schema_expand_v2",
                "api_dual_read",
                "ledger_cutover",
                "retire_v1_flag",
                "billing_worker_v2",
                "cdn_header_tune",
                "metrics_agent_upgrade",
            ],
        )
        self.assertFalse(bad_lock)
        self.assertTrue(any("forbids_after" in v for v in info_lock["violations"]))
        self.assertFalse(any("cooldown peer" in v for v in info_lock["violations"]))

        # Isolated cooldown-peer violation ONLY (ledger_cutover immediately followed by billing_worker_v2).
        bad_cooldown, info_cd = verify_rollout_plan(
            sc,
            [
                "schema_expand_v2",
                "api_dual_read",
                "ledger_cutover",
                "billing_worker_v2",
                "retire_v1_flag",
                "cdn_header_tune",
                "metrics_agent_upgrade",
            ],
        )
        self.assertFalse(bad_cooldown)
        self.assertTrue(any("cooldown peer" in v for v in info_cd["violations"]))
        self.assertEqual(len(info_cd["violations"]), 1)

        # Isolated step deadline_min violation ONLY (no cooldown, lock, or dependency violations).
        bad_deadline, info_dl = verify_rollout_plan(
            sc,
            [
                "metrics_agent_upgrade",
                "schema_expand_v2",
                "api_dual_read",
                "ledger_cutover",
                "cdn_header_tune",
                "billing_worker_v2",
                "retire_v1_flag",
            ],
        )
        self.assertFalse(bad_deadline)
        self.assertTrue(any("deadline" in v for v in info_dl["violations"]))
        self.assertFalse(any("cooldown peer" in v for v in info_dl["violations"]))
        self.assertEqual(len(info_dl["violations"]), 1)

        # Unknown and duplicate step_id checks in verify_rollout_plan (exact length = len(sc.steps)).
        bad_unk, info_unk = verify_rollout_plan(sc, [*valid_plan[:-1], "ghost_step"])
        self.assertFalse(bad_unk)
        self.assertTrue(any("unknown step_id" in v for v in info_unk["violations"]))

        bad_dup, info_dup = verify_rollout_plan(sc, [*valid_plan[:-1], valid_plan[0]])
        self.assertFalse(bad_dup)
        self.assertTrue(any("duplicate step_id" in v for v in info_dup["violations"]))

        # RolloutPlanTask.state_key MUST retain last_step so identical completed sets with
        # different cooldown tails are never collapsed (Markov property).
        markov_sc = RolloutScenario(
            name="markov_cooldown_state_key",
            max_window_min=40,
            max_risk_budget=10,
            steps=(
                RolloutStep("step_a", "svc-a", 5, 1, cooldown_peers=()),
                RolloutStep("step_b", "svc-b", 5, 1, cooldown_peers=("step_c",)),
                RolloutStep("step_c", "svc-c", 5, 1, depends_on=("step_a", "step_b"), cooldown_peers=("step_b",)),
            ),
        )
        t_mkv = RolloutPlanTask(markov_sc)
        r0 = t_mkv.initial_state()
        s_ab = t_mkv.apply_thought(t_mkv.apply_thought(r0, "step_a"), "step_b")  # type: ignore[arg-type]
        s_ba = t_mkv.apply_thought(t_mkv.apply_thought(r0, "step_b"), "step_a")  # type: ignore[arg-type]
        assert s_ab is not None and s_ba is not None
        self.assertNotEqual(t_mkv.state_key(s_ab), t_mkv.state_key(s_ba))
        self.assertIsNone(t_mkv.apply_thought(s_ab, "step_c"))
        self.assertIsNotNone(t_mkv.apply_thought(s_ba, "step_c"))
        self.assertTrue(plan_single_rollout(markov_sc)["controllers"]["tot_bfs"]["solved"])

    def test_infeasible_and_malformed_rollout_inputs(self) -> None:
        # Cyclic dependency graph returns clean solved=False without infinite loop.
        cyclic = {
            "name": "cyclic_release",
            "max_window_min": 50,
            "max_risk_budget": 10,
            "steps": [
                {"step_id": "a", "service": "svc-a", "duration_min": 5, "risk_points": 1, "depends_on": ["b"]},
                {"step_id": "b", "service": "svc-b", "duration_min": 5, "risk_points": 1, "depends_on": ["a"]},
            ],
        }
        rep = plan_single_rollout(cyclic)
        self.assertFalse(rep["controllers"]["tot_bfs"]["solved"])
        self.assertFalse(rep["controllers"]["tot_dfs"]["solved"])

        # Generator inputs work seamlessly.
        gen_sc = {
            "name": "gen_release",
            "max_window_min": 30,
            "max_risk_budget": 10,
            "steps": (
                step
                for step in [
                    {"step_id": "s1", "service": "db", "duration_min": 5, "risk_points": 1},
                    {
                        "step_id": "s2",
                        "service": "api",
                        "duration_min": 5,
                        "risk_points": 1,
                        "depends_on": (d for d in ["s1"]),
                    },
                ]
            ),
        }
        gen_rep = plan_single_rollout(gen_sc)
        self.assertTrue(gen_rep["controllers"]["tot_dfs"]["solved"])
        self.assertEqual(gen_rep["controllers"]["tot_dfs"]["plan"], ["s1", "s2"])

        # Strict validation rejects bool-as-int, NaN/Inf, empty/whitespace, duplicates, unhashable, str-as-seq.
        with self.assertRaises(ValueError):
            run_rollout_use_case(beam_width=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_rollout_use_case(prune_threshold=float("nan"))
        with self.assertRaises(ValueError):
            run_rollout_use_case(prune_threshold=float("inf"))
        with self.assertRaises(ValueError):
            run_rollout_use_case(scenarios=[])
        with self.assertRaises(ValueError):
            run_rollout_use_case(scenarios="not_a_list")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            plan_single_rollout(
                {
                    "name": "   ",
                    "max_window_min": 20,
                    "max_risk_budget": 5,
                    "steps": [{"step_id": "a", "service": "s", "duration_min": 5, "risk_points": 1}],
                }
            )
        with self.assertRaises(ValueError):
            plan_single_rollout(
                {
                    "name": "dup_steps",
                    "max_window_min": 20,
                    "max_risk_budget": 5,
                    "steps": [
                        {"step_id": "a", "service": "s", "duration_min": 5, "risk_points": 1},
                        {"step_id": "a", "service": "s", "duration_min": 5, "risk_points": 1},
                    ],
                }
            )
        with self.assertRaises(ValueError):
            plan_single_rollout(
                {
                    "name": "unhashable_dep",
                    "max_window_min": 20,
                    "max_risk_budget": 5,
                    "steps": [
                        {
                            "step_id": "a",
                            "service": "s",
                            "duration_min": 5,
                            "risk_points": 1,
                            "depends_on": [["nested"]],
                        }
                    ],
                }
            )
        with self.assertRaises(ValueError):
            plan_single_rollout(
                {
                    "name": "bool_duration",
                    "max_window_min": 20,
                    "max_risk_budget": 5,
                    "steps": [{"step_id": "a", "service": "s", "duration_min": True, "risk_points": 1}],
                }
            )


class TestCloudFailoverPacker(unittest.TestCase):
    """End-to-end, N+1 evacuation, evaluator-axis, and validation tests for Use Case 2."""

    def test_default_portfolio_greedy_fails_and_all_tot_axes_verify(self) -> None:
        out = run_cloud_use_case(seed=42)
        self.assertEqual(out["slug"], CLOUD_SLUG)
        m = out["metrics"]
        self.assertEqual(m["scenarios_total"], 3)
        self.assertEqual(m["greedy_io_solved"], 0)
        self.assertEqual(m["greedy_cot_solved"], 0)
        self.assertEqual(m["tot_bfs_value_solved"], 3)
        self.assertEqual(m["tot_bfs_vote_solved"], 3)
        self.assertEqual(m["tot_bfs_sample_vote_solved"], 3)
        self.assertEqual(m["tot_dfs_value_solved"], 3)
        self.assertEqual(m["tot_bfs_vote_verified"], 3)
        self.assertEqual(m["tot_dfs_value_verified"], 3)
        self.assertGreater(m["tot_dfs_total_pruned"], 0)
        self.assertGreater(m["tot_dfs_total_backtracks"], 0)

        scenarios = {sc.name: sc for sc in build_default_placement_scenarios()}
        for rep in out["result"]["scenarios"]:
            sc = scenarios[rep["scenario"]]
            self.assertFalse(rep["controllers"]["greedy_io"]["solved"])
            self.assertFalse(rep["controllers"]["greedy_cot"]["solved"])
            for key in ("tot_bfs_value", "tot_bfs_vote", "tot_bfs_sample_vote", "tot_dfs_value"):
                ctrl = rep["controllers"][key]
                self.assertTrue(ctrl["solved"], f"{key} failed on {sc.name}")
                self.assertTrue(ctrl["n_plus_1_verified"], f"{key} failed N+1 on {sc.name}")
                _independent_check_placement(sc, ctrl["assignments"])

    def test_vote_evaluator_and_dfs_outperform_narrow_beam_value_bfs(self) -> None:
        # At tight beam_width=6 on 12-workload enterprise_mesh_4region, comparative
        # VoteEvaluator and backtracking ToT-DFS solve while narrow categorical Value BFS misses.
        out = run_cloud_use_case(beam_width=6, seed=42)
        m = out["metrics"]
        self.assertEqual(m["tot_bfs_vote_solved"], 3)
        self.assertEqual(m["tot_dfs_value_solved"], 3)
        self.assertLess(m["tot_bfs_value_solved"], 3)

    def test_exact_rational_compound_budget_scale_invariance_and_seed_stability(self) -> None:
        # Regression: repeating rational multiplier (2/3) with exact tight budget must NOT be
        # falsely pruned by floating-point rounding drift in _place_workload.
        sc_rat = PlacementScenario(
            name="exact_rational_budget",
            regions=(
                RegionSpec("r1", 32, 64, 0, 2.0 / 3.0),
                RegionSpec("r2", 32, 64, 0, 2.0 / 3.0),
            ),
            workloads=(
                WorkloadSpec("w1", 4, 8, 0, 1000.0, ("r1", "r2"), (), True),
                WorkloadSpec("w2", 4, 8, 0, 1000.0, ("r1", "r2"), (), True),
                WorkloadSpec("w3", 4, 8, 0, 1000.0, ("r1", "r2"), (), True),
            ),
            max_monthly_budget=2000.0,
            require_n_plus_1=True,
        )
        rep_rat = plan_single_placement(sc_rat, seed=42)
        for key in ("tot_bfs_value", "tot_bfs_vote", "tot_bfs_sample_vote", "tot_dfs_value"):
            self.assertTrue(rep_rat["controllers"][key]["solved"], f"{key} falsely pruned 2/3 exact budget")
            self.assertTrue(rep_rat["controllers"][key]["n_plus_1_verified"])

        # Regression: >6-decimal compound multiplier with exact budget.
        mult = 1.15 * 1.07 * 1.03
        sc_comp = PlacementScenario(
            name="exact_compound_budget",
            regions=(
                RegionSpec("r1", 32, 64, 0, mult),
                RegionSpec("r2", 32, 64, 0, mult),
            ),
            workloads=(
                WorkloadSpec("w1", 4, 8, 0, 123.45, ("r1", "r2"), (), True),
                WorkloadSpec("w2", 4, 8, 0, 123.45, ("r1", "r2"), (), True),
            ),
            max_monthly_budget=123.45 * mult * 2.0,
            require_n_plus_1=True,
        )
        rep_comp = plan_single_placement(sc_comp, seed=42)
        for key in ("tot_bfs_value", "tot_bfs_vote", "tot_bfs_sample_vote", "tot_dfs_value"):
            self.assertTrue(rep_comp["controllers"][key]["solved"], f"{key} falsely pruned compound budget")

        # Regression: scale-aware budget tolerance handles $90M rational exact budget AND rejects 1e-9 > 1e-10.
        sc_90m = PlacementScenario(
            name="exact_90m_rational",
            regions=(
                RegionSpec("r1", 200, 400, 0, 9.0 / 11.0),
                RegionSpec("r2", 200, 400, 0, 9.0 / 11.0),
            ),
            workloads=tuple(
                WorkloadSpec(f"w{i}", 1, 2, 0, 10_000_000.0, ("r1", "r2"), (), True)
                for i in range(11)
            ),
            max_monthly_budget=90_000_000.0,
            require_n_plus_1=True,
        )
        asgn_90m = {f"w{i}": ("r1" if i % 2 == 0 else "r2") for i in range(11)}
        ok_90m, _ = verify_placement_plan(sc_90m, asgn_90m)
        self.assertTrue(ok_90m)
        rep_90m = plan_single_placement(sc_90m, seed=42)
        self.assertTrue(rep_90m["controllers"]["tot_dfs_value"]["solved"])

        for cost_val, budget_val in (
            (1e-9, 1e-10),
            (1.000005e-10, 1e-10),
            (1.9e-15, 1e-15),
            (1e-15, 1e-16),
        ):
            sc_micro = PlacementScenario(
                name=f"micro_budget_reject_{budget_val:.0e}",
                regions=(RegionSpec("r1", 16, 32, 0, 1.0),),
                workloads=(WorkloadSpec("w1", 2, 4, 0, cost_val, ("r1",), (), False),),
                max_monthly_budget=budget_val,
                require_n_plus_1=False,
            )
            ok_micro, info_micro = verify_placement_plan(sc_micro, {"w1": "r1"})
            self.assertFalse(ok_micro, f"Expected cost={cost_val} > budget={budget_val} rejected")
            self.assertTrue(any("max_monthly_budget" in v for v in info_micro["violations"]))
            self.assertFalse(
                plan_single_placement(sc_micro)["controllers"]["tot_dfs_value"]["solved"]
            )

        # Exact micro-budget boundary (cost == budget) must still pass.
        sc_micro_exact = PlacementScenario(
            name="micro_budget_exact",
            regions=(RegionSpec("r1", 16, 32, 0, 1.0),),
            workloads=(WorkloadSpec("w1", 2, 4, 0, 1e-15, ("r1",), (), False),),
            max_monthly_budget=1e-15,
            require_n_plus_1=False,
        )
        ok_micro_exact, _ = verify_placement_plan(sc_micro_exact, {"w1": "r1"})
        self.assertTrue(ok_micro_exact)
        self.assertTrue(
            plan_single_placement(sc_micro_exact)["controllers"]["tot_dfs_value"]["solved"]
        )

        # Regression: depth N-1 trap state where placing final workload breaks N+1 MUST be rated impossible, not sure.
        trap = PlacementScenario(
            name="trap_depth_n_minus_1",
            regions=(RegionSpec("r1", 10, 20, 0, 1.0), RegionSpec("r2", 10, 20, 0, 1.0)),
            workloads=(
                WorkloadSpec("crit1", 6, 10, 0, 100.0, ("r1", "r2"), (), True),
                WorkloadSpec("noncrit", 6, 10, 0, 100.0, ("r1", "r2"), (), False),
            ),
            require_n_plus_1=True,
        )
        t_trap = FailoverPlacementTask(trap)
        c1 = t_trap.propose_thoughts(t_trap.initial_state())[0]
        ev_trap = t_trap.build_value_evaluator().evaluate_state(c1)
        self.assertEqual(ev_trap.label, "impossible")
        self.assertLess(ev_trap.score, 0.5)

        # Regression: special-char IDs round-trip cleanly in apply_thought.
        sc_sp = PlacementScenario(
            name="special_cloud_ids",
            regions=(RegionSpec("us/east@1", 16, 32, 0, 1.0),),
            workloads=(WorkloadSpec("svc/api@1", 4, 8, 0, 100.0, ("us/east@1",), (), False),),
            require_n_plus_1=False,
        )
        t_sp = FailoverPlacementTask(sc_sp)
        ch = t_sp.propose_thoughts(t_sp.initial_state())[0]
        rt = t_sp.apply_thought(t_sp.initial_state(), ch.thoughts[-1])
        self.assertIsNotNone(rt)
        assert rt is not None
        self.assertEqual(rt.payload, ch.payload)

        # Regression: deterministic tie-breaking stabilizes tot_bfs_sample_vote across arbitrary seeds.
        for seed in (0, 1, 7, 13, 99):
            res = run_cloud_use_case(seed=seed)
            self.assertEqual(res["metrics"]["tot_bfs_sample_vote_solved"], 3, f"seed={seed} dropped below 3/3")

    def test_n_plus_1_evacuation_and_verifier_reject_violations(self) -> None:
        # Genuine 3-region simultaneous bin-packing test where aggregate spare (5+9=14) >= demand (6+6=12),
        # yet neither region can fit two 6-CPU workloads and r2 (5 CPU) cannot fit even one!
        w1 = WorkloadSpec("c1", 6, 8, 0, 100.0, ("r1", "r2", "r3"), (), True)
        w2 = WorkloadSpec("c2", 6, 8, 0, 100.0, ("r1", "r2", "r3"), (), True)
        self.assertFalse(
            _can_evacuate_region("r1", [w1, w2], {"r1": (0, 0, 0), "r2": (5, 32, 0), "r3": (9, 32, 0)})
        )
        self.assertTrue(
            _can_evacuate_region("r1", [w1, w2], {"r1": (0, 0, 0), "r2": (6, 32, 0), "r3": (6, 32, 0)})
        )

        # Eligibility-restricted evacuation failure even with abundant spare in ineligible region r2.
        w_elig = WorkloadSpec("c_eu", 6, 8, 0, 100.0, ("r1", "r3"), (), True)
        self.assertFalse(
            _can_evacuate_region("r1", [w_elig], {"r1": (0, 0, 0), "r2": (24, 64, 0), "r3": (4, 64, 0)})
        )

        # Isolated RAM-only and GPU-only N+1 evacuation enforcement (CPU is abundant).
        w_ram_evac = WorkloadSpec("c_ram", 2, 24, 0, 100.0, ("r1", "r2"), (), True)
        self.assertFalse(
            _can_evacuate_region("r1", [w_ram_evac], {"r1": (0, 0, 0), "r2": (64, 16, 4)})
        )
        self.assertTrue(
            _can_evacuate_region("r1", [w_ram_evac], {"r1": (0, 0, 0), "r2": (64, 24, 4)})
        )
        w_gpu_evac = WorkloadSpec("c_gpu", 2, 4, 2, 100.0, ("r1", "r2"), (), True)
        self.assertFalse(
            _can_evacuate_region("r1", [w_gpu_evac], {"r1": (0, 0, 0), "r2": (64, 128, 0)})
        )
        self.assertFalse(
            _can_evacuate_region("r1", [w_gpu_evac], {"r1": (0, 0, 0), "r2": (64, 128, 1)})
        )
        self.assertTrue(
            _can_evacuate_region("r1", [w_gpu_evac], {"r1": (0, 0, 0), "r2": (64, 128, 2)})
        )

        # Multi-dimensional _feasible_regions_for & search test where cheap region has ample CPU
        # but lacks RAM or GPU, forcing placement into the RAM/GPU-capable region.
        multidim_sc = PlacementScenario(
            name="ram_and_gpu_binding_search",
            regions=(
                RegionSpec("r_cheap_cpu", 64, 8, 0, 0.7),
                RegionSpec("r_rich_mem_gpu", 64, 64, 4, 1.2),
            ),
            workloads=(
                WorkloadSpec("mem_heavy", 2, 16, 0, 100.0, ("r_cheap_cpu", "r_rich_mem_gpu"), (), False),
                WorkloadSpec("gpu_heavy", 2, 4, 2, 100.0, ("r_cheap_cpu", "r_rich_mem_gpu"), (), False),
            ),
            max_monthly_budget=500.0,
            require_n_plus_1=False,
        )
        t_md = FailoverPlacementTask(multidim_sc)
        _, spare_md, _ = _compute_region_usage(multidim_sc, {})
        self.assertEqual(
            [r.region_id for r in t_md._feasible_regions_for(multidim_sc.workloads[0], {}, spare_md)],
            ["r_rich_mem_gpu"],
        )
        self.assertEqual(
            [r.region_id for r in t_md._feasible_regions_for(multidim_sc.workloads[1], {}, spare_md)],
            ["r_rich_mem_gpu"],
        )
        rep_md = plan_single_placement(multidim_sc, seed=42)
        self.assertTrue(rep_md["controllers"]["tot_dfs_value"]["solved"])
        self.assertEqual(
            rep_md["controllers"]["tot_dfs_value"]["assignments"],
            {"mem_heavy": "r_rich_mem_gpu", "gpu_heavy": "r_rich_mem_gpu"},
        )

        # Direct depth < N-1 _lookahead_audit tests (ValueEvaluator + VoteEvaluator) covering:
        # (a) budget lower bound, (b) monotone N+1 failover, and (c) GPU-hub pigeonhole exhaustion.
        # (a) Budget lower bound at depth 1 of 3
        la_budget_sc = PlacementScenario(
            name="lookahead_budget_depth1",
            regions=(
                RegionSpec("r_cheap", 32, 64, 0, 1.0),
                RegionSpec("r_exp", 32, 64, 0, 3.0),
            ),
            workloads=(
                WorkloadSpec("w1", 2, 4, 0, 100.0, ("r_cheap", "r_exp"), (), False),
                WorkloadSpec("w2", 2, 4, 0, 100.0, ("r_cheap", "r_exp"), (), False),
                WorkloadSpec("w3", 2, 4, 0, 100.0, ("r_cheap", "r_exp"), (), False),
            ),
            max_monthly_budget=350.0,
            require_n_plus_1=False,
        )
        t_lab = FailoverPlacementTask(la_budget_sc)
        st_b_bad = t_lab.apply_thought(t_lab.initial_state(), "w1 -> r_exp")
        st_b_good = t_lab.apply_thought(t_lab.initial_state(), "w1 -> r_cheap")
        assert st_b_bad is not None and st_b_good is not None
        ev_b_bad = t_lab.build_value_evaluator().evaluate_state(st_b_bad)
        ev_b_good = t_lab.build_value_evaluator().evaluate_state(st_b_good)
        self.assertEqual(ev_b_bad.label, "impossible")
        self.assertLess(ev_b_bad.score, 0.5)
        self.assertIn("budget", ev_b_bad.rationale)
        self.assertGreater(ev_b_good.score, ev_b_bad.score)
        vb = t_lab.build_vote_evaluator().evaluate_frontier([st_b_bad, st_b_good])
        self.assertEqual(vb[0].score, 0.0)
        self.assertGreater(vb[1].score, 0.0)

        # (b) Monotone N+1 failover infeasibility at depth 1 of 3
        la_n1_sc = PlacementScenario(
            name="lookahead_n1_depth1",
            regions=(
                RegionSpec("r_big", 16, 32, 0, 1.0),
                RegionSpec("r_small", 4, 32, 0, 1.0),
            ),
            workloads=(
                WorkloadSpec("crit_heavy", 8, 8, 0, 100.0, ("r_big", "r_small"), (), True),
                WorkloadSpec("batch_a", 2, 4, 0, 50.0, ("r_big", "r_small"), (), False),
                WorkloadSpec("batch_b", 2, 4, 0, 50.0, ("r_big", "r_small"), (), False),
            ),
            require_n_plus_1=True,
        )
        t_lan1 = FailoverPlacementTask(la_n1_sc)
        st_n1_bad = t_lan1.apply_thought(t_lan1.initial_state(), "crit_heavy -> r_big")
        assert st_n1_bad is not None
        ev_n1_bad = t_lan1.build_value_evaluator().evaluate_state(st_n1_bad)
        self.assertEqual(ev_n1_bad.label, "impossible")
        self.assertLess(ev_n1_bad.score, 0.5)
        self.assertIn("N+1 failover", ev_n1_bad.rationale)

        # (c) GPU-hub pigeonhole exhaustion at depth 1 of 3 (each remaining GPU workload fits alone,
        # yet both together exceed remaining CPU in the sole GPU-capable region)
        la_gpu_sc = PlacementScenario(
            name="lookahead_gpu_hub_depth1",
            regions=(
                RegionSpec("r_gpu", 10, 32, 2, 1.0),
                RegionSpec("r_cpu", 10, 32, 0, 1.0),
            ),
            workloads=(
                WorkloadSpec("cpu_job", 6, 8, 0, 50.0, ("r_gpu", "r_cpu"), (), False),
                WorkloadSpec("gpu_a", 4, 8, 1, 100.0, ("r_gpu",), (), False),
                WorkloadSpec("gpu_b", 4, 8, 1, 100.0, ("r_gpu",), (), False),
            ),
            require_n_plus_1=False,
        )
        t_lag = FailoverPlacementTask(la_gpu_sc)
        st_g_bad = t_lag.apply_thought(t_lag.initial_state(), "cpu_job -> r_gpu")
        st_g_good = t_lag.apply_thought(t_lag.initial_state(), "cpu_job -> r_cpu")
        assert st_g_bad is not None and st_g_good is not None
        ev_g_bad = t_lag.build_value_evaluator().evaluate_state(st_g_bad)
        self.assertEqual(ev_g_bad.label, "impossible")
        self.assertLess(ev_g_bad.score, 0.5)
        vg = t_lag.build_vote_evaluator().evaluate_frontier([st_g_bad, st_g_good])
        self.assertEqual(vg[0].score, 0.0)
        self.assertGreater(vg[1].score, 0.0)

        # (d) N+1 critical GPU evacuation reserve check at depth 1 of 3
        la_n1_gpu_sc = PlacementScenario(
            name="lookahead_n1_gpu_reserve_depth1",
            regions=(
                RegionSpec("r_gpu_a", 12, 32, 2, 1.0),
                RegionSpec("r_gpu_b", 10, 32, 2, 1.0),
                RegionSpec("r_cpu", 12, 32, 0, 1.0),
            ),
            workloads=(
                WorkloadSpec("cpu_job", 6, 4, 0, 50.0, ("r_gpu_a", "r_cpu"), (), False),
                WorkloadSpec("crit_gpu_1", 6, 4, 1, 100.0, ("r_gpu_a", "r_gpu_b"), (), True),
                WorkloadSpec("crit_gpu_2", 6, 4, 1, 100.0, ("r_gpu_a", "r_gpu_b"), (), True),
            ),
            require_n_plus_1=True,
        )
        t_lan1g = FailoverPlacementTask(la_n1_gpu_sc)
        st_ng_bad = t_lan1g.apply_thought(t_lan1g.initial_state(), "cpu_job -> r_gpu_a")
        st_ng_good = t_lan1g.apply_thought(t_lan1g.initial_state(), "cpu_job -> r_cpu")
        assert st_ng_bad is not None and st_ng_good is not None
        ev_ng_bad = t_lan1g.build_value_evaluator().evaluate_state(st_ng_bad)
        ev_ng_good = t_lan1g.build_value_evaluator().evaluate_state(st_ng_good)
        self.assertEqual(ev_ng_bad.label, "impossible")
        self.assertIn("N+1 critical GPU evacuation reserve", ev_ng_bad.rationale)
        self.assertNotEqual(ev_ng_good.label, "impossible")

        # (e) Isolated Check 3a domain-survival wipeout (0 viable regions via anti-affinity, plenty of capacity).
        la_dom_sc = PlacementScenario(
            name="lookahead_domain_wipeout_depth1",
            regions=(
                RegionSpec("r1", 32, 64, 0, 1.0),
                RegionSpec("r2", 32, 64, 0, 1.0),
            ),
            workloads=(
                WorkloadSpec("w_placed", 2, 4, 0, 50.0, ("r1", "r2"), ("w_locked",), False),
                WorkloadSpec("w_locked", 2, 4, 0, 50.0, ("r1",), ("w_placed",), False),
                WorkloadSpec("w_other", 2, 4, 0, 50.0, ("r2",), (), False),
            ),
            require_n_plus_1=False,
        )
        t_ldom = FailoverPlacementTask(la_dom_sc)
        st_dom_bad = t_ldom.apply_thought(t_ldom.initial_state(), "w_placed -> r1")
        st_dom_good = t_ldom.apply_thought(t_ldom.initial_state(), "w_placed -> r2")
        assert st_dom_bad is not None and st_dom_good is not None
        ev_dom_bad = t_ldom.build_value_evaluator().evaluate_state(st_dom_bad)
        self.assertEqual(ev_dom_bad.label, "impossible")
        self.assertIn("0 viable regions remain", ev_dom_bad.rationale)
        self.assertNotEqual(t_ldom.build_value_evaluator().evaluate_state(st_dom_good).label, "impossible")

        # (f) Isolated Check 3c NON-GPU residency-subset pigeonhole test (Check 4 GPU-hub never runs).
        la_pig_sc = PlacementScenario(
            name="lookahead_nongpu_subset_pigeonhole_depth1",
            regions=(
                RegionSpec("eu-central", 10, 32, 0, 1.0),
                RegionSpec("us-east", 32, 64, 0, 1.0),
            ),
            workloads=(
                WorkloadSpec("global_w", 6, 4, 0, 50.0, ("eu-central", "us-east"), (), False),
                WorkloadSpec("eu_a", 4, 4, 0, 50.0, ("eu-central",), (), False),
                WorkloadSpec("eu_b", 4, 4, 0, 50.0, ("eu-central",), (), False),
            ),
            require_n_plus_1=False,
        )
        t_lpig = FailoverPlacementTask(la_pig_sc)
        st_pig_bad = t_lpig.apply_thought(t_lpig.initial_state(), "global_w -> eu-central")
        st_pig_good = t_lpig.apply_thought(t_lpig.initial_state(), "global_w -> us-east")
        assert st_pig_bad is not None and st_pig_good is not None
        ev_pig_bad = t_lpig.build_value_evaluator().evaluate_state(st_pig_bad)
        self.assertEqual(ev_pig_bad.label, "impossible")
        self.assertIn("pigeonhole capacity exhaustion", ev_pig_bad.rationale)
        self.assertNotEqual(t_lpig.build_value_evaluator().evaluate_state(st_pig_good).label, "impossible")
        vpig = t_lpig.build_vote_evaluator().evaluate_frontier([st_pig_bad, st_pig_good])
        self.assertEqual(vpig[0].score, 0.0)
        self.assertGreater(vpig[1].score, 0.0)

        # (g) Isolated Check 4 multi-GPU-hub preservation test with pairwise overlapping subsets
        # ({g1,g2}, {g2,g3}, {g1,g3}) + large CPU-only hub c0 so Checks 3a/3b/3c ALL PASS while
        # aggregate GPU-hub CPU (18) < remaining GPU demand (20) triggers Check 4 ONLY.
        la_mgpu_sc = PlacementScenario(
            name="lookahead_multi_gpu_hub_preservation_depth1",
            regions=(
                RegionSpec("g1", 12, 32, 4, 1.0),
                RegionSpec("g2", 6, 32, 4, 1.0),
                RegionSpec("g3", 6, 32, 4, 1.0),
                RegionSpec("c0", 32, 64, 0, 1.0),
            ),
            workloads=(
                WorkloadSpec("cpu_hog", 6, 4, 0, 50.0, ("g1", "c0"), (), False),
                WorkloadSpec("gpu_12a", 5, 4, 1, 100.0, ("g1", "g2"), (), False),
                WorkloadSpec("gpu_12b", 5, 4, 1, 100.0, ("g1", "g2"), (), False),
                WorkloadSpec("gpu_23", 5, 4, 1, 100.0, ("g2", "g3"), (), False),
                WorkloadSpec("gpu_13", 5, 4, 1, 100.0, ("g1", "g3"), (), False),
            ),
            require_n_plus_1=False,
        )
        t_lmg = FailoverPlacementTask(la_mgpu_sc)
        st_mg_bad = t_lmg.apply_thought(t_lmg.initial_state(), "cpu_hog -> g1")
        st_mg_good = t_lmg.apply_thought(t_lmg.initial_state(), "cpu_hog -> c0")
        assert st_mg_bad is not None and st_mg_good is not None
        ev_mg_bad = t_lmg.build_value_evaluator().evaluate_state(st_mg_bad)
        self.assertEqual(ev_mg_bad.label, "impossible")
        self.assertIn("GPU-capable regions", ev_mg_bad.rationale)
        self.assertNotEqual(t_lmg.build_value_evaluator().evaluate_state(st_mg_good).label, "impossible")
        vmg = t_lmg.build_vote_evaluator().evaluate_frontier([st_mg_bad, st_mg_good])
        self.assertEqual(vmg[0].score, 0.0)
        self.assertGreater(vmg[1].score, 0.0)

        # (h) Isolated Check 5a global NON-GPU N+1 single-workload evacuation reserve test.
        la_gn1_sc = PlacementScenario(
            name="lookahead_global_n1_reserve_depth1",
            regions=(
                RegionSpec("r1", 10, 32, 0, 1.0),
                RegionSpec("r2", 10, 32, 0, 1.0),
            ),
            workloads=(
                WorkloadSpec("noncrit", 4, 4, 0, 50.0, ("r1", "r2"), (), False),
                WorkloadSpec("crit_big", 8, 4, 0, 100.0, ("r1", "r2"), (), True),
                WorkloadSpec("crit_small", 4, 4, 0, 100.0, ("r1", "r2"), (), True),
            ),
            require_n_plus_1=True,
        )
        t_lgn1 = FailoverPlacementTask(la_gn1_sc)
        st_gn1_bad = t_lgn1.apply_thought(t_lgn1.initial_state(), "noncrit -> r1")
        assert st_gn1_bad is not None
        ev_gn1_bad = t_lgn1.build_value_evaluator().evaluate_state(st_gn1_bad)
        self.assertEqual(ev_gn1_bad.label, "impossible")
        self.assertIn("N+1 single-workload evacuation reserve", ev_gn1_bad.rationale)

        # Live depth < N-1 lookahead pruning verification on 12-workload enterprise_mesh_4region.
        sc_ent = build_default_placement_scenarios()[2]
        t_ent = FailoverPlacementTask(sc_ent)
        dfs_ent = ToTDFSController(prune_threshold=0.5, max_steps=400).search(
            t_ent, t_ent.build_propose_generator(), t_ent.build_value_evaluator()
        )
        self.assertTrue(dfs_ent.solved)
        self.assertGreater(dfs_ent.pruned_count, 0)
        self.assertLessEqual(dfs_ent.expanded_nodes, 24)
        pruned_ent = {t_ent.state_key(e.state) for e in dfs_ent.trace if e.action == "prune"}
        expanded_ent = {t_ent.state_key(e.state) for e in dfs_ent.trace if e.action == "expand"}
        self.assertTrue(pruned_ent.isdisjoint(expanded_ent))
        shallow_prunes = [
            e for e in dfs_ent.trace if e.action == "prune" and e.depth < len(sc_ent.workloads) - 1
        ]
        self.assertGreater(len(shallow_prunes), 0, "Expected _lookahead_audit pruning at depth < N-1")

        sc = build_default_placement_scenarios()[0]  # saas_core_3region
        solved_rep = plan_single_placement(sc, seed=42)
        valid_asgn = solved_rep["controllers"]["tot_dfs_value"]["assignments"]
        ok_valid, info_valid = verify_placement_plan(sc, valid_asgn)
        self.assertTrue(ok_valid)
        self.assertTrue(info_valid["n_plus_1_verified"])

        # 1. Residency / eligible_regions violation (eu-ledger-api is only eligible in eu-central/us-west).
        bad_elig = dict(valid_asgn)
        bad_elig["eu-ledger-api"] = "us-east"
        # Use a relaxed-budget, relaxed-capacity clone so ONLY eligible_regions is violated.
        relaxed_sc = PlacementScenario(
            name="relaxed_elig_check",
            regions=tuple(
                RegionSpec(r.region_id, 64, 128, 4, r.cost_multiplier) for r in sc.regions
            ),
            workloads=sc.workloads,
            max_monthly_budget=50000.0,
            require_n_plus_1=True,
        )
        ok_elig, info_elig = verify_placement_plan(relaxed_sc, bad_elig)
        self.assertFalse(ok_elig)
        self.assertTrue(any("ineligible region" in v for v in info_elig["violations"]))

        # 2. Budget violation ONLY (valid placement against tightened max_monthly_budget).
        tight_budget_sc = PlacementScenario(
            name="tight_budget_check",
            regions=sc.regions,
            workloads=sc.workloads,
            max_monthly_budget=info_valid["total_monthly_cost"] - 1.0,
            require_n_plus_1=True,
        )
        ok_bud, info_bud = verify_placement_plan(tight_budget_sc, valid_asgn)
        self.assertFalse(ok_bud)
        self.assertTrue(any("max_monthly_budget" in v for v in info_bud["violations"]))

        # 3. Anti-affinity violation (fraud-gpu-a and fraud-gpu-b in same region).
        bad_anti = {
            "web-edge": "eu-central",
            "analytics-etl": "eu-central",
            "checkout-primary": "us-east",
            "checkout-replica": "us-west",
            "fraud-gpu-a": "us-east",
            "fraud-gpu-b": "us-east",
            "eu-ledger-api": "eu-central",
        }
        ok, info = verify_placement_plan(sc, bad_anti)
        self.assertFalse(ok)
        self.assertTrue(any("anti-affinity" in v for v in info["violations"]))

        # 4. N+1 evacuation violation.
        bad_n1 = {
            "web-edge": "us-east",
            "analytics-etl": "us-east",
            "checkout-primary": "eu-central",
            "checkout-replica": "us-west",
            "fraud-gpu-a": "us-east",
            "fraud-gpu-b": "us-west",
            "eu-ledger-api": "eu-central",
        }
        ok_n1, info_n1 = verify_placement_plan(sc, bad_n1)
        self.assertFalse(ok_n1)
        self.assertTrue(any("N+1 failover" in v for v in info_n1["violations"]))

        # 5. Isolated steady-state CPU-only, RAM-only, and GPU-only capacity overflow checks.
        for dim_name, r_caps, w_demands, expected_dim_tag in (
            ("cpu_only", (8, 64, 4), (6, 4, 0), "spare cpu=-4"),
            ("ram_only", (64, 16, 4), (2, 12, 0), "ram=-8"),
            ("gpu_only", (64, 128, 1), (2, 4, 1), "gpu=-1"),
        ):
            cap_sc = PlacementScenario(
                name=f"steady_capacity_overflow_{dim_name}",
                regions=(RegionSpec("r1", r_caps[0], r_caps[1], r_caps[2], 1.0),),
                workloads=(
                    WorkloadSpec("w1", w_demands[0], w_demands[1], w_demands[2], 100.0, ("r1",), (), False),
                    WorkloadSpec("w2", w_demands[0], w_demands[1], w_demands[2], 100.0, ("r1",), (), False),
                ),
                max_monthly_budget=5000.0,
                require_n_plus_1=False,
            )
            ok_cap, info_cap = verify_placement_plan(cap_sc, {"w1": "r1", "w2": "r1"})
            self.assertFalse(ok_cap, f"Expected {dim_name} overflow rejected")
            self.assertTrue(any("capacity exceeded" in v and expected_dim_tag in v for v in info_cap["violations"]))
            self.assertEqual(len(info_cap["violations"]), 1)

        # 5b. Completeness & unknown-ID negative checks in verify_placement_plan.
        ok_empty, info_empty = verify_placement_plan(sc, {})
        self.assertFalse(ok_empty)
        self.assertTrue(any("unplaced workloads" in v for v in info_empty["violations"]))
        self.assertEqual(len(info_empty["violations"]), 1)

        partial_asgn = dict(valid_asgn)
        partial_asgn.pop("web-edge")
        ok_partial, info_partial = verify_placement_plan(sc, partial_asgn)
        self.assertFalse(ok_partial)
        self.assertTrue(any("unplaced workloads" in v and "web-edge" in v for v in info_partial["violations"]))

        bad_ids = dict(valid_asgn)
        bad_ids["ghost-svc"] = "us-east"
        bad_ids["web-edge"] = "mars-west"
        ok_ids, info_ids = verify_placement_plan(sc, bad_ids)
        self.assertFalse(ok_ids)
        self.assertTrue(any("unknown workload_id" in v for v in info_ids["violations"]))
        self.assertTrue(any("unknown region" in v for v in info_ids["violations"]))

        # 6. require_n_plus_1=False reports n_plus_1_verified=False truthfully while run_use_case
        # aggregates controller.verified=True into *_verified metrics consistently.
        single_no_n1 = PlacementScenario(
            name="no_n1_single",
            regions=(RegionSpec("r1", 16, 32, 0, 1.0),),
            workloads=(WorkloadSpec("w1", 8, 16, 0, 100.0, ("r1",), (), True),),
            require_n_plus_1=False,
        )
        ok_no_n1, info_no_n1 = verify_placement_plan(single_no_n1, {"w1": "r1"})
        self.assertTrue(ok_no_n1)
        self.assertFalse(info_no_n1["n_plus_1_verified"])
        no_n1_run = run_cloud_use_case([single_no_n1], seed=42)
        self.assertEqual(no_n1_run["metrics"]["tot_dfs_value_verified"], 1)
        self.assertEqual(no_n1_run["metrics"]["tot_bfs_vote_verified"], 1)
        self.assertEqual(no_n1_run["metrics"]["tot_dfs_value_n_plus_1_verified"], 0)

        # 7. Unhashable value in assignments returns clean invalid result rather than TypeError.
        ok_uh, info_uh = verify_placement_plan(sc, {"web-edge": ["us-east"]})  # type: ignore[dict-item]
        self.assertFalse(ok_uh)
        self.assertTrue(info_uh["violations"])

    def test_infeasible_and_malformed_cloud_inputs(self) -> None:
        # Single region with critical workload & require_n_plus_1=True is cleanly infeasible.
        infeasible_n1 = PlacementScenario(
            name="single_region_n1",
            regions=(RegionSpec("r1", 32, 64, 1, 1.0),),
            workloads=(WorkloadSpec("w1", 4, 8, 0, 500.0, ("r1",), (), True),),
            max_monthly_budget=1000.0,
            require_n_plus_1=True,
        )
        rep = plan_single_placement(infeasible_n1)
        self.assertFalse(rep["controllers"]["tot_dfs_value"]["solved"])
        self.assertFalse(rep["controllers"]["tot_bfs_vote"]["solved"])

        # Strict validation checks.
        with self.assertRaises(ValueError):
            plan_single_placement(
                {
                    "name": "bad_mult",
                    "regions": [{"region_id": "r1", "cpu_capacity": 8, "ram_gb_capacity": 16, "cost_multiplier": float("nan")}],
                    "workloads": [{"workload_id": "w1", "cpu": 2, "ram_gb": 4, "base_monthly_cost": 100.0, "eligible_regions": ["r1"]}],
                }
            )
        with self.assertRaises(ValueError):
            plan_single_placement(
                {
                    "name": "bool_cpu",
                    "regions": [{"region_id": "r1", "cpu_capacity": True, "ram_gb_capacity": 16}],
                    "workloads": [{"workload_id": "w1", "cpu": 2, "ram_gb": 4, "base_monthly_cost": 100.0, "eligible_regions": ["r1"]}],
                }
            )
        with self.assertRaises(ValueError):
            plan_single_placement(
                {
                    "name": "self_anti",
                    "regions": [{"region_id": "r1", "cpu_capacity": 8, "ram_gb_capacity": 16}],
                    "workloads": [
                        {
                            "workload_id": "w1",
                            "cpu": 2,
                            "ram_gb": 4,
                            "base_monthly_cost": 100.0,
                            "eligible_regions": ["r1"],
                            "anti_affinity": ["w1"],
                        }
                    ],
                }
            )
        with self.assertRaises(ValueError):
            run_cloud_use_case(seed=True)  # type: ignore[arg-type]


class TestOnCallRosterScheduler(unittest.TestCase):
    """End-to-end, Hall-capacity lookahead, backtracking, and validation tests for Use Case 3."""

    def test_default_portfolio_greedy_fails_and_tot_solves_and_verifies(self) -> None:
        out = run_roster_use_case(seed=42)
        self.assertEqual(out["slug"], ROSTER_SLUG)
        m = out["metrics"]
        self.assertEqual(m["scenarios_total"], 3)
        self.assertEqual(m["greedy_io_solved"], 0)
        self.assertEqual(m["greedy_cot_solved"], 0)
        self.assertEqual(m["tot_bfs_value_solved"], 3)
        self.assertEqual(m["tot_bfs_vote_solved"], 3)
        self.assertEqual(m["tot_bfs_sample_solved"], 3)
        self.assertEqual(m["tot_dfs_value_solved"], 3)
        self.assertEqual(m["tot_dfs_value_verified"], 3)
        self.assertGreater(m["tot_dfs_total_pruned"], 0)
        self.assertGreater(m["tot_dfs_total_backtracks"], 0)
        self.assertGreaterEqual(m["tot_dfs_mean_tz_match_rate"], 0.65)

        scenarios = {sc.name: sc for sc in build_default_roster_scenarios()}
        for rep in out["result"]["scenarios"]:
            sc = scenarios[rep["scenario"]]
            self.assertFalse(rep["controllers"]["greedy_io"]["solved"])
            self.assertFalse(rep["controllers"]["greedy_cot"]["solved"])
            for key in ("tot_bfs_value", "tot_bfs_vote", "tot_bfs_sample", "tot_dfs_value"):
                ctrl = rep["controllers"][key]
                self.assertTrue(ctrl["solved"], f"{key} failed on {sc.name}")
                self.assertTrue(ctrl["verified"], f"{key} unverified on {sc.name}")
                _independent_check_roster(sc, ctrl["assignments"])

    def test_hall_interval_pack_lookahead_dfs_backtracking_and_id_invariance(self) -> None:
        # Exact interval packing test.
        self.assertEqual(_max_interval_pack([0, 1, 2, 3, 4, 5], min_gap=3, cap=5), 2)
        self.assertEqual(_max_interval_pack([0, 2, 4, 6], min_gap=2, cap=3), 3)
        self.assertEqual(_max_interval_pack([0, 2, 4, 6], min_gap=2, cap=0), 0)

        # Direct Hall interval-packing lookahead trigger where Check 1 (per-shift >=1 eligible) PASSES:
        # On weekly_platform_oncall, placing elena on S0-AMER and zara (db,sec) on S1-EMEA puts
        # zara on cooldown for BOTH S2-DB-CRIT (slot 2) and S3-DB-CRIT (slot 3).
        # yusuf (db) is STILL individually eligible for S2 AND individually eligible for S3 (so Check 1 passes!),
        # yet yusuf cannot cover both under min_slot_gap=3 -> Hall interval-packing detects supply 1 < demand 2!
        sc0 = build_default_roster_scenarios()[0]
        t0 = OnCallRosterTask(sc0)
        s0 = t0.apply_thought(t0.initial_state(), "S0-AMER: elena")
        assert s0 is not None
        hall_dead = t0.apply_thought(s0, "S1-EMEA: zara")
        good_s1 = t0.apply_thought(s0, "S1-EMEA: devon")
        assert hall_dead is not None and good_s1 is not None

        # Verify Check 1 genuinely passes on hall_dead (every remaining shift still has >= 1 eligible engineer).
        counts, last_slot = t0._engineer_stats(hall_dead.payload)
        for future_shift in sc0.shifts[hall_dead.payload.next_index :]:
            elig = [
                e for e in sc0.engineers
                if t0._is_eligible(e, future_shift, counts, last_slot, hall_dead.payload.off_tz_count)
            ]
            self.assertGreaterEqual(len(elig), 1, f"{future_shift.shift_id} should pass Check 1")

        # Now assert ValueEvaluator and VoteEvaluator reject hall_dead specifically via Hall supply lookahead.
        val_ev = t0.build_value_evaluator()
        vote_ev = t0.build_vote_evaluator()
        dead_eval = val_ev.evaluate_state(hall_dead)
        good_eval = val_ev.evaluate_state(good_s1)
        self.assertEqual(dead_eval.label, "impossible")
        self.assertLess(dead_eval.score, 0.5)
        self.assertIn("supply", dead_eval.rationale)
        self.assertGreater(good_eval.score, dead_eval.score)
        v_scores = vote_ev.evaluate_frontier([hall_dead, good_s1])
        self.assertEqual(v_scores[0].score, 0.0)
        self.assertGreater(v_scores[1].score, 0.0)

        # Isolated Check 1b forced_off_tz lookahead test: every remaining shift still has >=2 eligible
        # engineers (Check 1a passes) and Hall supply 2 >= 2 (Check 2 passes), yet both future shifts
        # have ONLY off-TZ candidates -> forced_off_tz=2 > max_off_tz_assignments=1.
        tz_la_sc = RosterScenario(
            name="lookahead_forced_off_tz_only",
            min_slot_gap=2,
            max_off_tz_assignments=1,
            engineers=(
                EngineerSpec("e_emea", ("core",), max_shifts=1, preferred_timezones=("emea",)),
                EngineerSpec("e_amer1", ("core",), max_shifts=2, preferred_timezones=("amer",)),
                EngineerSpec("e_amer2", ("core",), max_shifts=2, preferred_timezones=("amer",)),
            ),
            shifts=(
                ShiftSpec("S0", 0, "emea", ("core",), "standard"),
                ShiftSpec("S1", 1, "emea", ("core",), "standard"),
                ShiftSpec("S2", 2, "emea", ("core",), "standard"),
            ),
        )
        t_tzla = OnCallRosterTask(tz_la_sc)
        st_tz_bad = t_tzla.apply_thought(t_tzla.initial_state(), "S0: e_emea")
        assert st_tz_bad is not None
        ev_tz_bad = t_tzla.build_value_evaluator().evaluate_state(st_tz_bad)
        self.assertEqual(ev_tz_bad.label, "impossible")
        self.assertIn("forced future off-TZ shifts", ev_tz_bad.rationale)

        # Isolated Check 2a disjoint-skill total Hall supply test (no shared 'core' skill):
        # per-skill (2b) and per-signature (2c) checks BOTH pass (supply 1 >= 1 for 'db' and 'sec'),
        # yet eng_poly cannot pack both slot 1 and slot 2 under min_slot_gap=3 -> total supply 1 < 2.
        tot_hall_sc = RosterScenario(
            name="lookahead_total_hall_disjoint_skills",
            min_slot_gap=3,
            max_off_tz_assignments=None,
            engineers=(
                EngineerSpec("eng_poly", ("db", "sec"), max_shifts=2, preferred_timezones=("amer",)),
                EngineerSpec("eng_ops", ("ops",), max_shifts=1, preferred_timezones=("amer",)),
            ),
            shifts=(
                ShiftSpec("S0", 0, "amer", ("ops",), "standard"),
                ShiftSpec("S1", 1, "amer", ("db",), "critical"),
                ShiftSpec("S2", 2, "amer", ("sec",), "critical"),
            ),
        )
        t_thall = OnCallRosterTask(tot_hall_sc)
        st_th_bad = t_thall.apply_thought(t_thall.initial_state(), "S0: eng_ops")
        assert st_th_bad is not None
        ev_th_bad = t_thall.build_value_evaluator().evaluate_state(st_th_bad)
        self.assertEqual(ev_th_bad.label, "impossible")
        self.assertIn("total remaining interval-packed shift capacity", ev_th_bad.rationale)

        # Isolated Check 2b per-skill Hall supply test (mixed signatures sharing bottleneck skill 'db'):
        # Check 1a, Check 2a (total supply 4 >= 3), and Check 2c (every signature has len 1, supply >= 1)
        # ALL PASS, while Check 2b catches skill 'db' across S1=('core','db') and S2=('core','db','sec').
        skill_hall_sc = RosterScenario(
            name="lookahead_per_skill_hall_mixed_sigs",
            min_slot_gap=3,
            max_off_tz_assignments=None,
            engineers=(
                EngineerSpec("e_db", ("core", "db", "sec"), max_shifts=2, preferred_timezones=("amer",)),
                EngineerSpec("e_g1", ("core",), max_shifts=2, preferred_timezones=("amer",)),
                EngineerSpec("e_g2", ("core",), max_shifts=2, preferred_timezones=("amer",)),
                EngineerSpec("e_g3", ("core",), max_shifts=2, preferred_timezones=("amer",)),
            ),
            shifts=(
                ShiftSpec("S0", 0, "amer", ("core",), "standard"),
                ShiftSpec("S1", 2, "amer", ("core", "db"), "critical"),
                ShiftSpec("S2", 3, "amer", ("core", "db", "sec"), "critical"),
                ShiftSpec("S3", 4, "amer", ("core",), "standard"),
            ),
        )
        t_skh = OnCallRosterTask(skill_hall_sc)
        st_skh_bad = t_skh.apply_thought(t_skh.initial_state(), "S0: e_g1")
        assert st_skh_bad is not None
        ev_skh_bad = t_skh.build_value_evaluator().evaluate_state(st_skh_bad)
        self.assertEqual(ev_skh_bad.label, "impossible")
        self.assertIn("skill 'db' interval-packed supply", ev_skh_bad.rationale)
        self.assertEqual(t_skh.build_vote_evaluator().evaluate_frontier([st_skh_bad])[0].score, 0.0)

        # Isolated Check 2c per-skill-signature Hall supply test (joint ('core','db','sec') bottleneck):
        # Check 1a, Check 2a (total 4 >= 4), and Check 2b ('core' 4>=4, 'db' 3>=3, 'sec' 3>=3) ALL PASS,
        # while Check 2c catches joint signature ['core', 'db', 'sec'] supply 1 < demand 2.
        sig_hall_sc = RosterScenario(
            name="lookahead_per_sig_hall_joint_skills",
            min_slot_gap=3,
            max_off_tz_assignments=None,
            engineers=(
                EngineerSpec("e_both", ("core", "db", "sec"), max_shifts=2, preferred_timezones=("amer",)),
                EngineerSpec("e_db_only", ("core", "db"), max_shifts=2, preferred_timezones=("amer",)),
                EngineerSpec("e_sec_only", ("core", "sec"), max_shifts=2, preferred_timezones=("amer",)),
                EngineerSpec("e_g", ("core",), max_shifts=2, preferred_timezones=("amer",)),
            ),
            shifts=(
                ShiftSpec("S0", 0, "amer", ("core",), "standard"),
                ShiftSpec("S1", 2, "amer", ("core", "db", "sec"), "critical"),
                ShiftSpec("S2", 3, "amer", ("core", "db", "sec"), "critical"),
                ShiftSpec("S3", 5, "amer", ("core", "db"), "critical"),
                ShiftSpec("S4", 6, "amer", ("core", "sec"), "critical"),
            ),
        )
        t_sgh = OnCallRosterTask(sig_hall_sc)
        st_sgh_bad = t_sgh.apply_thought(t_sgh.initial_state(), "S0: e_g")
        assert st_sgh_bad is not None
        ev_sgh_bad = t_sgh.build_value_evaluator().evaluate_state(st_sgh_bad)
        self.assertEqual(ev_sgh_bad.label, "impossible")
        self.assertIn("skill-set ['core', 'db', 'sec'] supply", ev_sgh_bad.rationale)
        self.assertEqual(t_sgh.build_vote_evaluator().evaluate_frontier([st_sgh_bad])[0].score, 0.0)

        # Direct _is_eligible off-TZ budget guardrail & Markov state_key shift-count retention check.
        tz_guard_sc = RosterScenario(
            name="eligible_off_tz_guard",
            min_slot_gap=1,
            max_off_tz_assignments=0,
            engineers=(EngineerSpec("e_amer", ("core",), max_shifts=2, preferred_timezones=("amer",)),),
            shifts=(ShiftSpec("S0", 0, "emea", ("core",), "standard"),),
        )
        t_tzg = OnCallRosterTask(tz_guard_sc)
        self.assertIsNone(t_tzg.apply_thought(t_tzg.initial_state(), "S0: e_amer"))
        self.assertEqual(t_tzg.propose_thoughts(t_tzg.initial_state()), [])

        cnt_key_sc = RosterScenario(
            name="markov_counts_state_key",
            min_slot_gap=1,
            max_off_tz_assignments=None,
            engineers=(
                EngineerSpec("e1", ("core",), max_shifts=1, preferred_timezones=("amer",)),
                EngineerSpec("e2", ("core",), max_shifts=2, preferred_timezones=("amer",)),
            ),
            shifts=(
                ShiftSpec("S0", 0, "amer", ("core",), "standard"),
                ShiftSpec("S1", 2, "amer", ("core",), "standard"),
            ),
        )
        t_ck = OnCallRosterTask(cnt_key_sc)
        s_ck1 = t_ck.apply_thought(t_ck.initial_state(), "S0: e1")
        s_ck2 = t_ck.apply_thought(t_ck.initial_state(), "S0: e2")
        assert s_ck1 is not None and s_ck2 is not None
        self.assertNotEqual(t_ck.state_key(s_ck1), t_ck.state_key(s_ck2))
        self.assertIsNone(t_ck.apply_thought(s_ck1, "S1: e1"))
        self.assertIsNotNone(t_ck.apply_thought(s_ck2, "S1: e1"))

        # Assert Hall-capacity lookahead actually triggers during live ToT-DFS on weekly_platform_oncall.
        dfs_w = ToTDFSController(prune_threshold=0.5, max_steps=160).search(
            t0, t0.build_propose_generator(), val_ev
        )
        self.assertTrue(dfs_w.solved)
        hall_traces = [
            e.detail for e in dfs_w.trace
            if e.action == "evaluate" and ("interval-packed" in e.detail or "supply" in e.detail)
        ]
        self.assertGreater(len(hall_traces), 0, "Hall-capacity lookahead must fire during live ToT-DFS")

        # Assert follow_the_sun_global fails beam_width=1 yet solves via ToT-DFS with genuine backtracking.
        sc2 = build_default_roster_scenarios()[2]
        t2 = OnCallRosterTask(sc2)
        bw1_res = ToTBFSController(beam_width=1, prune_threshold=0.5).search(
            t2, t2.build_propose_generator(), t2.build_value_evaluator()
        )
        self.assertFalse(bw1_res.solved)
        dfs2 = ToTDFSController(prune_threshold=0.5, max_steps=160).search(
            t2, t2.build_propose_generator(), t2.build_value_evaluator()
        )
        self.assertTrue(dfs2.solved)
        self.assertGreater(dfs2.pruned_count, 0)
        self.assertGreater(dfs2.backtrack_count, 0)
        pruned_keys = {t2.state_key(e.state) for e in dfs2.trace if e.action == "prune"}
        expanded_keys = {t2.state_key(e.state) for e in dfs2.trace if e.action == "expand"}
        self.assertTrue(pruned_keys.isdisjoint(expanded_keys))

        # Assert GreedySinglePathController('cot') fails 0/3 even with reversed alphabetical engineer IDs.
        for sc in build_default_roster_scenarios():
            rev_sc = RosterScenario(
                name=f"{sc.name}_rev_ids",
                min_slot_gap=sc.min_slot_gap,
                max_off_tz_assignments=sc.max_off_tz_assignments,
                engineers=tuple(
                    EngineerSpec(
                        f"{chr(122 - idx)}_{e.engineer_id}",
                        e.skills,
                        e.max_shifts,
                        e.preferred_timezones,
                        e.unavailable_shifts,
                    )
                    for idx, e in enumerate(sc.engineers)
                ),
                shifts=sc.shifts,
            )
            t_rev = OnCallRosterTask(rev_sc)
            self.assertFalse(
                GreedySinglePathController("cot").search(t_rev, t_rev.build_propose_generator()).solved,
                f"Greedy CoT should still fail under reversed IDs on {sc.name}",
            )

        # Special-char IDs round-trip cleanly through apply_thought.
        sc_sp = RosterScenario(
            name="special_roster_ids",
            min_slot_gap=2,
            engineers=(EngineerSpec("alice@corp", ("core",), 2, ("amer",)),),
            shifts=(ShiftSpec("shift/1", 0, "amer", ("core",), "standard"),),
        )
        t_sp = OnCallRosterTask(sc_sp)
        ch = t_sp.propose_thoughts(t_sp.initial_state())[0]
        rt = t_sp.apply_thought(t_sp.initial_state(), ch.thoughts[-1])
        self.assertIsNotNone(rt)
        assert rt is not None
        self.assertEqual(rt.payload, ch.payload)

    def test_verifier_and_input_validation_reject_bad_rosters(self) -> None:
        sc = build_default_roster_scenarios()[0]  # weekly_platform_oncall
        valid_asgn = plan_single_roster(sc, seed=42)["controllers"]["tot_dfs_value"]["assignments"]
        ok_valid, info_valid = verify_roster_plan(sc, valid_asgn)
        self.assertTrue(ok_valid)
        self.assertGreaterEqual(info_valid["off_tz_count"], 1)

        # 1. Blackout violation ONLY (yusuf is unavailable on S5-EMEA, has core+db skills).
        blackout_sc = RosterScenario(
            name="blackout_only",
            min_slot_gap=1,
            max_off_tz_assignments=8,
            engineers=(
                EngineerSpec("e1", ("core", "db"), max_shifts=3, preferred_timezones=("amer",), unavailable_shifts=("S1",)),
                EngineerSpec("e2", ("core", "db"), max_shifts=3, preferred_timezones=("amer",)),
            ),
            shifts=(
                ShiftSpec("S0", 0, "amer", ("core",), "standard"),
                ShiftSpec("S1", 1, "amer", ("core", "db"), "critical"),
            ),
        )
        ok_blk, info_blk = verify_roster_plan(blackout_sc, {"S0": "e2", "S1": "e1"})
        self.assertFalse(ok_blk)
        self.assertTrue(any("blacked out" in v for v in info_blk["violations"]))

        # 2. Shift-cap violation ONLY (without violating min_slot_gap or blackouts).
        cap_sc = RosterScenario(
            name="cap_only",
            min_slot_gap=2,
            max_off_tz_assignments=8,
            engineers=(
                EngineerSpec("e1", ("core",), max_shifts=1, preferred_timezones=("amer",)),
                EngineerSpec("e2", ("core",), max_shifts=2, preferred_timezones=("amer",)),
            ),
            shifts=(
                ShiftSpec("S0", 0, "amer", ("core",), "standard"),
                ShiftSpec("S1", 2, "amer", ("core",), "standard"),
            ),
        )
        ok_cap, info_cap = verify_roster_plan(cap_sc, {"S0": "e1", "S1": "e1"})
        self.assertFalse(ok_cap)
        self.assertTrue(any("max_shifts" in v for v in info_cap["violations"]))

        # 3. Off-timezone cap violation ONLY (valid roster against max_off_tz_assignments=0).
        tight_tz_sc = RosterScenario(
            name="tight_tz_only",
            min_slot_gap=sc.min_slot_gap,
            max_off_tz_assignments=0,
            engineers=sc.engineers,
            shifts=sc.shifts,
        )
        ok_tz, info_tz = verify_roster_plan(tight_tz_sc, valid_asgn)
        self.assertFalse(ok_tz)
        self.assertTrue(any("max_off_tz_assignments" in v for v in info_tz["violations"]))

        # 4. Cooldown gap + missing skill violations.
        bad_gap = {
            "S0-AMER": "zara",
            "S1-EMEA": "elena",
            "S2-DB-CRIT": "zara",
            "S3-DB-CRIT": "yusuf",
            "S4-SEC-CRIT": "wren",
            "S5-EMEA": "devon",
            "S6-APAC": "elena",
            "S7-AMER": "wren",
        }
        ok, info = verify_roster_plan(sc, bad_gap)
        self.assertFalse(ok)
        self.assertTrue(any("rest gap" in v for v in info["violations"]))
        self.assertTrue(any("lacks required skills" in v for v in info["violations"]))

        # 5. Completeness (empty / partial) and unknown shift/engineer checks in verify_roster_plan.
        ok_r_empty, info_r_empty = verify_roster_plan(sc, {})
        self.assertFalse(ok_r_empty)
        self.assertTrue(any("uncovered shifts" in v for v in info_r_empty["violations"]))
        self.assertEqual(len(info_r_empty["violations"]), 1)

        partial_roster = dict(valid_asgn)
        partial_roster.pop("S0-AMER")
        ok_r_partial, info_r_partial = verify_roster_plan(sc, partial_roster)
        self.assertFalse(ok_r_partial)
        self.assertTrue(any("uncovered shifts" in v and "S0-AMER" in v for v in info_r_partial["violations"]))

        bad_r_ids = dict(valid_asgn)
        bad_r_ids["S99-GHOST"] = "elena"
        bad_r_ids["S0-AMER"] = "ghost_eng"
        ok_r_ids, info_r_ids = verify_roster_plan(sc, bad_r_ids)
        self.assertFalse(ok_r_ids)
        self.assertTrue(any("unknown shift_id" in v for v in info_r_ids["violations"]))
        self.assertTrue(any("unknown engineer" in v for v in info_r_ids["violations"]))

        # Case-insensitive duplicate skills rejected cleanly.
        with self.assertRaises(ValueError):
            plan_single_roster(
                {
                    "name": "dup_case_skill",
                    "engineers": [{"engineer_id": "e1", "skills": ["DB", "db"], "max_shifts": 1}],
                    "shifts": [{"shift_id": "s1", "slot_index": 0, "timezone": "amer", "required_skills": ["db"]}],
                }
            )
        with self.assertRaises(ValueError):
            plan_single_roster(
                {
                    "name": "dup_slot_index",
                    "engineers": [{"engineer_id": "e1", "skills": ["core"], "max_shifts": 2}],
                    "shifts": [
                        {"shift_id": "s1", "slot_index": 0, "timezone": "amer", "required_skills": ["core"]},
                        {"shift_id": "s2", "slot_index": 0, "timezone": "emea", "required_skills": ["core"]},
                    ],
                }
            )
        with self.assertRaises(ValueError):
            plan_single_roster(
                {
                    "name": "bool_gap",
                    "min_slot_gap": True,
                    "engineers": [{"engineer_id": "e1", "skills": ["core"], "max_shifts": 1}],
                    "shifts": [{"shift_id": "s1", "slot_index": 0, "timezone": "amer", "required_skills": ["core"]}],
                }
            )

        # Valid-but-infeasible scenario (no engineer has required skill) returns solved=False cleanly.
        infeasible = RosterScenario(
            name="missing_skill_roster",
            engineers=(EngineerSpec("e1", ("core",), max_shifts=2, preferred_timezones=("amer",)),),
            shifts=(ShiftSpec("s1", 0, "amer", ("core", "quantum"), "critical"),),
            min_slot_gap=2,
        )
        rep = plan_single_roster(infeasible)
        self.assertFalse(rep["controllers"]["tot_dfs_value"]["solved"])
        self.assertFalse(rep["controllers"]["tot_bfs_vote"]["solved"])


class TestIsolationDeterminismAndBenchmarks(unittest.TestCase):
    """Deep copy isolation, PYTHONHASHSEED determinism, CLI, and benchmark harness checks."""

    def test_deep_copy_isolation_across_inputs_and_outputs(self) -> None:
        # Direct verification of deep_snapshot so mutating it to identity fails tests.
        nested = {"outer": [{"inner": [1, 2], "meta": {"tag": "a"}}]}
        cloned = deep_snapshot(nested)
        self.assertIsNot(cloned, nested)
        self.assertIsNot(cloned["outer"], nested["outer"])
        self.assertIsNot(cloned["outer"][0]["inner"], nested["outer"][0]["inner"])
        cloned["outer"][0]["inner"].append(999)
        cloned["outer"][0]["meta"]["tag"] = "mutated"
        self.assertEqual(nested["outer"][0]["inner"], [1, 2])
        self.assertEqual(nested["outer"][0]["meta"]["tag"], "a")

        # Mutable nested dict input passed to use cases is never modified and outputs stay isolated.
        rollout_dict = {
            "name": "iso_rollout",
            "max_window_min": 40,
            "max_risk_budget": 12,
            "steps": [
                {"step_id": "a", "service": "s1", "duration_min": 5, "risk_points": 1, "depends_on": []},
                {"step_id": "b", "service": "s2", "duration_min": 5, "risk_points": 2, "depends_on": ["a"]},
            ],
        }
        rollout_orig = copy.deepcopy(rollout_dict)
        r1 = plan_single_rollout(rollout_dict, seed=7)
        self.assertEqual(rollout_dict, rollout_orig)
        r1_snapshot = copy.deepcopy(r1)
        r1["controllers"]["tot_dfs"]["plan"].append("CORRUPTED")
        rollout_dict["steps"][0]["depends_on"].append("MUTATED")
        r2 = plan_single_rollout(rollout_orig, seed=7)
        self.assertEqual(r2, r1_snapshot)

        # Repeated run_all_use_cases isolation + determinism.
        a1 = run_all_use_cases(seed=42)
        a1_copy = copy.deepcopy(a1)
        a1["use_cases"][0]["metrics"]["tot_dfs_solved"] = -999
        a1["use_cases"][1]["result"]["scenarios"][0]["controllers"]["tot_dfs_value"]["assignments"]["x"] = "bad"
        a1["use_cases"][2]["result"]["scenarios"][0]["controllers"]["tot_dfs_value"]["assignments"]["y"] = "bad"
        a2 = run_all_use_cases(seed=42)
        self.assertEqual(a2, a1_copy)

    def test_pythonhashseed_determinism_and_ascii_safe_cli(self) -> None:
        p1 = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_clean_offline_env(hash_seed="1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        p2 = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_clean_offline_env(hash_seed="42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        self.assertEqual(p1.stdout, p2.stdout)
        parsed = json.loads(p1.stdout)
        self.assertEqual(len(parsed["use_cases"]), 3)
        self.assertEqual(
            [u["slug"] for u in parsed["use_cases"]],
            [ROLLOUT_SLUG, CLOUD_SLUG, ROSTER_SLUG],
        )

        # Human CLI output must encode cleanly in cp437 (Windows legacy terminal safety).
        p_human = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_clean_offline_env(hash_seed="1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        p_human.stdout.encode("cp437")
        self.assertIn("release_rollout_planner", p_human.stdout)
        self.assertIn("cloud_failover_packer", p_human.stdout)
        self.assertIn("oncall_roster_scheduler", p_human.stdout)

        # --only selector works cleanly.
        p_only = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--only", CLOUD_SLUG],
            cwd=str(REPO_ROOT),
            env=_clean_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        only_data = json.loads(p_only.stdout)
        self.assertEqual([u["slug"] for u in only_data["use_cases"]], [CLOUD_SLUG])

    def test_benchmark_harness_schema_timings_determinism_and_cli(self) -> None:
        # Verify _measure_peak_memory_kb subtracts baseline when tracemalloc is already active.
        tracemalloc.start()
        try:
            pre_alloc = bytearray(600 * 1024)
            delta_kb = _measure_peak_memory_kb(lambda: [1, 2, 3])
            self.assertLess(delta_kb, 100.0)
            self.assertEqual(len(pre_alloc), 600 * 1024)
        finally:
            tracemalloc.stop()

        b1 = run_benchmarks(runs=3, seed=42)
        b2 = run_benchmarks(runs=3, seed=42)
        self.assertEqual(b1["runs"], 3)
        self.assertEqual(b1["seed"], 42)
        self.assertEqual(len(b1["benchmarks"]), len(USE_CASE_REGISTRY))

        expected_slugs = {ROLLOUT_SLUG, CLOUD_SLUG, ROSTER_SLUG}
        seen_slugs = set()
        for entry1, entry2 in zip(b1["benchmarks"], b2["benchmarks"], strict=True):
            seen_slugs.add(entry1["slug"])
            self.assertEqual(entry1["runs"], 3)
            for key in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb"):
                val = entry1[key]
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(val))
                self.assertGreater(val, 0.0)
            self.assertGreaterEqual(entry1["p95_ms"], entry1["p50_ms"])
            self.assertAlmostEqual(
                entry1["ops_per_sec"],
                round(1000.0 / entry1["mean_ms"], 2),
                delta=max(1.0, 0.02 * entry1["ops_per_sec"]),
            )
            # Deterministic quality_metrics must match identically across calls.
            self.assertEqual(entry1["quality_metrics"], entry2["quality_metrics"])
            qm = entry1["quality_metrics"]
            self.assertEqual(qm["greedy_cot_solved"], 0)
            self.assertEqual(qm["tot_dfs_verified"], qm["scenarios_total"])
            self.assertGreater(qm["tot_dfs_total_backtracks"], 0)
            self.assertEqual(len(entry1["scaling"]), 3)
            for sc in entry1["scaling"]:
                self.assertGreater(sc["mean_ms"], 0.0)
                self.assertGreater(sc["p50_ms"], 0.0)
                self.assertGreater(sc["p95_ms"], 0.0)
                self.assertGreaterEqual(sc["p95_ms"], sc["p50_ms"])
        self.assertEqual(seen_slugs, expected_slugs)

        # CLI --json under -W error across PYTHONHASHSEED=1 vs 42 produces identical quality_metrics
        # and zero runpy RuntimeWarnings.
        c1 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "2",
                "--seed",
                "19",
            ],
            cwd=str(REPO_ROOT),
            env=_clean_offline_env(hash_seed="1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        c2 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "2",
                "--seed",
                "19",
            ],
            cwd=str(REPO_ROOT),
            env=_clean_offline_env(hash_seed="42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        self.assertEqual(c1.stderr, "")
        self.assertEqual(c2.stderr, "")
        j1 = json.loads(c1.stdout)
        j2 = json.loads(c2.stdout)
        self.assertEqual(
            [x["quality_metrics"] for x in j1["benchmarks"]],
            [x["quality_metrics"] for x in j2["benchmarks"]],
        )

        # Human CLI output is cp437 safe and warning-free under -W error.
        ch = subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                "-m",
                "benchmarks.bench_use_cases",
                "--runs",
                "2",
                "--seed",
                "19",
            ],
            cwd=str(REPO_ROOT),
            env=_clean_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        self.assertEqual(ch.stderr, "")
        ch.stdout.encode("cp437")

        # Invalid runs rejected cleanly.
        with self.assertRaises(ValueError):
            run_benchmarks(runs=0)
        with self.assertRaises(ValueError):
            run_benchmarks(runs=True)  # type: ignore[arg-type]
        bad_cli = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "0"],
            cwd=str(REPO_ROOT),
            env=_clean_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertNotEqual(bad_cli.returncode, 0)


if __name__ == "__main__":
    unittest.main()
