# Deliberate Tree-of-Thoughts Search with BFS and DFS Controllers

Modular Python standard-library implementation of the **Tree of Thoughts (`ToT`)** reasoning architecture decoupling **thought decomposition**, **`sample` / `propose` generators**, **`value` / `vote` state evaluators**, and **`ToT-BFS` / `ToT-DFS` search controllers**.

- **Reference Paper**: Shunyu Yao, Dian Yu, Jeffrey Zhao, Izhak Shafran, Thomas L. Griffiths, Yuan Cao, Karthik Narasimhan (2023), *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*.
- **Upstream Links**: [arXiv:2305.10601](https://arxiv.org/abs/2305.10601) | [HTML Version (2305.10601v1)](https://arxiv.org/html/2305.10601v1)

---

## Problem Statement

Standard left-to-right autoregressive generation (`IO` prompting and single-path greedy `CoT`) commits irrevocably to early tokens. On non-monotonic combinatorial planning tasks—such as hard **Game of 24** arithmetic puzzles requiring intermediate rational fractions ($`(1,5,5,5)`$ via $`5 \times (5 - 1/5) = 24`$, or $`(3,3,8,8)`$ via $`8 \div (3 - 8/3) = 24`$) and **Mini-Crossword** grids where locally plausible clue synonyms induce perpendicular dead-ends—single-path decoding gets trapped because it lacks lookahead evaluation and backtracking.

**Tree of Thoughts (`ToT`)** casts problem solving as deliberate search over a tree of coherent intermediate reasoning units ("thoughts"), combining candidate generation with lookahead state evaluation and systematic breadth-first or depth-first exploration.

---

## Four-Axis Tree-of-Thoughts Architecture

Following Section 3 of [arXiv:2305.10601](https://arxiv.org/abs/2305.10601) ([HTML](https://arxiv.org/html/2305.10601v1)), `thought_tree` explicitly decouples four orthogonal axes:

1. **Thought Decomposition (`ThoughtState`, `ThoughtTask`)**  
   Decomposes reasoning trajectories into immutable states $`s = [x, z_1, \dots, z_i]`$ pairing the problem input $`x`$, the ordered prefix of coherent intermediate thoughts $`(z_1, \dots, z_i)`$, and a domain payload (e.g., exact `fractions.Fraction` multisets with parenthesized sub-expressions in `GameOf24Task`, or partial character grids and slot assignments in `MiniCrosswordTask`).
2. **Candidate Thought Generation (`SampleGenerator`, `ProposeGenerator`)**  
   - **`SampleGenerator` (`sample`)**: draws $`k`$ i.i.d. continuations $`z^{(j)} \sim p(z_{i+1} \mid s)`$ for $`j = 1, \dots, k`$.
   - **`ProposeGenerator` (`propose`)**: produces distinct candidate thoughts $`[z^{(1)}, \dots, z^{(m)}] \sim p_{\mathrm{propose}}(\cdot \mid s)`$ sequentially from a single shared context to avoid duplication in constrained spaces.
3. **State Evaluation (`ValueEvaluator`, `VoteEvaluator`)**  
   - **`ValueEvaluator` (`value`)**: evaluates each state $`s`$ independently via lookahead feasibility ratings (`sure`, `maybe`, `impossible`) mapped to numerical values (`{"sure": 20.0, "maybe": 1.0, "impossible": 0.001}`) and aggregated across evaluation passes.
   - **`VoteEvaluator` (`vote`)**: evaluates a frontier $`S = \{s_1, \dots, s_m\}`$ comparatively across candidate states via multi-round ballots.
4. **Search Controllers (`ToTBFSController`, `ToTDFSController`, `GreedySinglePathController`)**  
   - **`ToTBFSController` (`ToT-BFS`)**: maintains the top-$`b`$ (`beam_width`) frontier states at each depth step $`t = 1, \dots, T`$.
   - **`ToTDFSController` (`ToT-DFS`)**: explores the highest-rated branch first up to depth $`T`$, immediately pruning subtrees whose score falls below `prune_threshold` ($`v_{\text{th}}`$, e.g. `impossible`) without expanding children, and backtracking cleanly to parent alternatives within an explicit `max_steps` node-expansion budget.
   - **`GreedySinglePathController` (`IO` / `CoT`)**: left-to-right single-path baseline without lookahead evaluation or backtracking.

![Tree of Thoughts decomposes a problem, generates and evaluates states, then searches for a verified answer.](docs/architecture.svg)

---

## CODE MAP

| File | Responsibility |
| :--- | :--- |
| `thought_tree/__init__.py` | Public package exports across interfaces, search controllers, tasks, and LLM adapters. |
| `thought_tree/interfaces.py` | Abstract contracts and core types: `ThoughtState`, `ThoughtTask`, `ThoughtGenerator` (`SampleGenerator`, `ProposeGenerator`), `StateEvaluator` (`ValueEvaluator`, `VoteEvaluator`), `TraceEntry`, and `SearchResult`. |
| `thought_tree/search.py` | `ToTBFSController` (`beam_width=b`), `ToTDFSController` (`prune_threshold=v_th`, `max_steps`), and `GreedySinglePathController` (`IO`/`CoT` comparator) with full diagnostic traces and pruning/backtracking counters. |
| `thought_tree/tasks.py` | Deterministic `GameOf24Task` (exact `fractions.Fraction` reductions, bounded algebraic/anchor lookahead evaluators, independent `ast` multiset & target verifier) and `MiniCrosswordTask` ($`4 \times 4`$ dense & $`5 \times 5`$ blocked word-grid puzzles with perpendicular lookahead conflict detection). |
| `thought_tree/llm_adapter.py` | Zero-dependency `urllib.request` adapters (`OpenAIChatClient`, `AnthropicMessagesClient`, `LLMSampleGenerator`, `LLMProposeGenerator`, `LLMValueEvaluator`, `LLMVoteEvaluator`) with seamless deterministic offline fallback via `resolve_engine`. |
| `thought_tree/cli.py` | Benchmark and custom-puzzle CLI comparing Single-Path `IO` / `CoT` vs `ToT-BFS` and `ToT-DFS`. |
| `thought_tree/__main__.py` | Runnable module entrypoint (`python -m thought_tree`). |
| `tests/__init__.py` | Test package marker. |
| `tests/test_thought_tree.py` | End-to-end `unittest` suite covering hard Game-of-24 targets with independent rational AST verification, DFS pruning & sibling backtracking invariants, `Value`/`Vote` & `Sample`/`Propose` parity, Mini-Crossword solvers, mocked HTTP LLM adapters, and CLI execution. |
| `tests/test_use_cases.py` | Unit, invariant, lookahead, negative-verifier, deep-copy isolation, `PYTHONHASHSEED` determinism, and benchmark-harness tests for all practical use cases. |
| `use_cases/__init__.py` | Practical use-case registry and `run_all_use_cases` orchestrator. |
| `use_cases/__main__.py` | Runnable module entrypoint (`python -m use_cases [--json] [--seed S] [--only SLUG]`). |
| `use_cases/_validation.py` | Strict input validation and defensive deep-copy helpers shared across use-case modules. |
| `use_cases/release_rollout_planner.py` | `RolloutPlanTask(ThoughtTask)` sequencing zero-downtime service upgrades and schema migrations under dependencies, compatibility locks, quorum cooldowns, deadlines, and risk budgets. |
| `use_cases/cloud_failover_packer.py` | `FailoverPlacementTask(ThoughtTask)` placing CPU/RAM/GPU services across cloud regions under eligibility, anti-affinity, monthly cost budgets, and exact N+1 failover evacuation rules. |
| `use_cases/oncall_roster_scheduler.py` | `OnCallRosterTask(ThoughtTask)` building global follow-the-sun on-call shift rosters under skill requirements, blackouts, rest-gap cooldowns, shift caps, and interval-packing Hall-capacity lookahead. |
| `benchmarks/__init__.py` | Benchmark package exports (`run_benchmarks`). |
| `benchmarks/bench_use_cases.py` | Offline wall-clock (`time.perf_counter`), isolated `tracemalloc` peak-memory, scaling, and solution-quality benchmark runner (`python -m benchmarks.bench_use_cases`). |

---

## Run & Test Instructions

No third-party packages are required (Python 3.10+ standard library only).

### 1. Run the Default Benchmark Suite

```bash
python -m thought_tree
```

Run custom Game-of-24 numbers or switch generator/evaluator axes:

```bash
python -m thought_tree --numbers "4 9 10 13" --beam-width 5 --generator propose --evaluator value
python -m thought_tree --numbers "3 3 8 8" --beam-width 5 --generator sample --evaluator vote
```

### 2. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

### 3. Optional Environment-Variable LLM Adapter

By default, `thought_tree` executes deterministically offline using its symbolic and bounded-lookahead heuristic engines. To route thought generation and state evaluation through a live HTTP completion endpoint using Python's standard-library `urllib.request`, export either OpenAI or Anthropic credentials and pass `--use-env-llm`:

```bash
# OpenAI-compatible Chat Completions endpoint
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"
python -m thought_tree --numbers "4 9 10 13" --use-env-llm

# Anthropic Messages endpoint (requires explicit ANTHROPIC_MODEL)
export ANTHROPIC_API_KEY="sk-ant-..."
export ANTHROPIC_MODEL="<your-provider-model-id>"
python -m thought_tree --numbers "4 9 10 13" --use-env-llm
```

---

## Practical Use Cases

Beyond the reference arithmetic and crossword puzzles, `use_cases/` provides three standalone operational engineering workflows implemented directly as `ThoughtTask` subclasses exercising `ThoughtState`, `ProposeGenerator`, `SampleGenerator`, `ValueEvaluator`, `VoteEvaluator`, `ToTBFSController`, `ToTDFSController`, and `GreedySinglePathController` completely offline:

1. **Zero-Downtime Multi-Service Rollout & Schema Migration Planner (`use_cases/release_rollout_planner.py`)**  
   Implements `RolloutPlanTask(ThoughtTask)` to sequence interdependent microservice upgrades and database migrations across three realistic release portfolios (`payments_ledger_migration`, `k8s_control_plane_upgrade`, `event_bus_schema_cutover`). Natural low-risk-first greedy planning (`GreedySinglePathController`) misses per-step deadlines, trips compatibility locks (`forbids_after`), or hits quorum cooldown deadlocks (`cooldown_peers`) under global `max_window_min` and `max_risk_budget` manifest guardrails, failing `0/3`. `ToTBFSController` (with both `ValueEvaluator` and `VoteEvaluator`) and `ToTDFSController` pair proposals with admissible critical-path and lock lookahead, pruning doomed subtrees early, backtracking when needed, and independently verifying `3/3` rollout plans via `verify_rollout_plan`.
2. **Multi-Region Cloud Workload Placement & N+1 Failover Planner (`use_cases/cloud_failover_packer.py`)**  
   Implements `FailoverPlacementTask(ThoughtTask)` to assign heterogeneous CPU/RAM/GPU workloads across 3-region and 4-region footprints (`saas_core_3region`, `global_ai_platform_4region`, `enterprise_mesh_4region`) under residency eligibility, steady-state anti-affinity, monthly cost ceilings, and exact N+1 single-region evacuation survival. Cost-first greedy placement crowds scarce GPU hubs with CPU-only batch jobs (`0/3`), whereas `ToTBFSController` (with both `ValueEvaluator` and comparative `VoteEvaluator`, plus `SampleGenerator`) and `ToTDFSController` prune infeasible capacity/failover branches and verify `3/3` N+1-compliant placements via `verify_placement_plan`.
3. **Follow-the-Sun On-Call Shift & Skill-Coverage Roster Planner (`use_cases/oncall_roster_scheduler.py`)**  
   Implements `OnCallRosterTask(ThoughtTask)` to schedule global multi-day on-call shifts (`weekly_platform_oncall`, `peak_launch_coverage`, `follow_the_sun_global`) subject to specialty skill coverage (`db`, `sec`, `net`), availability blackouts, mandatory rest-gap cooldowns (`min_slot_gap`), per-engineer shift caps, and out-of-timezone fatigue limits. Chronological fair-greedy assignment burns scarce specialists on early generalist shifts (`0/3`), whereas `ToTBFSController` and `ToTDFSController` use exact interval-packing Hall-capacity lookahead to verify `3/3` fatigue-safe rosters via `verify_roster_plan`.

Run all practical use cases (human-readable report or structured JSON):

```bash
python -m use_cases
python -m use_cases --json --seed 42
python -m use_cases --only cloud_failover_packer
```

---

## Benchmarks

`benchmarks/bench_use_cases.py` measures per-portfolio execution latency with `time.perf_counter()` (strictly excluding fixture construction from timed loops), isolates peak heap memory in a separate `tracemalloc` pass, compares symmetric `GreedySinglePathController("cot")` baselines against `ToTBFSController` and `ToTDFSController`, and reports per-scenario scaling across workload sizes.

```bash
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json --runs 20 --seed 42
```

Measured locally on Python 3.13 (Windows x86_64, `--runs 20 --seed 42`, offline deterministic execution):

| Use Case | Primary Controller | Mean (ms) | P50 (ms) | P95 (ms) | Ops/s | Peak Memory (KB) | ToT-BFS Mean (ms) | Greedy CoT Solved | ToT Verified | DFS Pruned / Backtracks |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `release_rollout_planner` | `ToT-DFS (propose + value)` | 1.65 | 1.62 | 1.83 | 606.9 | 63.4 | 3.18 | 0/3 | 3/3 | 29 / 2 |
| `cloud_failover_packer` | `ToT-DFS (propose + value)` | 13.15 | 13.07 | 13.36 | 76.1 | 240.9 | 64.66 | 0/3 | 3/3 | 8 / 10 |
| `oncall_roster_scheduler` | `ToT-DFS (propose + value)` | 19.05 | 18.60 | 20.20 | 52.5 | 113.0 | 61.67 | 0/3 | 3/3 | 26 / 15 |

*Notes*: Timings reflect wall-clock milliseconds per 3-scenario portfolio on a single CPU thread and vary with host hardware, while `quality_metrics` (solved counts, independent verification counts, node expansions, pruned branches, backtracks, placement cost, and timezone match rates) are 100% deterministic for a given `--seed` across runs and `PYTHONHASHSEED` values. While single-path `GreedySinglePathController("cot")` runs in `0.11-0.20 ms` per portfolio, it fails all `0/3` non-monotonic scenarios in every domain, whereas lookahead-guided `ToT-DFS` verifies `3/3` solutions in `1.65-19.05 ms` and `ToT-BFS` verifies `3/3` solutions in `3.18-64.66 ms` (`ToT-BFS (propose + value)` on rollout; `ToT-BFS (propose + vote)` on cloud placement and on-call rostering).
