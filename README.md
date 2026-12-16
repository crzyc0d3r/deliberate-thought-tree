# Deliberate Tree-of-Thoughts Search with BFS and DFS Controllers

Modular Python standard-library implementation of the **Tree of Thoughts (`ToT`)** reasoning architecture decoupling **thought decomposition**, **`sample` / `propose` generators**, **`value` / `vote` state evaluators**, and **`ToT-BFS` / `ToT-DFS` search controllers**.

- **Reference Paper**: Shunyu Yao, Dian Yu, Jeffrey Zhao, Izhak Shafran, Thomas L. Griffiths, Yuan Cao, Karthik Narasimhan (2023), *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*.
- **Upstream Links**: [arXiv:2305.10601](https://arxiv.org/abs/2305.10601) | [HTML Version (2305.10601v1)](https://arxiv.org/html/2305.10601v1)

---

## Problem Statement

Standard left-to-right autoregressive generation (`IO` prompting and single-path greedy `CoT`) commits irrevocably to early tokens. On non-monotonic combinatorial planning tasks—such as hard **Game of 24** arithmetic puzzles requiring intermediate rational fractions (`(1, 5, 5, 5)` via `5 * (5 - 1/5) = 24`, or `(3, 3, 8, 8)` via `8 / (3 - 8/3) = 24`) and **Mini-Crossword** grids where locally plausible clue synonyms induce perpendicular dead-ends—single-path decoding gets trapped because it lacks lookahead evaluation and backtracking.

**Tree of Thoughts (`ToT`)** casts problem solving as deliberate search over a tree of coherent intermediate reasoning units ("thoughts"), combining candidate generation with lookahead state evaluation and systematic breadth-first or depth-first exploration.

---

## Four-Axis Tree-of-Thoughts Architecture

Following Section 3 of [arXiv:2305.10601](https://arxiv.org/abs/2305.10601) ([HTML](https://arxiv.org/html/2305.10601v1)), `thought_tree` explicitly decouples four orthogonal axes:

1. **Thought Decomposition (`ThoughtState`, `ThoughtTask`)**  
   Decomposes reasoning trajectories into immutable states $s = [x, z_1, \dots, z_i]$ pairing the problem input $x$, the ordered prefix of coherent intermediate thoughts $z_{1..i}$, and a domain payload (e.g., exact `fractions.Fraction` multisets with parenthesized sub-expressions in `GameOf24Task`, or partial character grids and slot assignments in `MiniCrosswordTask`).
2. **Candidate Thought Generation (`SampleGenerator`, `ProposeGenerator`)**  
   - **`SampleGenerator` (`sample`)**: draws $k$ i.i.d. continuations $z^{(j)} \sim p(z_{i+1} \mid s)$ for $j = 1 \dots k$.
   - **`ProposeGenerator` (`propose`)**: produces distinct candidate thoughts $[z^{(1)}, \dots, z^{(m)}] \sim p_{\text{propose}}(z_{i+1}^{(1..m)} \mid s)$ sequentially from a single shared context to avoid duplication in constrained spaces.
3. **State Evaluation (`ValueEvaluator`, `VoteEvaluator`)**  
   - **`ValueEvaluator` (`value`)**: evaluates each state $s$ independently via lookahead feasibility ratings (`sure`, `maybe`, `impossible`) mapped to numerical values (`{"sure": 20.0, "maybe": 1.0, "impossible": 0.001}`) and aggregated across evaluation passes.
   - **`VoteEvaluator` (`vote`)**: evaluates a frontier $S = \{s_1, \dots, s_m\}$ comparatively across candidate states via multi-round ballots.
4. **Search Controllers (`ToTBFSController`, `ToTDFSController`, `GreedySinglePathController`)**  
   - **`ToTBFSController` (`ToT-BFS`)**: maintains the top-$b$ (`beam_width`) frontier states at each depth step $t = 1 \dots T$.
   - **`ToTDFSController` (`ToT-DFS`)**: explores the highest-rated branch first up to depth $T$, immediately pruning subtrees whose score falls below `prune_threshold` ($v_{\text{th}}$, e.g. `impossible`) without expanding children, and backtracking cleanly to parent alternatives within an explicit `max_steps` node-expansion budget.
   - **`GreedySinglePathController` (`IO` / `CoT`)**: left-to-right single-path baseline without lookahead evaluation or backtracking.

```mermaid
flowchart TD
    Input["Problem Input x"] --> Root["Thought Decomposition: s = [x, z_1..z_i]"]
    Root --> GenChoice{"Thought Generator G(s)"}
    GenChoice --> Sample["SampleGenerator: k i.i.d. draws z^(j) ~ p(z | s)"]
    GenChoice --> Propose["ProposeGenerator: sequential list [z^(1)..z^(m)]"]
    Sample --> EvalChoice{"State Evaluator V(S)"}
    Propose --> EvalChoice
    EvalChoice --> ValueEval["ValueEvaluator: independent sure / maybe / impossible -> scalar"]
    EvalChoice --> VoteEval["VoteEvaluator: comparative frontier ballots across S"]
    ValueEval --> SearchChoice{"Search Controller"}
    VoteEval --> SearchChoice
    SearchChoice --> BFS["ToTBFSController: retain top-b beam frontier across steps t = 1..T"]
    SearchChoice --> DFS["ToTDFSController: prune score < v_th immediately and backtrack within max_steps"]
    BFS --> Verify["Exact Goal Verifier (AST + fractions.Fraction / Grid Constraints)"]
    DFS --> Verify
```

---

## CODE MAP

| File | Responsibility |
| :--- | :--- |
| `thought_tree/__init__.py` | Public package exports across interfaces, search controllers, tasks, and LLM adapters. |
| `thought_tree/interfaces.py` | Abstract contracts and core types: `ThoughtState`, `ThoughtTask`, `ThoughtGenerator` (`SampleGenerator`, `ProposeGenerator`), `StateEvaluator` (`ValueEvaluator`, `VoteEvaluator`), `TraceEntry`, and `SearchResult`. |
| `thought_tree/search.py` | `ToTBFSController` (`beam_width=b`), `ToTDFSController` (`prune_threshold=v_th`, `max_steps`), and `GreedySinglePathController` (`IO`/`CoT` comparator) with full diagnostic traces and pruning/backtracking counters. |
| `thought_tree/tasks.py` | Deterministic `GameOf24Task` (exact `fractions.Fraction` reductions, bounded algebraic/anchor lookahead evaluators, independent `ast` multiset & target verifier) and `MiniCrosswordTask` ($4 \times 4$ dense & $5 \times 5$ blocked word-grid puzzles with perpendicular lookahead conflict detection). |
| `thought_tree/llm_adapter.py` | Zero-dependency `urllib.request` adapters (`OpenAIChatClient`, `AnthropicMessagesClient`, `LLMSampleGenerator`, `LLMProposeGenerator`, `LLMValueEvaluator`, `LLMVoteEvaluator`) with seamless deterministic offline fallback via `resolve_engine`. |
| `thought_tree/cli.py` | Benchmark and custom-puzzle CLI comparing Single-Path `IO` / `CoT` vs `ToT-BFS` and `ToT-DFS`. |
| `thought_tree/__main__.py` | Runnable module entrypoint (`python -m thought_tree`). |
| `tests/__init__.py` | Test package marker. |
| `tests/test_thought_tree.py` | End-to-end `unittest` suite covering hard Game-of-24 targets with independent rational AST verification, DFS pruning & sibling backtracking invariants, `Value`/`Vote` & `Sample`/`Propose` parity, Mini-Crossword solvers, mocked HTTP LLM adapters, and CLI execution. |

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
