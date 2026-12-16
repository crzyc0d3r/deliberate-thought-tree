"""Optional stdlib `urllib.request` LLM adapters and offline fallback factory.

Provides zero-dependency HTTP adapters for OpenAI (`OPENAI_API_KEY`) and
Anthropic (`ANTHROPIC_API_KEY` + `ANTHROPIC_MODEL`) implementing the same
`SampleGenerator`, `ProposeGenerator`, `ValueEvaluator`, and `VoteEvaluator`
contracts as the deterministic offline task engines.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping, Sequence
import json
import os
import random
import re
import urllib.error
import urllib.request
from typing import Literal

from thought_tree.interfaces import (
    ProposeGenerator,
    SampleGenerator,
    StateEvaluator,
    ThoughtGenerator,
    ThoughtState,
    ThoughtTask,
    ValueEvaluator,
    VoteEvaluator,
    normalize_rating_label,
)


class LLMAdapterError(RuntimeError):
    """Raised when an HTTP completion request fails or returns malformed JSON."""


class TextCompletionClient(ABC):
    """Minimal synchronous text-completion transport contract."""

    provider_name: str

    @abstractmethod
    def complete(self, prompt: str, temperature: float = 0.7) -> str:
        """Return completion text for `prompt`."""


class OpenAIChatClient(TextCompletionClient):
    """Stdlib `urllib.request` client for OpenAI-compatible chat completions."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        resolved_key = (api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")).strip()
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAIChatClient")
        self.api_key = resolved_key
        self.model = (model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")).strip()
        self.base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions")
        ).strip()
        self.timeout_seconds = timeout_seconds

    def complete(self, prompt: str, temperature: float = 0.7) -> str:
        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise LLMAdapterError(f"OpenAI HTTP request failed: {exc}") from exc

        try:
            parsed = json.loads(raw)
            content = parsed["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMAdapterError(f"Malformed OpenAI response payload: {raw!r}") from exc
        return str(content)


class AnthropicMessagesClient(TextCompletionClient):
    """Stdlib `urllib.request` client for the Anthropic Messages API."""

    provider_name = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 512,
        timeout_seconds: float = 30.0,
    ) -> None:
        resolved_key = (
            api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        ).strip()
        if not resolved_key:
            raise ValueError("ANTHROPIC_API_KEY is required for AnthropicMessagesClient")
        resolved_model = (
            model if model is not None else os.environ.get("ANTHROPIC_MODEL", "")
        ).strip()
        if not resolved_model:
            raise ValueError(
                "ANTHROPIC_MODEL environment variable must be set when using AnthropicMessagesClient"
            )
        self.api_key = resolved_key
        self.model = resolved_model
        self.base_url = (
            base_url
            or os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1/messages")
        ).strip()
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds

    def complete(self, prompt: str, temperature: float = 0.7) -> str:
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url,
            data=body,
            method="POST",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise LLMAdapterError(f"Anthropic HTTP request failed: {exc}") from exc

        try:
            parsed = json.loads(raw)
            blocks = parsed["content"]
            texts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict)]
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise LLMAdapterError(f"Malformed Anthropic response payload: {raw!r}") from exc
        return "\n".join(texts).strip()


def _strip_bullet_prefix(line: str) -> str:
    cleaned = line.strip()
    cleaned = re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", cleaned)
    return cleaned.strip()


class LLMSampleGenerator(SampleGenerator):
    """LLM-backed i.i.d. thought sampler (`z^(j) ~ p_theta(z_{i+1} | s)`)."""

    def __init__(
        self,
        task: ThoughtTask,
        client: TextCompletionClient,
        num_samples: int = 5,
        temperature: float = 0.7,
        deduplicate: bool = False,
    ) -> None:
        self.task = task
        self.client = client
        self.temperature = temperature

        def sampler(state: ThoughtState, _rng: random.Random) -> ThoughtState | None:
            prompt = (
                "Propose exactly ONE valid next intermediate reasoning step for the state below.\n"
                "Output only the step on a single line (for arithmetic: 'a op b = c'; "
                "for crossword: 'SLOT: WORD').\n\n"
                f"{task.format_state(state)}\n"
                "Next step:"
            )
            completion = client.complete(prompt, temperature=temperature)
            for raw_line in completion.splitlines():
                candidate_line = _strip_bullet_prefix(raw_line)
                if not candidate_line:
                    continue
                next_state = task.apply_thought(state, candidate_line)
                if next_state is not None:
                    return next_state
            return None

        super().__init__(
            sampler=sampler,
            num_samples=num_samples,
            seed=0,
            deduplicate=deduplicate,
            key_fn=task.state_key,
        )


class LLMProposeGenerator(ProposeGenerator):
    """LLM-backed single-context sequential multi-proposal generator."""

    def __init__(
        self,
        task: ThoughtTask,
        client: TextCompletionClient,
        max_proposals: int = 8,
        temperature: float = 0.2,
    ) -> None:
        self.task = task
        self.client = client
        self.temperature = temperature

        def proposer(state: ThoughtState) -> list[ThoughtState]:
            prompt = (
                f"List up to {max_proposals} distinct valid next intermediate steps "
                "for the state below, one per line.\n"
                "Format arithmetic steps as 'a op b = c' and crossword steps as 'SLOT: WORD'.\n\n"
                f"{task.format_state(state)}\n"
                "Candidate next steps:"
            )
            completion = client.complete(prompt, temperature=temperature)
            results: list[ThoughtState] = []
            seen: set[Hashable] = set()
            for raw_line in completion.splitlines():
                candidate_line = _strip_bullet_prefix(raw_line)
                if not candidate_line:
                    continue
                next_state = task.apply_thought(state, candidate_line)
                if next_state is None:
                    continue
                key = task.state_key(next_state)
                if key in seen:
                    continue
                seen.add(key)
                results.append(next_state)
            return results

        super().__init__(proposer=proposer, max_proposals=max_proposals)


class LLMValueEvaluator(ValueEvaluator):
    """LLM-backed independent state value evaluator (`sure` / `maybe` / `impossible`)."""

    def __init__(
        self,
        task: ThoughtTask,
        client: TextCompletionClient,
        num_evals: int = 3,
        temperature: float = 0.3,
        rating_map: Mapping[str, float] | None = None,
    ) -> None:
        self.task = task
        self.client = client
        self.temperature = temperature

        def judge(state: ThoughtState, _eval_idx: int) -> tuple[str, str]:
            prompt = (
                "Evaluate whether the partial state below can reach a valid complete solution.\n"
                "Reason briefly with 1-step lookahead, then end your final line with exactly "
                "one rating word: sure, maybe, or impossible.\n\n"
                f"{task.format_state(state)}\n"
                "Evaluation:"
            )
            completion = client.complete(prompt, temperature=temperature).strip()
            lines = [ln.strip() for ln in completion.splitlines() if ln.strip()]
            tail = lines[-1] if lines else completion
            label = normalize_rating_label(tail)
            return (label, completion)

        super().__init__(
            judge=judge,
            rating_map=rating_map,
            num_evals=num_evals,
            aggregate="sum",
        )


class LLMVoteEvaluator(VoteEvaluator):
    """LLM-backed comparative frontier vote evaluator across candidate states."""

    _EXPLICIT_CHOICE_RE = re.compile(
        r"(?:best\s+choice\s+is|choice|option)\s*#?\s*(\d+)\b",
        re.IGNORECASE,
    )
    _BARE_INT_RE = re.compile(r"^\s*#?(\d+)\s*[.!]?\s*$")

    def __init__(
        self,
        task: ThoughtTask,
        client: TextCompletionClient,
        num_votes: int = 5,
        temperature: float = 0.5,
    ) -> None:
        self.task = task
        self.client = client
        self.temperature = temperature

        def voter(states: Sequence[ThoughtState], _round_idx: int) -> int:
            if len(states) == 1:
                return 0
            numbered = "\n".join(
                f"Choice {idx + 1}: {task.format_state(st)}"
                for idx, st in enumerate(states)
            )
            prompt = (
                "Compare the candidate partial states below and choose the single most "
                "promising continuation.\n"
                "Conclude your final line with: The best choice is <number>\n\n"
                f"{numbered}\n"
            )
            completion = client.complete(prompt, temperature=temperature).strip()
            matches = self._EXPLICIT_CHOICE_RE.findall(completion)
            for token in reversed(matches):
                chosen_1based = int(token)
                if 1 <= chosen_1based <= len(states):
                    return chosen_1based - 1
            lines = [ln for ln in completion.splitlines() if ln.strip()]
            if lines:
                bare = self._BARE_INT_RE.match(lines[-1])
                if bare is not None:
                    chosen_1based = int(bare.group(1))
                    if 1 <= chosen_1based <= len(states):
                        return chosen_1based - 1
            return -1

        super().__init__(voter=voter, num_votes=num_votes)


def create_client_from_env() -> TextCompletionClient | None:
    """Instantiate an HTTP completion client when API credentials exist in env."""
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return OpenAIChatClient()
    if (
        os.environ.get("ANTHROPIC_API_KEY", "").strip()
        and os.environ.get("ANTHROPIC_MODEL", "").strip()
    ):
        return AnthropicMessagesClient()
    return None


def resolve_engine(
    task: ThoughtTask,
    generator_mode: Literal["propose", "sample"] = "propose",
    evaluator_mode: Literal["value", "vote"] = "value",
    client: TextCompletionClient | None = None,
    use_env_llm: bool = False,
) -> tuple[ThoughtGenerator, StateEvaluator, str]:
    """Build `(generator, evaluator, backend_label)` using LLM client or deterministic engine."""
    active_client = client
    if active_client is None and use_env_llm:
        active_client = create_client_from_env()

    if active_client is not None:
        generator: ThoughtGenerator
        evaluator: StateEvaluator
        if generator_mode == "sample":
            generator = LLMSampleGenerator(task=task, client=active_client)
        else:
            generator = LLMProposeGenerator(task=task, client=active_client)

        if evaluator_mode == "vote":
            evaluator = LLMVoteEvaluator(task=task, client=active_client)
        else:
            evaluator = LLMValueEvaluator(task=task, client=active_client)
        return (generator, evaluator, f"llm:{active_client.provider_name}")

    # Deterministic offline symbolic/heuristic engines on the task itself.
    if generator_mode == "sample" and hasattr(task, "build_sample_generator"):
        generator = getattr(task, "build_sample_generator")()
    elif hasattr(task, "build_propose_generator"):
        generator = getattr(task, "build_propose_generator")()
    else:
        raise TypeError(f"Task {type(task).__name__} does not provide offline generators")

    if evaluator_mode == "vote" and hasattr(task, "build_vote_evaluator"):
        evaluator = getattr(task, "build_vote_evaluator")()
    elif hasattr(task, "build_value_evaluator"):
        evaluator = getattr(task, "build_value_evaluator")()
    else:
        raise TypeError(f"Task {type(task).__name__} does not provide offline evaluators")

    return (generator, evaluator, "deterministic-offline")
