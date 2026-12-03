"""Pluggable model endpoint for the PLE harness.

The harness loop talks to a `Model` — anything with an async
`complete(messages, tools) -> ModelResponse`. Two implementations:

- `StubModel`   — deterministic, offline, no network and no API key. Default.
                  Used for local development and unit tests so the whole loop
                  runs end-to-end with zero external services.
- `HTTPModel`   — OpenAI-compatible chat-completions client (stdlib urllib).
                  Configured purely through environment variables, matching
                  how the Stage-2 evaluator proxy injects the endpoint:
                      MODEL_BASE_URL / OPENAI_BASE_URL   base URL
                      MODEL_API_KEY  / OPENAI_API_KEY    key (if any)
                      MODEL_NAME                         model id
                  (ANTHROPIC_BASE_URL / GOOGLE_GEMINI_BASE_URL are honoured
                  as base-URL fallbacks; the request shape stays
                  OpenAI-compatible, which the proxy endpoints accept.)

Selection: `get_model()` reads HARNESS_MODEL — "stub" (default) or "http".
"""

from __future__ import annotations

import asyncio
import json
import os
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

# Tool name the model uses to declare the task finished. The loop also
# accepts ModelResponse.done; `finish` exists so tool-calling models have
# an explicit way to end the turn sequence.
FINISH_TOOL = "finish"


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelResponse:
    tool_calls: list[ToolCall] = field(default_factory=list)
    text: str = ""
    done: bool = False  # model considers the task complete
    usage: dict[str, int] = field(default_factory=dict)  # prompt/completion tokens
    raw: Any = None


@runtime_checkable
class Model(Protocol):
    name: str

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelResponse:
        ...


class StubModel:
    """Deterministic offline model.

    Behaviour is driven by a *script*: a list of turns. Each turn is either
    a ModelResponse or a callable `(messages, turn_index) -> ModelResponse`.
    Turns are consumed in order; when the script runs out, the stub returns
    a `done` response (or, with cycle=True, repeats the last turn forever —
    used to test the loop's step/budget clamps).

    With no script, a generic 3-turn plan runs against any task: inspect the
    workspace, write a placeholder deliverable, finish.
    """

    name = "stub"

    def __init__(
        self,
        script: list[ModelResponse | Callable[..., ModelResponse]] | None = None,
        *,
        cycle: bool = False,
        fail_at: int | None = None,
    ):
        self._script = list(script) if script is not None else self._default_script()
        self._cycle = cycle
        self._fail_at = fail_at
        self.turns_taken = 0

    @staticmethod
    def _default_script() -> list[ModelResponse]:
        return [
            ModelResponse(
                text="Plan: inspect the workspace, write the deliverable, verify, finish.",
                tool_calls=[ToolCall("exec", {"command": "pwd && ls -la"})],
            ),
            ModelResponse(
                text="Writing a placeholder deliverable.",
                tool_calls=[
                    ToolCall(
                        "write_file",
                        {"path": "output.txt", "content": "stub deliverable\n"},
                    )
                ],
            ),
            ModelResponse(text="Deliverable written; task complete.", done=True),
        ]

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelResponse:
        turn = self.turns_taken
        self.turns_taken += 1
        if self._fail_at is not None and turn == self._fail_at:
            raise RuntimeError(f"stub model configured to fail at turn {turn}")
        if turn < len(self._script):
            item = self._script[turn]
        elif self._cycle and self._script:
            item = self._script[-1]
        else:
            return ModelResponse(text="Script exhausted; finishing.", done=True)
        if callable(item):
            return item(messages, turn)
        return item


class HTTPModel:
    """OpenAI-compatible chat-completions model over stdlib urllib."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 600.0,
    ):
        self.name = model
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._timeout = timeout

    @classmethod
    def from_env(cls) -> "HTTPModel":
        base_url = (
            os.environ.get("MODEL_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("ANTHROPIC_BASE_URL")
            or os.environ.get("GOOGLE_GEMINI_BASE_URL")
        )
        if not base_url:
            raise RuntimeError(
                "HTTPModel needs a base URL: set MODEL_BASE_URL (or OPENAI_BASE_URL)"
            )
        model = os.environ.get("MODEL_NAME", "unknown-model")
        api_key = os.environ.get("MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY")
        return cls(base_url=base_url, model=model, api_key=api_key)

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelResponse:
        payload = {
            "model": self._model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        if self._api_key:
            request.add_header("Authorization", f"Bearer {self._api_key}")

        def _send() -> dict[str, Any]:
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        raw = await asyncio.to_thread(_send)
        return self._parse(raw)

    @staticmethod
    def _parse(raw: dict[str, Any]) -> ModelResponse:
        choice = (raw.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        calls: list[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args_raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else dict(args_raw)
            except (ValueError, TypeError):
                args = {"_unparsed": str(args_raw)}
            calls.append(ToolCall(name=str(fn.get("name", "")), arguments=args))
        usage_raw = raw.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "completion_tokens": int(usage_raw.get("completion_tokens", 0)),
        }
        # No tool calls + a stop finish means the model is presenting its
        # final answer — treat as completion and let the loop verify.
        done = not calls and choice.get("finish_reason") in (None, "stop")
        return ModelResponse(
            tool_calls=calls,
            text=str(message.get("content") or ""),
            done=done,
            usage=usage,
            raw=raw,
        )


def get_model() -> Model:
    """Build the configured model. Default: the offline stub."""
    kind = os.environ.get("HARNESS_MODEL", "stub").strip().lower()
    if kind in ("http", "openai", "openai-compatible"):
        return HTTPModel.from_env()
    if kind != "stub":
        raise ValueError(f"unknown HARNESS_MODEL value: {kind!r} (want 'stub' or 'http')")
    return StubModel()
