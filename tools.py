"""Tool actions for the PLE harness: spec, local executor, WS executor.

The model-facing tool set mirrors the competition protocol actions
(exec / read_file / write_file / http) plus a harness-level `finish`
tool the loop intercepts (it never reaches an executor).

Two executors implement the same `ToolExecutor` protocol:
- `LocalToolExecutor` runs actions in a local sandbox directory — the
  offline development/test path, no evaluator needed.
- `WebSocketToolExecutor` forwards actions to the evaluator over the
  task WebSocket via taskbridge frames (Stage-2 path).
"""

from __future__ import annotations

import asyncio
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from model import FINISH_TOOL, ToolCall

# Tool results are fed back into the model context; cap them so one huge
# file dump cannot blow the context window.
OUTPUT_LIMIT = 20_000
EXEC_TIMEOUT_DEFAULT = 120.0
EXEC_TIMEOUT_MAX = 1800.0


def _cap(text: str, limit: int = OUTPUT_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more chars]"


# OpenAI-style function specs handed to the model each turn.
TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "exec",
            "description": "Run a shell command in the task workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "number", "description": "Seconds (optional)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the task workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a text file into the task workspace (creates parent dirs).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http",
            "description": "HTTP request (task-local MCP servers in the real protocol).",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string", "default": "GET"},
                    "url": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": FINISH_TOOL,
            "description": "Declare the task complete; deliverables are then verified.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": [],
            },
        },
    },
]


@dataclass
class ToolResult:
    ok: bool
    output: str = ""
    error: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def for_model(self) -> str:
        """Text form fed back to the model as the tool result."""
        if self.ok:
            return self.output
        return f"ERROR: {self.error or 'tool failed'}\n{self.output}".strip()


@runtime_checkable
class ToolExecutor(Protocol):
    async def execute(self, call: ToolCall) -> ToolResult:
        ...


class LocalToolExecutor:
    """Executes tool actions inside a local sandbox directory.

    All file paths are confined to `root` (path escapes are refused) and
    shell commands run with `root` as the working directory.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, path: str) -> Path:
        candidate = (self.root / path).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise PermissionError(f"path escapes workspace: {path!r}")
        return candidate

    async def execute(self, call: ToolCall) -> ToolResult:
        try:
            handler = getattr(self, f"_do_{call.name}", None)
            if handler is None:
                return ToolResult(ok=False, error=f"unknown tool: {call.name}")
            return await handler(call.arguments)
        except PermissionError as exc:
            return ToolResult(ok=False, error=str(exc))
        except Exception as exc:  # executors report, never raise
            return ToolResult(ok=False, error=f"{type(exc).__name__}: {exc}")

    async def _do_exec(self, args: dict[str, Any]) -> ToolResult:
        command = str(args.get("command", ""))
        if not command:
            return ToolResult(ok=False, error="exec needs a 'command'")
        timeout = min(float(args.get("timeout", EXEC_TIMEOUT_DEFAULT)), EXEC_TIMEOUT_MAX)
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(self.root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return ToolResult(ok=False, error=f"command timed out after {timeout:.0f}s")
        text = out.decode("utf-8", errors="replace")
        return ToolResult(
            ok=proc.returncode == 0,
            output=_cap(text),
            error=None if proc.returncode == 0 else f"exit code {proc.returncode}",
            data={"returncode": proc.returncode},
        )

    async def _do_read_file(self, args: dict[str, Any]) -> ToolResult:
        path = self._resolve(str(args.get("path", "")))
        if not path.is_file():
            return ToolResult(ok=False, error=f"no such file: {args.get('path')}")
        text = await asyncio.to_thread(path.read_text, encoding="utf-8", errors="replace")
        return ToolResult(ok=True, output=_cap(text), data={"bytes": path.stat().st_size})

    async def _do_write_file(self, args: dict[str, Any]) -> ToolResult:
        path = self._resolve(str(args.get("path", "")))
        content = str(args.get("content", ""))
        await asyncio.to_thread(path.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(path.write_text, content, encoding="utf-8")
        return ToolResult(
            ok=True,
            output=f"wrote {len(content)} chars to {args.get('path')}",
            data={"bytes": len(content.encode('utf-8'))},
        )

    async def _do_http(self, args: dict[str, Any]) -> ToolResult:
        url = str(args.get("url", ""))
        if not url.startswith(("http://", "https://")):
            return ToolResult(ok=False, error=f"unsupported URL: {url!r}")
        method = str(args.get("method", "GET")).upper()
        body = args.get("body")
        request = urllib.request.Request(
            url,
            method=method,
            data=body.encode("utf-8") if isinstance(body, str) else None,
        )

        def _send() -> tuple[int, str]:
            try:
                with urllib.request.urlopen(request, timeout=30) as resp:
                    return resp.status, resp.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as exc:  # a response, not a failure
                return exc.code, exc.read().decode("utf-8", errors="replace")

        status, text = await asyncio.to_thread(_send)
        return ToolResult(
            ok=200 <= status < 300,
            output=_cap(text),
            error=None if 200 <= status < 300 else f"HTTP {status}",
            data={"status": status},
        )


class WebSocketToolExecutor:
    """Forwards tool actions to the evaluator over the task WebSocket.

    Sends one action frame per call and awaits the result frame with the
    matching id. Frames that are not the awaited result are skipped —
    except `cancel`, which ends the wait with an error result (the
    protocol keeps the socket open briefly so the harness can still
    send its final `done`). Large write_file payloads are sent as
    several append chunks (see taskbridge.split_write).
    """

    def __init__(self, ws: Any, timeout: float = 900.0):
        self._ws = ws
        self._timeout = timeout
        self._counter = 0

    async def _roundtrip(self, frame: str, call_id: str) -> ToolResult:
        import taskbridge  # deferred: keeps the wire format in one module

        await self._ws.send(frame)
        deadline = asyncio.get_running_loop().time() + self._timeout
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return ToolResult(ok=False, error=f"no result for {call_id} in time")
            raw = await asyncio.wait_for(self._ws.recv(), timeout=remaining)
            msg = taskbridge.decode_message(raw)
            if taskbridge.is_cancel(msg):
                return ToolResult(
                    ok=False,
                    error=f"cancelled by evaluator: {msg.get('reason') or 'timeout'}",
                )
            if taskbridge.is_result(msg) and msg.get("id") == call_id:
                return taskbridge.result_from_message(msg)
            # Not our result (a note or a stray frame): keep waiting.

    async def execute(self, call: ToolCall) -> ToolResult:
        import taskbridge  # deferred: keeps the wire format in one module

        try:
            parts = taskbridge.split_write(call)
            result: ToolResult | None = None
            for i, part in enumerate(parts):
                self._counter += 1
                call_id = f"a{self._counter}"
                frame = taskbridge.encode_action(call_id, part)
                result = await self._roundtrip(frame, call_id)
                if not result.ok:
                    if len(parts) > 1:
                        result.error = (
                            f"write_file chunk {i + 1}/{len(parts)} failed: "
                            f"{result.error or 'unknown error'}"
                        )
                    return result
            assert result is not None  # split_write always yields >= 1 part
            return result
        except Exception as exc:
            return ToolResult(
                ok=False, error=f"protocol failure: {type(exc).__name__}: {exc}"
            )
