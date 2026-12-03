"""The PLE agent harness core: task loop, verification, budget clamp.

Design targets (from the official overview + dev-set failure analysis plan):
- Never die silently: every run ends with a TaskResult of status "done" or
  "error" — ungraded/timed-out tasks score 0.0, and solve() always attempts
  to send the matching final protocol frame.
- Verification loop: before a run may finish, required deliverable files
  from the task spec are checked; missing files are fed back to the model
  and the loop continues instead of completing empty-handed.
- Hard budget clamp: per-task step cap and wall-clock cap (Stage 2 ranks
  on a performance-cost Pareto frontier; cost counts).
- Pluggable model (see model.py): env-configured endpoint, offline stub
  by default. Pluggable tool execution (see tools.py): local sandbox for
  development/tests, WebSocket-to-evaluator for real runs.
- Every run emits a structured trace (see trace.py).

Protocol actions are sent as JSON frames and executed by the evaluator in
the task container: exec, read_file, write_file, http (task-local MCP
servers only), done / error. See taskbridge.py.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from model import FINISH_TOOL, Model, ToolCall, get_model
from tools import TOOLS_SPEC, LocalToolExecutor, ToolExecutor, ToolResult, WebSocketToolExecutor
from trace import TraceLogger, truncate

SYSTEM_PROMPT = """\
You are an engineering agent solving a long-horizon task from the PLE
benchmark (structural / civil / electrical / mechanical engineering).

Rules:
- Work only through the provided tools: exec, read_file, write_file, http.
- Inspect the task workspace first; read every instruction file before
  producing deliverables.
- Write every required deliverable file at exactly the required path.
- Check your own numbers (units, magnitudes, constraints) before finishing.
- When all deliverables are written and checked, call the finish tool.
- Never guess file contents you can read, and never invent data the task
  does not provide.
"""

DEFAULT_MAX_STEPS = 60
DEFAULT_BUDGET_SECONDS = 5.5 * 3600  # Stage 2 allows 6 h per task; keep margin


@dataclass
class TaskSpec:
    """One episode: what to do, what to produce, and the run's clamps."""

    task_id: str
    instructions: str
    deliverables: list[str] = field(default_factory=list)
    max_steps: int = DEFAULT_MAX_STEPS
    budget_seconds: float = DEFAULT_BUDGET_SECONDS
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_frame(cls, frame: Any) -> "TaskSpec":
        """Build a spec from an evaluator task frame (dict or JSON text).

        Wire keys follow serve protocol v1 (kit docs/protocol.md):
        `instruction` (singular), `session` (the task's id), `workdir`,
        `limits.agent_timeout_sec`, `mcp_servers`. The older spellings
        (`instructions`, `prompt`, `task_id`, `id`, `budget_seconds`)
        are still accepted as fallbacks for local/test frames.
        """
        if isinstance(frame, (str, bytes)):
            frame = json.loads(frame)
        if not isinstance(frame, dict):
            raise ValueError("task frame is not a JSON object")
        limits = frame.get("limits") if isinstance(frame.get("limits"), dict) else {}
        budget = (
            limits.get("agent_timeout_sec")
            or frame.get("budget_seconds")
            or DEFAULT_BUDGET_SECONDS
        )
        return cls(
            task_id=str(
                frame.get("session")
                or frame.get("task_id")
                or frame.get("id")
                or "unknown-task"
            ),
            instructions=str(
                frame.get("instruction")
                or frame.get("instructions")
                or frame.get("prompt")
                or frame.get("task")
                or ""
            ),
            deliverables=[str(p) for p in frame.get("deliverables") or []],
            max_steps=int(frame.get("max_steps") or DEFAULT_MAX_STEPS),
            budget_seconds=float(budget),
            metadata={k: v for k, v in frame.items() if k not in
                      ("session", "task_id", "id", "instruction", "instructions",
                       "prompt", "task", "deliverables", "max_steps",
                       "budget_seconds")},
        )


@dataclass
class TaskResult:
    task_id: str
    status: str  # "done" | "error"
    summary: str = ""
    steps: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    trace_events: int = 0


def _initial_messages(spec: TaskSpec) -> list[dict[str, Any]]:
    user = spec.instructions or "(no instructions provided)"
    if spec.deliverables:
        listing = "\n".join(f"- {p}" for p in spec.deliverables)
        user += f"\n\nRequired deliverable files (exact paths):\n{listing}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _assistant_message(response: Any, call_ids: list[str]) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": response.text or ""}
    if response.tool_calls:
        msg["tool_calls"] = [
            {
                "id": cid,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments),
                },
            }
            for cid, call in zip(call_ids, response.tool_calls)
        ]
    return msg


async def _check_deliverables(
    spec: TaskSpec, executor: ToolExecutor
) -> list[str]:
    """Return the required deliverable paths that do not exist (yet).

    Uses the protocol's own exec action so the same check works against
    the local sandbox and the real evaluator container.
    """
    missing: list[str] = []
    for path in spec.deliverables:
        probe = ToolCall("exec", {"command": f"test -s {path!r} && echo present"})
        result = await executor.execute(probe)
        if not result.ok or "present" not in result.output:
            missing.append(path)
    return missing


async def run_task(
    spec: TaskSpec,
    model: Model,
    executor: ToolExecutor,
    trace: TraceLogger | None = None,
) -> TaskResult:
    """Run one task to completion. Never raises: failures become results."""
    trace = trace if trace is not None else TraceLogger()
    usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
    steps = 0
    started = time.monotonic()
    trace.log(
        "task_start",
        spec.task_id,
        instructions=truncate(spec.instructions, 500),
        deliverables=list(spec.deliverables),
        max_steps=spec.max_steps,
        budget_seconds=spec.budget_seconds,
        model=getattr(model, "name", "unknown"),
    )

    def finish(status: str, summary: str) -> TaskResult:
        trace.log(
            "task_end",
            spec.task_id,
            status=status,
            summary=truncate(summary, 500),
            steps=steps,
            usage=dict(usage),
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
        return TaskResult(
            task_id=spec.task_id,
            status=status,
            summary=summary,
            steps=steps,
            usage=dict(usage),
            trace_events=len(trace.events),
        )

    messages = _initial_messages(spec)
    planned = False
    try:
        while True:
            # --- clamps -------------------------------------------------
            if steps >= spec.max_steps:
                return finish("error", f"step budget exhausted ({spec.max_steps} steps)")
            if time.monotonic() - started > spec.budget_seconds:
                return finish("error", f"time budget exhausted ({spec.budget_seconds:.0f}s)")

            # --- model turn ---------------------------------------------
            response = await model.complete(messages, TOOLS_SPEC)
            steps += 1
            for key in usage:
                usage[key] += int(response.usage.get(key, 0))
            trace.log(
                "model_response",
                spec.task_id,
                step=steps,
                text=truncate(response.text),
                tool_calls=[c.name for c in response.tool_calls],
                done=response.done,
                usage=dict(response.usage),
            )
            if not planned:
                planned = True
                trace.log(
                    "plan",
                    spec.task_id,
                    text=truncate(response.text),
                    planned_actions=[c.name for c in response.tool_calls],
                )

            call_ids = [f"call_{steps}_{i}" for i in range(len(response.tool_calls))]
            messages.append(_assistant_message(response, call_ids))

            # --- tool execution -----------------------------------------
            # Action calls in the same turn as a completion signal still
            # run first (a model may write its last file and call finish
            # in one response); only then is completion evaluated.
            finish_call: ToolCall | None = None
            finish_id: str | None = None
            for cid, call in zip(call_ids, response.tool_calls):
                if call.name == FINISH_TOOL:
                    finish_call, finish_id = call, cid
                    continue
                trace.log(
                    "tool_call", spec.task_id, step=steps, tool=call.name,
                    arguments=call.arguments,
                )
                result: ToolResult = await executor.execute(call)
                trace.log(
                    "tool_result",
                    spec.task_id,
                    step=steps,
                    tool=call.name,
                    ok=result.ok,
                    output=truncate(result.output),
                    error=result.error,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": result.for_model(),
                    }
                )
            if finish_id is not None:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": finish_id,
                        "content": "finish received; verifying deliverables.",
                    }
                )

            # --- completion path ----------------------------------------
            if response.done or finish_call is not None:
                missing = await _check_deliverables(spec, executor)
                trace.log(
                    "verification",
                    spec.task_id,
                    passed=not missing,
                    missing=missing,
                )
                if not missing:
                    summary = (
                        str(finish_call.arguments.get("summary", ""))
                        if finish_call is not None
                        else ""
                    ) or response.text or "task complete"
                    return finish("done", summary)
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Verification failed — these required deliverables "
                            "are missing or empty: "
                            + ", ".join(missing)
                            + ". Create them, then finish."
                        ),
                    }
                )
                continue

            if not response.tool_calls:
                # Model produced neither actions nor a completion signal.
                messages.append(
                    {
                        "role": "user",
                        "content": "Continue: use a tool, or call finish if done.",
                    }
                )
                continue
    except Exception as exc:  # the loop must never die silently
        trace.log(
            "error",
            spec.task_id,
            error=f"{type(exc).__name__}: {exc}",
            step=steps,
        )
        return finish("error", f"{type(exc).__name__}: {exc}")


async def solve(ws: Any, task_frame: Any) -> TaskResult:
    """serve.py entry point: run one task arriving over the WebSocket.

    Builds the env-configured model and a WebSocket executor, runs the
    loop, and always attempts to send the final done/error frame.
    """
    import taskbridge

    try:
        spec = TaskSpec.from_frame(task_frame)
    except Exception as exc:
        spec = TaskSpec(task_id="unknown-task", instructions="")
        result = TaskResult(spec.task_id, "error", f"bad task frame: {exc}")
        try:
            await ws.send(taskbridge.encode_final(result.status, result.summary))
        except Exception:
            pass
        return result

    trace_dir = os.environ.get("HARNESS_TRACE_DIR", "traces")
    trace = TraceLogger(os.path.join(trace_dir, f"{spec.task_id}.jsonl"))
    model_name = "unknown"
    try:
        model = get_model()
        model_name = getattr(model, "name", "unknown")
        executor: ToolExecutor = WebSocketToolExecutor(ws)
        result = await run_task(spec, model, executor, trace)
    except Exception as exc:  # run_task already guards; this is belt-and-braces
        result = TaskResult(spec.task_id, "error", f"harness failure: {exc}")
    finally:
        trace.close()
    # Report the run's token usage (one aggregate `usage` note; the
    # protocol accepts it any time before the final frame), then finish.
    if result.usage:
        try:
            await ws.send(
                taskbridge.encode_usage(
                    model_name,
                    int(result.usage.get("prompt_tokens", 0)),
                    int(result.usage.get("completion_tokens", 0)),
                )
            )
        except Exception:
            pass
    try:
        await ws.send(taskbridge.encode_final(result.status, result.summary))
    except Exception:
        pass
    return result


async def run_local(
    spec: TaskSpec,
    workspace: str,
    model: Model | None = None,
    trace: TraceLogger | None = None,
) -> TaskResult:
    """Offline convenience: run a task in a local directory (dev/tests)."""
    executor = LocalToolExecutor(workspace)
    return await run_task(spec, model if model is not None else get_model(), executor, trace)
