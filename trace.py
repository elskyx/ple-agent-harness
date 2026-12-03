"""Structured trace logging for the PLE harness.

Every task run produces a JSONL trace: one JSON object per line, in order.
The trace is the harness's flight recorder — it feeds the Writeup's failure
breakdown (dev-set failure taxonomy) and makes runs reproducible/debuggable
without re-running the model.

Event schema (version 1). Every event is an object with:
    v        trace schema version (int)
    seq      monotonically increasing sequence number within the run (int)
    ts       ISO-8601 UTC timestamp (str)
    type     event type (str, see EVENT_TYPES)
    task_id  task the event belongs to (str)
    data     event-specific payload (object)

Event types:
    task_start      run begins; data carries the task spec summary
    plan            first model response of the run (its stated plan)
    model_response  a model turn: text, tool call names, token usage
    tool_call       a tool action is about to execute
    tool_result     a tool action finished (ok flag, truncated output)
    verification    pre-completion deliverable check (passed flag, missing)
    error           an exception was caught and converted into a result
    task_end        run finished; data carries status/steps/usage totals
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, TextIO

TRACE_VERSION = 1

EVENT_TYPES = frozenset(
    {
        "task_start",
        "plan",
        "model_response",
        "tool_call",
        "tool_result",
        "verification",
        "error",
        "task_end",
    }
)

# Tool outputs can be huge (file dumps, command logs). The trace keeps a
# bounded excerpt; the full output still goes back to the model.
TRACE_OUTPUT_LIMIT = 2000


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def truncate(text: str, limit: int = TRACE_OUTPUT_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more chars]"


@dataclass
class TraceEvent:
    seq: int
    ts: str
    type: str
    task_id: str
    data: dict[str, Any] = field(default_factory=dict)
    v: int = TRACE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "v": self.v,
            "seq": self.seq,
            "ts": self.ts,
            "type": self.type,
            "task_id": self.task_id,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TraceEvent":
        return cls(
            seq=int(d["seq"]),
            ts=str(d["ts"]),
            type=str(d["type"]),
            task_id=str(d["task_id"]),
            data=dict(d.get("data") or {}),
            v=int(d.get("v", TRACE_VERSION)),
        )


def validate_event_dict(d: Any) -> list[str]:
    """Return a list of schema problems with a decoded trace line ([] = ok)."""
    problems: list[str] = []
    if not isinstance(d, dict):
        return ["event is not a JSON object"]
    for key, typ in (("v", int), ("seq", int), ("ts", str), ("type", str), ("task_id", str)):
        if key not in d:
            problems.append(f"missing key: {key}")
        elif not isinstance(d[key], typ):
            problems.append(f"key {key} should be {typ.__name__}")
    if isinstance(d.get("type"), str) and d["type"] not in EVENT_TYPES:
        problems.append(f"unknown event type: {d['type']}")
    if "data" in d and not isinstance(d["data"], dict):
        problems.append("key data should be an object")
    return problems


class TraceLogger:
    """Collects trace events in memory and optionally streams them to a sink.

    sink may be:
      - None            -> memory only
      - a path (str)    -> opened in append mode, one JSON object per line
      - a text stream   -> written to directly (not closed by the logger)
    A sink that fails to open degrades to memory-only rather than crashing
    the run (in Stage 2 the harness directory is read-only).
    """

    def __init__(self, sink: str | os.PathLike | TextIO | None = None):
        self.events: list[TraceEvent] = []
        self._seq = 0
        self._stream: TextIO | None = None
        self._owns_stream = False
        if isinstance(sink, (str, os.PathLike)):
            try:
                self._stream = open(sink, "a", encoding="utf-8")
                self._owns_stream = True
            except OSError:
                self._stream = None
        elif sink is not None:
            self._stream = sink  # caller-owned text stream

    def log(self, type: str, task_id: str, **data: Any) -> TraceEvent:
        if type not in EVENT_TYPES:
            raise ValueError(f"unknown trace event type: {type}")
        event = TraceEvent(
            seq=self._seq,
            ts=_utcnow_iso(),
            type=type,
            task_id=task_id,
            data=data,
        )
        self._seq += 1
        self.events.append(event)
        if self._stream is not None:
            try:
                self._stream.write(json.dumps(event.to_dict()) + "\n")
                self._stream.flush()
            except OSError:
                pass  # tracing must never kill a run
        return event

    def to_jsonl(self) -> str:
        return "".join(json.dumps(e.to_dict()) + "\n" for e in self.events)

    def close(self) -> None:
        if self._stream is not None and self._owns_stream:
            try:
                self._stream.close()
            except OSError:
                pass
        self._stream = None

    def __enter__(self) -> "TraceLogger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
