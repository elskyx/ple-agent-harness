"""Competition protocol bridge — serve protocol v1, as the kit defines it.

The harness is a WebSocket server. For each task the evaluator opens one
connection, sends one `task` frame, executes the request frames the
harness sends back, and grades whatever is in the task container when
the harness sends `done` (or `error`).

Frame shapes below were diffed on 2026-12-03 against the cloned kit at
~/workspace/kaggle-ple/ple-kit — sources: `docs/protocol.md`,
`kit/protocol.py` (the validation the evaluator applies to every frame),
`kit/relay.py` (how result frames are actually built) and
`sample_submissions/taskbridge.py` (the reference client). Earlier
guesses that disagreed with the kit are listed at the bottom of this
docstring; do not reintroduce them.

task (evaluator -> harness, first frame on the connection):
    {"type": "task", "protocol": 1, "session": <id>,
     "instruction": <task text, singular key>, "workdir": <path>,
     "limits": {"agent_timeout_sec": <int|null>, "exec_timeout_sec": 600,
                "max_output_bytes": 100000, "max_write_bytes": 10000000},
     "mcp_servers": [{"name": ..., "url": ..., "transport": ...}]}

request (harness -> evaluator): {"type": <kind>, "id": <id>, ...fields}
    exec:       command (non-empty str), timeout_sec (1..600, def. 120)
    read_file:  path
    write_file: path, content_b64 (base64 of the raw bytes; "" writes an
                empty file), append (bool, default false)
    http:       url, method (default GET), headers ({str: str}),
                body_b64 (base64, optional), timeout_sec
    `id` is a non-empty UTF-8 string of at most 128 characters; at most 8
    requests may be in flight; one frame is at most 16 MiB.

result (evaluator -> harness): {"type": "result", "id": <same id>, ...}
    exec:       exit_code, output, truncated, timed_out — NO "ok" key:
                a command that ran replies normally even on a non-zero
                exit (timeout => exit_code 124, timed_out true)
    read_file:  ok, content_b64, size, truncated
    write_file: ok, size
    http:       ok, status, headers, body_b64, truncated
    a request that could not be carried out: ok=false, error=<message>

one-way notes (harness -> evaluator, no reply):
    {"type": "log", "text": ...}                     (<= 20,000 chars)
    {"type": "usage", "model": ..., "input_tokens": int,
     "output_tokens": int, "cache_read_tokens": int}

final (harness -> evaluator):
    {"type": "done", "final_message": <summary the grader reads>}
    {"type": "error", "message": <what went wrong>}

cancel (evaluator -> harness): {"type": "cancel", "reason": "timeout"} —
    the socket stays open ~10 s so the harness can still send `done`.

Corrections vs the pre-kit guesses this module started with:
- write_file content travels as `content_b64` (base64), never a plain
  `content` string; a missing content_b64 is a malformed frame.
- http bodies travel as `body_b64`; exec/http timeouts are `timeout_sec`
  (max 600), not `timeout`.
- read_file/http results carry base64 (`content_b64` / `body_b64`),
  not an `output` string.
- exec results have no `ok` key at all; success is `exit_code == 0`.
- `done` carries `final_message` and `error` carries `message` — there
  are no `task_id` / `summary` fields on final frames.
- the task text key is `instruction` (singular) and the task id key is
  `session` (see TaskSpec.from_frame in harness.py).
"""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any

from model import ToolCall
from tools import ToolResult

ACTION_TYPES = frozenset({"exec", "read_file", "write_file", "http"})
FINAL_TYPES = frozenset({"done", "error"})

# Limits the evaluator enforces (kit/protocol.py, docs/protocol.md).
MAX_FRAME_BYTES = 16 << 20
MAX_ID_CHARS = 128
MAX_WRITE_BYTES = 10_000_000  # one write_file frame's decoded payload
MAX_LOG_CHARS = 20_000
MAX_FINAL_CHARS = 1_000_000  # reference bridge: keep `done` in one frame
EXEC_TIMEOUT_MAX_SEC = 600
# Raw bytes per write_file frame when splitting a large write; the
# base64 form (~5.6 MB) stays under both the 10 MB payload cap and the
# 16 MiB frame cap. Mirrors WRITE_CHUNK in the reference bridge.
WRITE_CHUNK_BYTES = 4 << 20


def _check_id(call_id: str) -> str:
    if not isinstance(call_id, str) or not call_id or len(call_id) > MAX_ID_CHARS:
        raise ValueError(
            f"request id must be a non-empty string of at most {MAX_ID_CHARS} chars"
        )
    return call_id


def _timeout_sec(args: dict[str, Any]) -> int | None:
    """Translate the model-facing timeout to the wire's `timeout_sec`."""
    raw = args.get("timeout_sec", args.get("timeout"))
    if raw is None:
        return None
    return min(max(1, int(raw)), EXEC_TIMEOUT_MAX_SEC)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _content_bytes(args: dict[str, Any]) -> bytes:
    """Raw bytes for a write_file call, from `content` or `content_b64`."""
    if "content_b64" in args and args["content_b64"] is not None:
        try:
            return base64.b64decode(str(args["content_b64"]), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"write_file content_b64 is not base64: {exc}") from None
    content = args.get("content", "")
    if isinstance(content, (bytes, bytearray)):
        return bytes(content)
    return str(content).encode("utf-8")


def _body_bytes(args: dict[str, Any]) -> bytes | None:
    """Raw bytes for an http call's body, from `body` or `body_b64`."""
    if "body_b64" in args and args["body_b64"] is not None:
        try:
            return base64.b64decode(str(args["body_b64"]), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"http body_b64 is not base64: {exc}") from None
    body = args.get("body")
    if body is None:
        return None
    if isinstance(body, (bytes, bytearray)):
        return bytes(body)
    return str(body).encode("utf-8")


def split_write(call: ToolCall) -> list[ToolCall]:
    """Split one write_file call into <=WRITE_CHUNK_BYTES wire-sized calls.

    The first chunk carries the call's `append` flag; later chunks always
    append. Non-write calls pass through unchanged. The model-facing
    arguments of each returned call are already wire-ready (`content`
    holds raw bytes, which encode_action base64-encodes).
    """
    if call.name != "write_file":
        return [call]
    data = _content_bytes(call.arguments)
    path = call.arguments.get("path", "")
    append = bool(call.arguments.get("append", False))
    if len(data) <= WRITE_CHUNK_BYTES:
        return [ToolCall("write_file", {"path": path, "content": data, "append": append})]
    chunks: list[ToolCall] = []
    for start in range(0, len(data), WRITE_CHUNK_BYTES):
        chunks.append(
            ToolCall(
                "write_file",
                {
                    "path": path,
                    "content": data[start : start + WRITE_CHUNK_BYTES],
                    "append": append or start > 0,
                },
            )
        )
    return chunks


def encode_action(call_id: str, call: ToolCall) -> str:
    """Serialise one tool action as a protocol request frame.

    Translates the harness's model-facing arguments (tools.py) into the
    kit's wire fields: `timeout` -> `timeout_sec`, write_file `content`
    -> `content_b64`, http `body` -> `body_b64`.
    """
    if call.name not in ACTION_TYPES:
        raise ValueError(f"not a wire action: {call.name!r}")
    args = call.arguments
    frame: dict[str, Any] = {"type": call.name, "id": _check_id(call_id)}
    if call.name == "exec":
        frame["command"] = str(args.get("command", ""))
        timeout = _timeout_sec(args)
        if timeout is not None:
            frame["timeout_sec"] = timeout
    elif call.name == "read_file":
        frame["path"] = str(args.get("path", ""))
    elif call.name == "write_file":
        data = _content_bytes(args)
        if len(data) > MAX_WRITE_BYTES:
            raise ValueError(
                f"write_file payload is {len(data)} bytes, over the protocol's "
                f"{MAX_WRITE_BYTES}; split it with split_write()"
            )
        frame["path"] = str(args.get("path", ""))
        frame["content_b64"] = _b64(data)
        frame["append"] = bool(args.get("append", False))
    else:  # http
        frame["url"] = str(args.get("url", ""))
        method = str(args.get("method") or "GET").upper()
        frame["method"] = method
        headers = args.get("headers")
        if headers:
            frame["headers"] = {str(k): str(v) for k, v in dict(headers).items()}
        body = _body_bytes(args)
        if body is not None:
            frame["body_b64"] = _b64(body)
        timeout = _timeout_sec(args)
        if timeout is not None:
            frame["timeout_sec"] = timeout
    text = json.dumps(frame)
    if len(text.encode("utf-8")) > MAX_FRAME_BYTES:
        raise ValueError(f"{call.name} frame exceeds the protocol's 16 MiB limit")
    return text


def encode_final(status: str, summary: str) -> str:
    """Serialise the terminal frame: done -> final_message, error -> message."""
    text = summary or ""
    if len(text) > MAX_FINAL_CHARS:
        text = text[:MAX_FINAL_CHARS] + "\n[... the rest of this message was cut]"
    if status == "done":
        return json.dumps({"type": "done", "final_message": text})
    return json.dumps({"type": "error", "message": text})


def encode_log(text: str) -> str:
    """Serialise a one-way `log` note frame."""
    return json.dumps({"type": "log", "text": str(text)[:MAX_LOG_CHARS]})


def encode_usage(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
) -> str:
    """Serialise a one-way `usage` note frame for one model call's tokens."""

    def count(value: int) -> int:
        return max(0, int(value))

    return json.dumps(
        {
            "type": "usage",
            "model": str(model),
            "input_tokens": count(input_tokens),
            "output_tokens": count(output_tokens),
            "cache_read_tokens": count(cache_read_tokens),
        }
    )


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def decode_message(raw: str | bytes | dict[str, Any]) -> dict[str, Any]:
    """Decode an incoming frame (JSON text or an already-parsed object)."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    parsed = json.loads(raw, parse_constant=_no_constant)
    if not isinstance(parsed, dict):
        raise ValueError("protocol frame is not a JSON object")
    return parsed


def is_result(msg: dict[str, Any]) -> bool:
    """True if a decoded frame is the result of a previously sent action."""
    return msg.get("type") == "result"


def is_cancel(msg: dict[str, Any]) -> bool:
    """True if the evaluator cancelled the task (agent timeout expired)."""
    return msg.get("type") == "cancel"


def _decode_b64(value: Any) -> bytes:
    if not isinstance(value, str) or not value:
        return b""
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return b""


def result_from_message(msg: dict[str, Any]) -> ToolResult:
    """Convert a result frame into the harness's ToolResult.

    Per-type wire shapes (kit/relay.py): exec results carry no `ok` key
    (success is exit_code == 0); read_file content arrives as
    `content_b64`; http bodies as `body_b64` with a separate `status`.
    """
    error = msg.get("error")
    error = str(error) if error else None
    data = {
        k: v
        for k, v in msg.items()
        if k
        not in ("type", "id", "ok", "output", "error", "content_b64", "body_b64")
    }
    if "exit_code" in msg:  # exec: no "ok" key; success is exit_code == 0
        exit_code = int(msg.get("exit_code") or 0)
        if exit_code == 0:
            error = None
        elif error is None:
            error = (
                f"command timed out (exit code {exit_code})"
                if msg.get("timed_out")
                else f"exit code {exit_code}"
            )
        return ToolResult(
            ok=exit_code == 0,
            output=str(msg.get("output", "")),
            error=error,
            data=data,
        )
    if "content_b64" in msg:  # read_file
        raw = _decode_b64(msg.get("content_b64"))
        return ToolResult(
            ok=bool(msg.get("ok", error is None)),
            output=raw.decode("utf-8", errors="replace"),
            error=error,
            data=data,
        )
    if "status" in msg or "body_b64" in msg:  # http
        raw = _decode_b64(msg.get("body_b64"))
        status = int(msg.get("status") or 0)
        if msg.get("ok") is False:
            return ToolResult(ok=False, output=raw.decode("utf-8", errors="replace"),
                              error=error or "http request failed", data=data)
        ok = 200 <= status < 300
        if not ok and error is None:
            error = f"HTTP {status}"
        return ToolResult(
            ok=ok,
            output=raw.decode("utf-8", errors="replace"),
            error=error if not ok else None,
            data=data,
        )
    # write_file and generic results: {"ok": ..., "size": ...}
    ok = bool(msg.get("ok", error is None))
    output = msg.get("output", "")
    if not output and isinstance(msg.get("size"), int):
        output = f"wrote {msg['size']} bytes"
    if not isinstance(output, str):
        output = json.dumps(output)
    return ToolResult(ok=ok, output=output, error=error, data=data)
