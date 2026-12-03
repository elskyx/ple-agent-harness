"""WebSocket endpoint for the PLE harness.

Contract (serve protocol v1, kit docs/protocol.md):
- `serve` must bind 0.0.0.0:$PORT within 120 seconds (evaluator smoke
  test), write a test file, and send `done`.
- One task per connection: the evaluator connects, sends one `task`
  frame, and the session runs on that same socket — harness.solve()
  streams request frames back and always ends the task with a
  `done`/`error` frame. Because solve() reads result frames itself,
  this handler must not keep reading the socket after the task frame.
- Frames can reach 16 MiB, and a long exec/model call can leave the
  socket silent for minutes, so the server runs with
  `ping_interval=None` (the protocol requires no keepalive pings, or a
  ping timeout longer than the longest command).

Requires the `websockets` package (see requirements.txt). The harness
core itself is stdlib-only and can be exercised offline via run_local.py.
"""

import asyncio
import json
import os

import harness

MAX_FRAME_BYTES = 16 << 20  # protocol limit, either direction
DEFAULT_PORT = 8765  # kit protocol.PORT, used when $PORT is unset


async def handle(ws):
    try:
        raw = await ws.recv()
    except Exception:
        return  # evaluator went away before sending a task
    try:
        frame = json.loads(raw)
    except (ValueError, TypeError):
        frame = raw  # harness.solve converts bad frames into an error result
    await harness.solve(ws, frame)


async def main():
    from websockets.asyncio.server import serve

    port = int(os.environ.get("PORT", str(DEFAULT_PORT)))
    async with serve(
        handle, "0.0.0.0", port, max_size=MAX_FRAME_BYTES, ping_interval=None
    ):
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    asyncio.run(main())
