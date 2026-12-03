"""Run the harness end-to-end locally, with no evaluator and no network.

Usage:
    python3 run_local.py examples/example_task.json [--workspace DIR]
                         [--trace PATH] [--model stub|http]

The task file is a JSON task spec:
    {"task_id": ..., "instructions": ..., "deliverables": [...],
     "max_steps": ..., "budget_seconds": ...}

Defaults: workspace ./local-run-workspace, trace ./local-run-trace.jsonl,
model from the HARNESS_MODEL env var (default: the offline stub).
Prints the TaskResult as JSON and mirrors the trace to the trace file.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

import harness
from model import get_model
from trace import TraceLogger


async def _amain(args: argparse.Namespace) -> int:
    with open(args.task, encoding="utf-8") as fh:
        spec = harness.TaskSpec.from_frame(json.load(fh))
    if args.model:
        os.environ["HARNESS_MODEL"] = args.model
    with TraceLogger(args.trace) as trace:
        result = await harness.run_local(
            spec, workspace=args.workspace, model=get_model(), trace=trace
        )
    print(
        json.dumps(
            {
                "task_id": result.task_id,
                "status": result.status,
                "summary": result.summary,
                "steps": result.steps,
                "usage": result.usage,
                "trace_events": result.trace_events,
                "trace_file": args.trace,
                "workspace": args.workspace,
            },
            indent=2,
        )
    )
    return 0 if result.status == "done" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="Path to a JSON task spec")
    parser.add_argument("--workspace", default="local-run-workspace")
    parser.add_argument("--trace", default="local-run-trace.jsonl")
    parser.add_argument("--model", default=None, help="stub (default) or http")
    args = parser.parse_args(argv)
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    sys.exit(main())
