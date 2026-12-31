# PLE Agent Harness — IN DEVELOPMENT

> **Status: harness core implemented and unit-tested offline (Dec 2026).
> Not yet validated with the PLE kit; not a submission.**
> Competition: Kaggle — *Google: Agent Harness on Physical-Engineering's Last Exam*.
> Rules digest and build plan: `../findings.md`.

An agent harness (WebSocket server) that drives a Google-sponsored foundation
model through long-horizon engineering tasks (structural / civil / electrical /
mechanical) from the PLE benchmark.

## Layout

| File | Purpose |
|---|---|
| `submission.yaml` | Declares the model (`model_api`) and install/serve commands |
| `serve.py` | WebSocket endpoint: binds `0.0.0.0:$PORT`, hands tasks to `harness.solve` |
| `harness.py` | The agent loop: plan → tool calls → pre-`done` deliverable verification, with step/time budget clamps; never dies silently |
| `model.py` | Pluggable model endpoint: env-configured HTTP (OpenAI-compatible) client, plus a deterministic offline `StubModel` (default, `HARNESS_MODEL` env var) |
| `tools.py` | Tool specs (exec / read_file / write_file / http / finish) + executors: local sandbox (dev/tests) and WebSocket-to-evaluator |
| `taskbridge.py` | Competition protocol frames (action/result/done/error encode + decode) |
| `trace.py` | Structured JSONL run trace (schema v1) — feeds failure analysis for the Writeup |
| `run_local.py` | Offline end-to-end runner: `python3 run_local.py examples/example_task.json` |
| `tests/` | Unit tests (stdlib unittest): `python3 -m unittest discover -s tests -t .` |
| `artifacts/` | Dev-set run outputs — **generated** by the kit's `eval/run.py`, never hand-edited |
| `LICENSE` | MIT (competition requires Apache-2.0 or MIT) |

## Workflow (once the kit is cloned alongside this repo)

```
uv run python -m kit check ../kaggle-ple/harness-repo      # structural validation
uv run python eval/run.py ../kaggle-ple/harness-repo        # generates artifacts/ on the 29 dev tasks
uv run python -m kit artifacts ../kaggle-ple/harness-repo   # artifacts validation
```

Final entry = one git commit containing code + `submission.yaml` + `artifacts/`,
pushed to a public GitHub repo, linked from a Kaggle Writeup with the commit SHA.
Deadline: **5 Jan 2027, 23:59 UTC**.


## Forking & Use Permission

Forking, copying, redistributing, or reusing this project requires prior written permission from Rizky Dwi Putra Piliang (elskyx / Zennn Dev). Contact: Telegram @elskyyyx or Instagram @zennndev.id. Use permitted by this repository's license remains allowed; written permission is required for any use beyond that license.
