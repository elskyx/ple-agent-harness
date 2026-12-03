# Working notes for agents on this entry

- Full rules digest + build plan: `../findings.md`. Read it before changing anything.
- Hard constraints from the official rules:
  - One submission per team; repo root must have `submission.yaml`, `serve.py`/`harness.py`,
    an Apache-2.0 or MIT `LICENSE`, and the unpacked generated `artifacts/` (≤512 MiB,
    ≤10,000 files, no Git LFS, no symlinks).
  - `model_api` must be an official `google-cloud/<id>` in the submitted commit.
  - NEVER hand-edit `artifacts/` — regenerate with the kit's `eval/run.py`
    (reproducibility is checked; hard-coded outputs = disqualification).
  - No private sharing of competition code outside the team during the competition.
  - Stage 2 environment: 2 CPU / 4 GB RAM, no web search, no custom API keys;
    model endpoint comes from the evaluator proxy env vars.
  - Always end a task with `done`/`error` — silent timeouts score 0.
- Deadline: 5 Jan 2027, 23:59 UTC. Aim to freeze 3 Jan, submit 4 Jan.
