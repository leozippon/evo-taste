# Repository Guidelines

## Research Objective

`EvoTaste` investigates whether population-level on-policy reinforcement learning from verifiable rewards (open tasks: programs for optimisation problems, scored by the quality of their results) over independent LoRA adapters can cultivate sharp, coherent, and transferable reasoning styles ("Taste"), governed by the pre-registered protocol in `docs/design/protocol.md` and `docs/summary.md`.


## Environment And Guardrails

- Use `.venv/bin/python` (Python 3.12 with pinned `vllm` and `flash-linear-attention` kernels) for training, evaluation, and `pytest`.
- Preserve sealed blind-vault integrity strictly: never inspect, tune against, or open a sealed blind vault unless harvest rankings are already committed under the protocol in `docs/design/protocol.md`.
- Keep `.env` at mode `0600` and never commit checkpoints, `runs/`, or raw rollout logs.
