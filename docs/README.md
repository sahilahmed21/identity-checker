# Identity checker: project docs

All research, experiments and design for the identity checker project live here. Read this file
first when resuming.

## Status (2026-12-27)
- **Done:** Stages 0, 2 to 7. Gates G0 to G3 passed. G4 (a new bug confirmed on vLLM main) is
  **not met**: main ran clean. The held-out set in `bench/` was evaluated once and is spent.
- **Not done:** Stage 1 (GPU confirmer), which needs an NVIDIA R580+ driver or a cloud GPU, and the
  state store.
- **Open:** an independent rule for where Mamba checkpoints go (main currently takes it from the
  scheduler); modelling speculative decoding and P/D.

## Index
| File | What it covers |
|---|---|
| [JOURNAL.md](JOURNAL.md) | Dated log of what was done and decided |
| [research/prior-art.md](research/prior-art.md) | KVGuard, provenance contract, llmkat, vLLM mechanisms; what is still open |
| [research/bug-corpus.md](research/bug-corpus.md) | 2026 silent-state bugs (vLLM, SGLang, LMCache) classified H/S/A/N |
| [research/project2-training-identity.md](research/project2-training-identity.md) | Project 2 (training-side tensor identity) notes |
| [experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md) | Every experiment with commands and results (spike, E1–E6, E9, R1, R3, GPU) |
| [architecture/architecture-v2.md](architecture/architecture-v2.md) | **Current design** |
| [architecture/architecture-v1.md](architecture/architecture-v1.md) | First design (superseded) |
| [../spike/FINDINGS.md](../spike/FINDINGS.md) | Spike writeup: first results, prior work, revised plan |

## Code
- `spike/`: the spike, against vLLM 0.35.0.
  - `harness.py`: shadow worker plus read and publish checks.
  - `replay_pr73405.py`, `inject_keycollide.py`: directed checks.
  - `guided.py`: coverage-guided search (dead end).
- `spike/arch/`: the architecture experiments E1–E6 and E9, with raw results in `results/`.

## How to run
From the repo root in WSL (environment below):
- `python -m idcheck campaign --n 3000 --workers 6 [--model hybrid --async]` prints the campaign id.
- `python -m idcheck campaign --resume ID --workers 6` runs the seeds it still lacks.
- `python -m idcheck report [ID]`; `python -m idcheck replay|shrink replays/<sha>.json`.
- Results are in `campaigns.db`. `runs.jsonl` is the pre-Stage-5 log, imported once with `import-runs`.
- Faithful and paired tiers need `TRITON_INTERPRET=1`. Tests: `python -m pytest -q tests`.

## Environment (for resuming)
- **WSL Ubuntu:** `source ~/idc/.venv/bin/activate && export HF_HUB_OFFLINE=1`.
  - The venv has vLLM 0.35.0, Python 3.12 and torch cu13.
  - vLLM source is in `~/idc/vllm-src` (tag v0.35.0; tags v0.33.0 and v0.34.0 also fetched).
  - Upstream diffs: `~/idc/pr73405.diff`, `~/idc/pr70068.diff`.
- **Memory:** run 3 or fewer unforked vLLM processes at a time (about 1.2 GB each; WSL has
  5.9 GB), or use the fork pool.
- **GPU:** RTX 3050 Laptop with driver 566.07, which is too old for cu13.
