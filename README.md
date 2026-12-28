<img src="assets/icon.svg" width="64" height="64" alt="">

# Identity Checker

A checker for **wrong-history bugs** in LLM inference engines: a KV-cache block or Mamba state that
is allocated, owned and initialised, but holds the state of the wrong token history. The engine
doesn't crash. It just generates from the wrong context.

It drives the real vLLM scheduler on CPU against a shadow worker whose "tensors" are 64-bit hashes
of token histories. An independent ledger, derived only from the workload and the model, says what
every block *should* hold. Every read, publish and copy is checked against it.

**Result.** On vLLM 0.35.0 it reproduces seven known silent-state bugs, including Mamba state bugs
that a structural checker (uninit / stale-ref / null-block, as in KVGuard) does not see. On vLLM
main (`31f9bd03`) it ran 294,827 workloads clean. **No new bug was found**, so the final gate
(a maintainer-confirmed new bug) is not met.

| Gate | Question | Result |
|---|---|---|
| G0 | Is the oracle independent and still sensitive? | Passed: PR #73405's bug found, fixed and FCFS runs clean |
| G1 | Does it catch bugs a structural checker misses? | Passed: #70066 (fix reverted) found as `mamba/ready-mismatch:wrong-history` in 160 sync and 1,384 async workloads; the structural checks fired 0 times; fixed control clean on all 1,528 flagged seeds |
| G2 | Does executing vLLM's real worker code add anything? | Passed: an injected slot-mapping fault caught 230/230 by the faithful tier, 0 by the fast tier; 2,600 paired runs with 0 tier divergences |
| G3 | Do async KV copies add a bug class? | Passed: an injected fence removal and a reverted offload fix (#45704) found in both tiers; fixed versions clean under random and PCT schedules |
| G4 | Is it new? | **Not met**: vLLM main clean on all 11 profiles |

## What it found

| | Where | What |
|---|---|---|
| Known bugs reproduced | vLLM 0.35.0 | #73405, #70066, #45704 / #47282, #59409, #72696, #31210 caught with the fix reverted and clean with it applied; #70742 caught on stock 0.35.0 |
| Rediscovered without being told | vLLM 0.35.0 | Two bugs found by search turned out to be #70742 and #59409, both fixed in v0.36.0 (matched in a separate blind check, see [verdict](spike/arch/blind-check/verdict.md)) |
| Scheduler liveness stall | vLLM 0.35.0 and main | A hybrid model with CPU offload and a non-default `--prefix-match-unit` can stall the queue: a mid-block Mamba load hit needs a copy-on-write block that was never reserved. Toy scale only (9 to 21 blocks). Related to open issue #65938 and PR #71661. [Reproducer](spike/arch/stall/) |

The held-out evaluation was less flattering: with the search strategies frozen in advance, 1 of 6
held-out bugs was found blind, and no strategy beat uniform random search. See
[Stage 6b](docs/experiments/EXPERIMENTS.md).

## How it works

```mermaid
flowchart LR
    W[Workload generator] --> S[Real vLLM scheduler]
    S -->|SchedulerOutput| A[Adapter]
    A --> F[Fast tier: Python shadow worker]
    A --> T[Faithful tier: vLLM worker code,<br/>Triton kernels interpreted on CPU]
    W --> L[Ledger: expected history<br/>from workload + model only]
    F --> O{Oracle}
    T --> O
    L --> O
    O -->|violation| R[Replay file] --> K[Shrinker]
```

- **Shadow state.** Each KV slot and Mamba state holds `hash(token history)` instead of a tensor, so
  "this block holds the wrong history" is a comparison, not a numerical judgement.
- **Two tiers.** The fast tier is a Python model of the worker. The faithful tier runs vLLM's own
  worker state code and copy kernels under `TRITON_INTERPRET=1`. Paired mode runs both and reports
  any disagreement as `tier-divergence`.
- **Claims and happens-before.** Blocks carry claims (Pending → Ready → Consumed → Retracted).
  Async offload copies are checked against a happens-before model of store, transfer and completion
  events.
- **Fails closed.** Any part of a `SchedulerOutput` neither tier executes raises `unmodeled`,
  rather than being silently skipped.
- **Step order from vLLM itself.** [`tests/test_order.py`](tests/test_order.py) runs vLLM's real
  `execute_model` with the model stubbed out and fails if the harness's step order differs. A step
  order mistake once hid a real bug (#72696), so this is checked mechanically.
- **Search.** Random, novelty, dependency, conflict, PCT and targeted strategies behind one
  interface, over a fork-after-import worker pool, with results in SQLite.

## Quick start

Linux or WSL, CPU only. Needs Python 3.12 and a vLLM 0.35.0 install, plus a vLLM source checkout at
tag `v0.35.0` in `~/idc/vllm-src` (the order test imports vLLM's own `tests/`).
[`spike/arch/w.sh`](spike/arch/w.sh) sets the environment; [`w_main.sh`](spike/arch/w_main.sh)
targets vLLM main.

```sh
python -m pytest -q tests                                     # 80 pass on 0.35.0
python -m idcheck campaign --n 3000 --workers 6 --model hybrid --async
python -m idcheck report <campaign-id>
python -m idcheck replay replays/0f6a67d4cc3c187f.json        # G1: #70066, 3 requests
python -m idcheck shrink replays/<sha>.json
```

Profiles: `attn`, `hybrid`, `swa*`, `offload*` (SimpleCPUOffload), `offloading*` (OffloadingConnector).
Variants reproduce bugs: `--variant revert:70068`, `--variant inject:fence`, and so on.

## What a clean run does not cover

Speculative decoding, prefill/decode disaggregation, pipeline and decode-context parallelism,
micro-batching, CUDA graphs, aborts, lazy offload and connectors other than the two offload ones are
not modelled. On vLLM main the expected side takes Mamba checkpoint placement from the scheduler,
so a placement bug there would pass. The GPU confirmation stage was not run.

## Repository layout

| Path | What it is |
|---|---|
| [`idcheck/`](idcheck/) | The checker: oracle, model, workers, adapters, campaigns, search, shrinker |
| [`tests/`](tests/) | 80 tests, including the step-order test against vLLM's real `execute_model` |
| [`bench/`](bench/) | Frozen held-out bug set and search-strategy lock (both spent, kept for the record) |
| [`replays/`](replays/) | Minimal replays of the bugs above |
| [`spike/`](spike/) | First spike, architecture experiments and per-stage scripts and raw results |
| [`docs/`](docs/) | Research, architecture, experiment log and journal |

Start with [docs/README.md](docs/README.md). Every number above has a command and a raw result in
[EXPERIMENTS.md](docs/experiments/EXPERIMENTS.md).

## Licence

[MIT](LICENSE)
