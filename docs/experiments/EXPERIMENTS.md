# Experiments log

Every experiment run so far, newest last. Each entry gives the question, the setup and the result,
plus the command that reproduces it.

**Environment.**
- WSL Ubuntu with `~/idc/.venv`: Python 3.12, vLLM 0.35.0, torch built for CUDA 13.
- `~/idc/vllm-src`: vLLM source at tag v0.35.0, with v0.33.0 and v0.34.0 also fetched.
- Every run needs `export HF_HUB_OFFLINE=1`.
- Each process takes about 1.2 GB. WSL has about 5.9 GB, so run **3 or fewer unforked processes**
  at a time (11 at once hung WSL), or use the fork pool (E6).

**Script locations.**
- Spike scripts: `spike/`. Architecture experiments: `spike/arch/`.
- Raw results: `spike/results/` and `spike/arch/results/`.
- The scripts add `/mnt/c/Users/sahil/.t3/projects/identity-checker/spike` to `sys.path`. Run them
  from WSL.

## Phase 1: spike (vLLM 0.35.0, full attention, fake worker)
Details: [../../spike/FINDINGS.md](../../spike/FINDINGS.md).

| Setup | Workloads | Result |
|---|---|---|
| Priority, sync | 20,000 | 12 with violations (all `uninit`) |
| Priority, sync, fix #73405 ported (`IDC_FIX=1`) | 20,000 | 0 |
| FCFS | 20,000 | 0 |
| Priority, async (depth 2) | 20,000 | 8 |
| Priority, async, fix ported | 20,000 | 0 |
| Publish check vs read check, sync | 5,000 | 3 at read, 12 at publish |
| Publish check vs read check, async | 5,000 | 1 at read, 9 at publish |
| Publish check: fixed / FCFS / FCFS-async | 5,000 each | 0 |
| Self-test (corrupt one slot at step 5) | 10 | 8 flagged |
| Replay of PR #73405's own test scenario | 1 | Missed at read (the block was reallocated first); publish flags `pub-uninit` on block 9; clean with the fix |
| Key-collision injection, directed (`inject_keycollide.py`) | 1 | `wrong-history` + `pub-wrong-history` |
| Key-collision injection, random | 2,000 | 0. The generator has no sharing-at-new-offset shapes |
| Code-coverage-guided vs random (`guided.py`), 2 seeds | 10,000 each | Identical: 4 and 3 hits. Coverage saturates at 572 edges |

## Phase 2: architecture experiments (`spike/arch/`)

| # | Question | Command | Result |
|---|---|---|---|
| E1 | Does vLLM's real Mamba state-index Triton kernel run on CPU? | `TRITON_INTERPRET=1 python e1_triton_interp.py` | **Yes.** `get_aligned_state_indices_multi_group_kernel` gives correct indices, including pointer-to-pointer access; 9.8 ms per launch |
| E2 | Does the real GPU-worker `BlockTables` run on CPU? | `TRITON_INTERPRET=1 python e2_blocktables.py` | **Yes**, with the override `current_platform.device_type='cpu'` (`NonUvaBuffer` otherwise hits "NVIDIA driver too old"). Slot mapping `[[46,47,176,112,113],[78,79,192,128,129]]` is correct; 19.4 ms |
| E3 | Determinism across processes and hash seeds | `PYTHONHASHSEED={1,2,3} python e3_determinism.py` | Full `SchedulerOutput` traces bit-identical for 5 workloads, sync and async |
| E4 | Automatic shrinking | `python e4_shrink.py 695` / `--async 2736` | Seed 695: 14 requests / 1,137 tokens → 6 / 371 (1,612 runs, 15 s). Async seed 2736: 7 → 3 requests (247 runs, 4 s) |
| E5 | State-guided (scheduler-state signature pairs) vs random, async priority, 5 seeds × 3,000 | `python e5_stateguided.py` | (first hit, hits). State-guided: (1530, 2), (1126, 15), (380, 32), (None, 0), (264, 7). Random: (578, 5), (427, 4), (181, 7), (952, 5), (54, 8). Median first hit 1,126 vs 427: **this feature set lost.** It shows nothing about other strategies (see architecture v2, §5) |
| E6 | Fork-after-import worker pool | `python e6_forkpool.py` | Parent PSS ≈ 829 MB; children PSS ≈ 98 MB, Private_Dirty ≈ 9 MB. 6 workers × 300 workloads in 18 s ≈ 100 workloads/s |
| R1 | Offload connector contract (source reading) | — | `OffloadingWorker.submit_store/submit_load/get_finished/wait`; metadata `load_jobs/store_jobs: dict[int, TransferJob]`; `KVConnectorOutput(finished_sending, finished_recving, invalid_block_ids, failed_recving)`; CPU mocks in `tests/v1/kv_connector/unit/offloading_connector/utils.py`. **Not executed** |
| R3 | Contract churn | `git diff --stat v0.34.0 v0.35.0` | `kv_cache_interface.py` +269/−990, `scheduler.py` +479/−286, `output.py` +54/−12. Releases every 2–3 weeks |
| GPU | Can findings be confirmed on this laptop? | `nvidia-smi`, PyPI index | RTX 3050 Laptop, driver 566.07 (CUDA ≤ 12.7). torch cu13 needs an R580+ driver. vLLM 0.35.0 PyPI ships only a CUDA-13 x86_64 wheel plus `+cpu` and `+xpu`. See architecture v2, §6 |

### E9: independent oracle (answers critique C)
**Script:** `spike/arch/e9_oracle.py`.

**Reference model** M = (G, F, SAMPLE):
- G(tok, d): the value written at a position.
- F(d, v): the digest update.
- SAMPLE(d) = 1 + d mod 89.

**How the oracle works:**
- The reference ledger and outputs come from the **prompt alone**.
- Reference block keys are recomputed from reference tokens with vLLM's key function, captured
  **before** any injection.
- The shadow worker computes each written value from the slots it actually read through
  engine-supplied addresses, and samples tokens from that digest. Writers that another request
  reads in the same step are executed first.

**Checks:**
- **O1:** engine output tokens = reference outputs.
- **O2-read:** each observed slot = its ledger value.
- **O2-publish:** each advertised block = the ledger entry for its key.
- **unknown-key:** a published key that matches no reference history.

**Known limits of E9:**
- Addresses still come from the manager peek (`get_block_ids`), not from `SchedulerOutput`.
- It uses Python `hash()`.
- It checks only full blocks at publish.
- It has no generations, so no `stale-ref` label.

| Variant | Workloads | Result (workloads with each check firing) | Time |
|---|---|---|---|
| Priority sync, stock 0.35.0 | 5,000 | publish-uninit 12, read-uninit 3, unknown-key 3, **O1-output-mismatch 3**, publish-wrong-history 1 | 251 s |
| Priority sync, fix ported | 5,000 | **0** | 251 s |
| Priority async, stock | 5,000 | publish-uninit 9, read-uninit 1, publish-wrong-history 1, unknown-key 1, **O1-output-mismatch 1** | 423 s |
| Priority async, fix ported | 5,000 | **0** | 288 s |
| FCFS async | 3,000 | **0** | 210 s |
| Key-collision injection, random (FCFS) | 3,000 | **unknown-key 3,000**, O1 0 | 84 s |

**What E9 shows:**
- #73405 changes delivered output tokens (O1) in some workloads, judged by an oracle that shares
  only the prompt with the engine. The violation is semantic, not an artefact of the checker
  reading engine state.
- The claim check (O2) fires on 4× (sync) and 9× (async) more workloads than O1. Most poisoned
  claims are never consumed into output: they are **latent**.
- The negative controls produce no false positives.
- Keys are recomputed with the pinned original function, so a corrupted key function is caught in
  every workload (`unknown-key`), even with no actual collision and no output change. Caveat: any
  *legitimate* upstream change to the hash scheme trips the same check. The pinned key copy is per
  engine version, and an `unknown-key` storm after an upgrade means the contract changed. Triage
  it; don't report it as a bug.
- Raw outputs: `spike/arch/results/e9_*.txt`.

### Source facts verified for the happens-before model (vLLM 0.35.0)
- `vllm/model_executor/layers/attention/attention.py:590–630`. Each attention layer calls
  `unified_kv_cache_update` (writes the current K/V) and then `unified_attention_with_output`. A
  dummy tensor dependency orders the two.
  - Exception: backends with `forward_includes_kv_cache_update` write inside the attention op.
  - Exception: KV-sharing layers skip the write.
- `vllm/v1/worker/gpu/model_runner.py`, per step on one stream, in this order:
  1. `new_block_ids_to_zero` zeroing (1399–1401).
  2. `copy_kv_cache_blocks_inplace` for copy-on-write (1406).
  3. `prepare_inputs` and `prepare_attn`.
  4. `model_state.preprocess_state`, the Mamba pre-copy (1971).
  5. The forward pass.
  6. Sampling.
  7. `postprocess_sampled` → `model_state.postprocess_state`, the Mamba post-align after sampling
     (1851).
- The Mamba hooks are in `vllm/v1/worker/gpu/model_states/mamba_hybrid.py`:
  - `preprocess_state` at line 180 → `preprocess_mamba_align_fused_kernel` and `run_fused_precopy`.
  - `postprocess_state` at line 387 → `run_fused_postprocess_align`.
- `VLLM_BATCH_INVARIANT` exists in 0.35.0 (`vllm/envs.py:651`).
- `vllm/v1/worker/cpu/*` is a separate CPU worker implementation, not the GPU runner.
- vLLM's own random scheduler fuzzer (`tests/v1/core/test_priority_scheduler_random.py`) checks
  only structural validity.

## Stage 0: `idcheck/` (2026-12-25)
The E9 oracle rebuilt as a package: blake2b model M, addresses from `SchedulerOutput` (not the
manager peek), claim lifecycle, storage generations, JSON replays, shrinker. All runs from WSL with
`--check-addr`, seeds 0..N-1: `python -m idcheck campaign --n N [--async] [--policy fcfs] [--variant V]`.
Numbers below are **workloads in which each check fired**.

| Variant | N | Result |
|---|---|---|
| stock, priority, sync | 5,000 | orphaned-claim:uninit 12, unsatisfied-consume:uninit 3, read:uninit 3, unknown-key 3, output-mismatch 3, ready-mismatch:wrong-history 1 (12 workloads with any violation) |
| stock, priority, async | 5,000 | orphaned-claim:uninit 9, unsatisfied-consume:uninit 1, read:uninit 1, unknown-key 1, output-mismatch 1, ready-mismatch:wrong-history 1 (9 workloads) |
| fix:73405, priority, sync / async | 5,000 each | 0 / 0 |
| fix:73405, FCFS, async | 3,000 | 0 |
| stock, FCFS, async | 3,000 | 0 |
| inject:keycollide, FCFS (random) | 1,000 | unknown-key 1,000; output-mismatch 0 |
| `--selftest` (one slot corrupted per run) | 200 | read:wrong-history 200 |

- O2 and O1 counts are the same as E9's (12 / 3 sync, 9 / 1 async).
- `unknown-key` on stock is downstream of #73405: uninitialised reads change delivered tokens, and
  the engine then hashes a history the reference never had (seed 695: first bad read at step 31,
  unknown-key at step 44).
- Directed key collision: `ready-mismatch`, `unknown-key`, `read:wrong-history`, `output-mismatch`.
- `SchedulerOutput` addresses against `get_block_ids()`: 0 mismatches in 3,533,295 request-steps
  over the 27,200 runs. `unmodeled` statuses: 0.
- Shrink of seed 695 (orphaned-claim): 14 requests / 1,137 tokens to 6 / 371 (1,612 runs); two
  replays byte-identical.
- **Two checker problems found on the way.** (1) A claim published on output delivery, over
  positions already executed, stayed Pending and was reported as orphaned on about 1,578 of 5,000
  stock async workloads. Such claims are now Ready at publish (the oracle tracks how far each
  producer has executed). (2) Appends from parallel processes interleave on `/mnt/c`; `runs.jsonl`
  is now written under `flock`.
- **Environment.** Windows C: reached 0 GB free during one campaign and WSL failed with I/O errors.

## Stage 2: Mamba gate G1 (2026-12-25/26)
**Setup.** Hybrid (attention + Mamba, align mode) profiles; vLLM 0.35.0; priority scheduling.
Both arms carry `fix:73405` so #73405 can't mask the result. Treatment adds `revert:70068`
(monkeypatch of `MambaManager._decode_resume_block_idx`, restoring #70066). A1 (vLLM copy,
zeroer and Mamba copy kernels on int64 under `TRITON_INTERPRET=1`) passed first
(`spike/arch/a1_copy_kernels.py`). Plain random search, 3 WSL processes.

**Campaign** (`python -m idcheck campaign --model hybrid --variant V [--async] --seed0 S --n N`, rows in `runs.jsonl`):

| Arm | Mode | Workloads | Flagged | `mamba/…wrong-history` | O0 | `output-mismatch` |
|---|---|---|---|---|---|---|
| fix:73405 | sync | 3,000 | 0 | 0 | 0 | 0 |
| fix:73405 | async | 3,300 | 0 | 0 | 0 | 0 |
| fix:73405,revert:70068 | sync | 12,951 | 160 | 160 | 0 | 24 |
| fix:73405,revert:70068 | async | 25,409 | 1,384 | 1,384 | 0 | 195 |

First async hit at seed 4 (seconds); first sync hit at seed 214. Violating claims are
published from `cache_blocks_on_free` (the preemption path of #70066).

**Attention `wrong-history` in the treatment** (330 async / 35 sync runs) never appears
without a Mamba `wrong-history` and always follows it in step order: the shadow model feeds
Mamba output into later attention layers, so a wrong state propagates into attention KV. One
root cause, not a second bug.

**Control on every flagged seed** (`spike/arch/g1_control.py`, output `spike/arch/g1/`;
address check with `TRITON_INTERPRET=1` on the first 150 seeds per arm):

| Mode | Control (fix:73405) | Treatment rerun (150 seeds) | Addresses / indices checked | Mismatches |
|---|---|---|---|---|
| sync | 160 of 160 clean | 150 of 150 `wrong-history` | 125,877 | 0 |
| async | 1,368 of 1,368 clean | 150 of 150 `wrong-history` | 124,689 | 0 |

**Shrink and replay.** `replays/d4790aff1db6840d.json` (5 requests, 759 tokens) shrank in 645
runs to `replays/0f6a67d4cc3c187f.json` (3 requests, 254 tokens, async). Replay: same single
`mamba_state` `ready-mismatch:wrong-history` at step 52, `identical: true`; with the variant
switched to `fix:73405` (`spike/arch/g1/shrunk_control.json`): clean.

**Verdict: G1 passed.** Caveats: O0 is our own structural proxy (uninit / stale-ref /
null-block), not KVGuard itself; #70066 is a known, fixed bug, so G1 shows sensitivity, not
novelty (that is G4). Address-check throughput under the interpreter: ≈12 runs/min/process.

## Stage 3: faithful tier and gate G2 (2026-12-26)

### Setup
`idcheck/faithful.py` runs vLLM 0.35.0's own GPU-worker state code on int64 shadow tensors under
`TRITON_INTERPRET=1`. Only the model forward is shadowed, by the same `worker.execute` as the fast
tier. Both tiers log every read, write, claim, violation, sample and output through the oracle;
the first differing event (or status) is a `tier-divergence`, saved as a replay with `tier: paired`.

| Real vLLM code | Harness code (blind spot) |
|---|---|
| `GPUModelRunner.finish_requests`, `add_requests`, `update_requests`, `postprocess_sampled` | batch order, `query_start_loc`, one logit per request, no CUDA-graph padding |
| `RequestState`, `BlockTables` (staged writes, gather, slot mapping) | model forward |
| prefill-input, position, sampled-token, chunked-prefill and `post_update` kernels | |
| `KVBlockZeroer`; `_block_copy_runs` + `_copy_runs_kernel` | the few lines of `copy_kv_cache_blocks_inplace`'s CUDA branch that call them |
| Mamba pre-process, pre-copy, post-align, aligned-index kernels; `MambaPrefillCheckpointBuilder` | the checkpoint state write itself (no exporter kernel) |

Two changes from vLLM's defaults: `_TEMPORAL_TILES` 16 → 1 (same bytes copied; the interpreter runs
tiles one by one), and one temporal Mamba state per layer (no conv state, so the shifted-window copy
is not run; it only differs from a plain copy with speculative decoding).

Shadow storage is one `[blocks, block_size]` tensor; a Mamba state is slot 0 of its block. On
reallocation a slot keeps its bytes and is marked stale (stored as `~value`), so kernel copies carry
staleness with the data.

### Commands (WSL, `HF_HUB_OFFLINE=1 TRITON_INTERPRET=1`)
```
python -m pytest -q                                   # 32 passed
sh spike/arch/g2_campaign.sh                          # paired campaign, three processes, under 2 h
python spike/arch/g2_accept.py inject|buggy|coverage  # outputs in spike/arch/g2/*.jsonl
python -m idcheck replay --tier faithful replays/0f6a67d4cc3c187f.json
python -m idcheck campaign --n 1500 --faithful-share  # tier router
```

### G2 results
**Injected worker-side fault** (`inject:slotmap`: one request slot's `compute_slot_mappings` output is
one block further on; `fix:73405`, same seeds in both tiers):

| Profile | Seeds | Fast tier flagged | Faithful tier flagged |
|---|---|---|---|
| attn | 100 | 0 | 100 |
| hybrid | 30 | 0 | 30 |
| faithful | 100 | 0 | 100 |

**Paired campaign, `fix:73405`:** 2,600 runs, all clean, **0 divergences**.

| Profile | Sync | Async | Faithful s/run, mean / median / max (three processes) |
|---|---|---|---|
| attn | 500 | 500 | 3.0 / 2.7 / 7.9 |
| hybrid | 500 | 500 | 14.4 / 13.8 / 34.1 |
| faithful | 300 | 300 | 2.4 / 2.2 / 6.8 |

One process alone, six seeds each: attn 2.6, hybrid 12.7, faithful 1.8 s per paired run. The fast
tier is about 0.05 s per attention run. Raw rows: the 2,600 lines of `runs.jsonl` starting at line
73,720 (lines 73,461–73,719 are a first attempt that crashed, see H2; discard them).

**Paired runs where bugs fire** (where the tiers are most likely to disagree), 0 divergences:

| Variant | Seeds | Result in both tiers |
|---|---|---|
| stock, the seeds known to violate (#73405) | 12 sync, 9 async | all violation |
| `inject:keycollide`, attn | 100 | all violation |
| `fix:73405,revert:70068`, hybrid, G1-flagged seeds | 25 sync, 25 async | all violation |
| stock, attn seeds 0–249 sync and async; faithful 0–149 | 650 | clean |
| stock, hybrid 0–39 | 40 | 39 clean, 1 violation |

**What the clean runs exercised** (`fix:73405`, faithful tier):

| Profile (seeds) | Copy-on-write blocks | Zeroed blocks | Mamba pre-copies | Prefill checkpoints |
|---|---|---|---|---|
| attn (100) | 0 | 0 | — | — |
| hybrid (30) | 53 | 1,764 | 385 | 115 |
| faithful (100) | 150 | 1,764 | 447 | 48 |

**G1 replay** `0f6a67d4cc3c187f.json`: fast, faithful and paired all give
`mamba/ready-mismatch:wrong-history` with identical violations; with `fix:73405` alone the faithful
tier is clean.

**Router** (`--faithful-share`, default 0.2): 1,500 stock attn seeds took 152 s, with 5 finding
reruns, 18 sampled clean reruns and 17 own-profile runs (32 s, 21%). The share covers the own-profile
runs only; reruns come on top (faithful time in total: 85 s).

### Triage (bring-up and campaign)
| # | Symptom | Class (§4) | Cause and fix | Regression |
|---|---|---|---|---|
| H1 | divergence, stock seed 695: a read of a reallocated block gave a value in the fast tier, nothing in the faithful tier | faithful harness | I erased the block on reallocation; real memory keeps its bytes. Now marked stale | `test_stale_bytes_survive_reallocation_in_both_tiers` |
| H2 | segfault at hybrid seed 11 (both processes) | faithful harness | `_block_copy_runs` returns a column-major array when a step has two or more copies; the kernel reads it row-major. On CUDA, `async_tensor_h2d` packs it while staging into pinned memory; this host has none. Now packed explicitly | `test_two_copy_on_writes_in_one_step` |

Fast-model bugs: 0. Real worker-side bugs: 0. Untriaged: 0.

H2 note, **not verified on a GPU and not a bug claim**: vLLM depends on pinned-memory staging to make
that array contiguous. A CUDA host where pinning is unavailable would reach `.to(device)` with a
column-major tensor. Check this before raising it upstream.

### Limits
- CPU interpreter: kernel programs run one at a time, so no intra-kernel races.
- Not run: CUDA-graph padding and dummy rows, speculative decoding (post-align launches with
  `num_accepted = 1`), conv Mamba state, the checkpoint exporter kernel, sliding window.
- Attention and Mamba share the shadow tensor, so zeroing a Mamba block clears its state slot. Real
  overlay behaviour depends on the model's layout and was not checked.
- Copying from a stale source differs on paper: the fast `Oracle.copy` yields "no value", the kernel
  carries the old bytes. Both label it `uninit`; no run has hit it.
- Attention copy-on-write and zeroing never happened on the attn profile.

## Stage 4: offload (P4) and gate G3

2026-12-26. vLLM 0.35.0, CPU only. `W` below is the WSL prefix from docs/README.md plus
`TRITON_INTERPRET=1`, run from the project root.

### V3: what orders offload work in 0.35.0
Paths are under `site-packages/vllm/`.

**SimpleCPUOffloadConnector** (modelled):

| Step | Call | File:line |
|---|---|---|
| Per step, before forward | `handle_preemptions` then `bind_connector_metadata`; on preemption every pending load and store event is `synchronize()`d | `v1/worker/gpu/kv_connector.py:167`; `v1/simple_kv_offload/worker.py:411-429` |
| Loads | `start_load_kv`, after the forward launch. **No `wait_event`** | `v1/simple_kv_offload/worker.py:330-345` |
| Stores | `wait_for_save` records `_store_compute_done` on the compute stream; the copy stream `wait_event`s it (the #45704 fix, PR #46278) | `worker.py:347-369`; `v1/simple_kv_offload/copy_backend.py:126` |
| Transfer done | `Event().record(stream)` after the copy | `copy_backend.py:129` |
| Completion seen | non-blocking `event.query()` in `get_finished` (loads) and `build_connector_worker_meta` (stores), FIFO high-water mark | `worker.py:371-409, 431-444` |
| Scheduler learns | with that step's output: loads as `finished_recving`, stores as `completed_store_events` | `v1/simple_kv_offload/manager.py:1057-1081` |
| Reuse fence, store source | manager holds a block ref (`touch`) until the store event is processed | `manager.py:767, 826, 1225` |
| Reuse fence, freed blocks vs in-flight forward | async + KV consumer: blocks return to the pool only when `processed_step_seq` reaches the fence; no preemption of an in-flight request | `v1/core/sched/scheduler.py:213, 2426, 3362-3400` |
| Publish of host copy | host block hashes inserted only when the store event is processed | `manager.py:1122-1150` |

**OffloadingConnector** (read, not modelled; it fails closed): both directions
`stream.wait_stream(compute)` plus `wait_event(previous transfer)`
(`v1/kv_offload/cpu/gpu_worker.py:639-644`), completion by `end_event.query()` (:709), `wait()` is
`synchronize()` (:756), and `jobs_to_flush` are submitted and waited in `handle_preemptions`
(`distributed/kv_transfer/kv_connector/v1/offloading/worker.py:243-269`).

### #45704 and #47282 on 0.35.0
- **#45704 (store side): fixed** in 0.35.0 by PR #46278. Variant `revert:46278` removes the wait.
- **#47282 (load side): the worker code is unchanged** (loads still launch with no wait; the issue
  is open). On the paths modelled here it isn't reachable: the scheduler defers returning blocks
  while a forward is in flight, so a load is never given a block a queued forward still uses. The
  public reports of it involve sliding-window frees (handled separately by PR #47728) and
  speculative decoding; neither is modelled. So "stock is clean" says nothing about those paths.

### What was built
- `idcheck/offload.py`: vLLM's own `SimpleCPUOffloadWorker` methods and
  `DmaCopyBackend._copy_loop` run on fake streams and events. Every happens-before edge between
  streams comes from that code. Queued work (compute, store, load) executes in an order the edges
  allow, picked by a controller: `random` (each time, run a random enabled op with probability
  1/2) or `pct` (random stream priorities with d-1 change points, the host as a fourth thread).
- Oracle: `stale-store` (value at TR ≠ ledger), `war-race` (source reallocated, or written by a
  forward the copy doesn't wait for, between TS and TR; load over a block a queued forward uses;
  host block reused under a load), `unsatisfied-consume`, and `ready-mismatch`/`unknown-key` on host
  cache entries (claim types `cpu_block`, `cpu_state`).
- Fail closed: any other connector (`unmodeled(connector:...)`), a new field on the connector
  metadata (`unmodeled(offload_field:...)`), synchronous KV loads (`unmodeled(has_sync_kv_loads)`).
- `inject:fence`: the manager takes no pin on a store's source blocks. So that vLLM's own assertion
  doesn't end the run, pairs whose source lost its hash are dropped at completion.
- Profiles `offload`, `offload-hybrid` (hybrid attention + Mamba offload is supported in 0.35.0).

**Both tiers** share the offload code. The faithful tier differs as in Stage 3: forwards go through
vLLM's GPU-worker state code and the copies move the int64 shadow tensor that code uses.
**Cannot run on CPU:** `cuMemcpyBatchAsync` (`cuda_mem_ops.py`), real CUDA streams/events,
`register_kv_caches`, the disk backend. The order of calls in `ActiveKVConnector` is re-created in
`Offload.pre_forward`/`post_forward`, and its polling thread is not run.

### Harness bugs found and fixed (all first appeared as findings)
1. Claims published in `schedule()` over a copy-on-write destination were content-checked before the
   queued copy had run (`mamba/ready-mismatch:uninit`, 66 of 300 hybrid async). A claim is now
   checked only by a forward launched after it was published or re-homed.
2. Faithful tier: steps with no tokens skipped the worker's finish/zero/copy update (`No free
   indices`, shown as `tier-divergence`).
3. Faithful tier: vLLM's Mamba pre-copy kernel bypassed the write-race check, and the two tiers
   built different "blocks this forward uses" sets (`tier-divergence` under `revert:46278`).

### Commands
```
W python -m pytest -q                                     # 41 passed
W python -m idcheck campaign --n 2000 --model offload[-hybrid] --variant fix:73405 [--async] --seed0 500000
W python -m idcheck campaign --n 200 --model offload[-hybrid] --variant fix:73405 --tier paired --seed0 700000+200k [--async if k odd]
W python -m idcheck campaign --n 1000 --model offload[-hybrid] --async --seed0 600000+10000k \
    --variant fix:73405,{inject:fence|revert:46278} --ctl random | --ctl pct --depth {1,2,3}   # k = 0..4
```

### Detection: random vs PCT
Async scheduling, 5 seed ranges × 1,000 workloads per cell; the same workloads for every strategy.
"Rate" is the share of workloads with a P4 check (`stale-store`, `war-race` or
`unsatisfied-consume`); mean of the 5 ranges with min–max. "First" is the first flagged workload
index, per range.

| Bug | Profile | random | pct d=1 | pct d=2 | pct d=3 |
|---|---|---|---|---|---|
| inject:fence | offload | 1.6% (0.8–1.9) | 33.4% (31.1–36.2) | 34.3% (31.7–36.8) | 35.8% (33.4–37.9) |
| inject:fence | offload-hybrid | 2.9% (2.4–3.3) | 43.0% (41.3–45.0) | 48.8% (45.9–50.9) | 53.4% (51.7–54.7) |
| revert:46278 | offload | 2.7% (1.9–3.7) | 5.2% (4.6–6.2) | 5.4% (4.9–5.8) | 5.2% (4.0–6.4) |
| revert:46278 | offload-hybrid | **78.7%** (78.3–79.1) | 48.9% (48.2–50.1) | 66.8% (64.9–68.0) | 77.7% (75.3–80.7) |

- First detection, inject:fence: random at workload 25–138 (attention) and 1–40 (hybrid); PCT at
  0–8. revert:46278 attention: random 3–58, PCT 0–96; hybrid: all strategies at 0 or 1.
- **PCT does not always win:** on the hybrid revert, random matches or beats it at every depth.
- Cost per workload is the same (a 1,000-workload cell took 75–100 s for every strategy).
- Delivered-token mismatches (O1) under revert:46278, 25,000 hybrid-profile workloads per four
  strategies: 120–295 per 5,000; attention 4–14 per 5,000.
- This is not the Stage 6 evaluation: the generator, and `random`'s 1/2 probability, were written
  knowing what offload bugs look like.

### Controls (`fix:73405`, CPU offload on)
| Profile | Tier | Runs (sync + async) | Clean | step_cap | Violations | tier-divergence |
|---|---|---|---|---|---|---|
| offload (attention) | fast | 4,000 | 4,000 | 0 | 0 | n/a |
| offload-hybrid | fast | 4,000 | 3,992 | 8 | 0 | n/a |
| offload (attention) | paired | 2,000 | 2,000 | 0 | 0 | 0 |
| offload-hybrid | paired | 2,000 | 1,997 | 3 | 0 | 0 |

- About 3 s per paired attention run and 6.5 s per paired hybrid run.
- **Non-offload results unchanged:** 600 seeds each of attn `stock` sync (12 flagged in the log),
  attn `fix:73405` async, hybrid `revert:70068` async (100 flagged) and hybrid `fix:73405` sync give
  the same status and check names as the rows already in `runs.jsonl`: 0 of 2,400 differ.
- Replays: `replays/55b0edb9d8040517.json` (inject:fence) and `replays/d8108ccb47b1aa76.json`
  (revert:46278) give identical violations in both tiers, and are clean under `fix:73405`.

### Triage: the step_cap runs (a stall, not a state violation)
Seen in seeds 500157 (sync) and 500890 (async), hybrid: nothing is scheduled for hundreds of steps.
In 500157 the load completed and was reported, then a preempted request (`r10`, resumed through a
host hit) and a second loaded request both hold blocks in `kv_holding_waiting`, nothing is running,
3 of the pool's blocks are free, and the head can't allocate, so neither ever runs. `r10`'s history:
`PREEMPTED` → `WAITING_FOR_REMOTE_KVS` (computed 80) → `PREEMPTED` again, holding blocks
(`scheduler.py:3870`). This looks like a head-of-line deadlock in vLLM 0.35.0's scheduler with CPU
offload and a very small pool (16 blocks). **Not confirmed outside this harness**, only 500157's
queues were inspected, and it is a liveness issue outside the oracle's scope. No bug claim.

### Not done
- `OffloadingConnector`, the disk backend, lazy offload, TP/PP (multi-worker store counting).
- Synchronous loads, aborts, speculative decoding, sliding window: so the reported conditions of
  #47282 are not covered.
- Write-race check covers forwards' token and state writes. Zeroing and copy-on-write into a store
  source are covered only through the reallocation check.
- The load-over-live-block check covers attention blocks, not Mamba state blocks.
- A transfer is one instant (TR = TE); a partly copied block is not modelled.

### Stall triage

2026-12-26. **Verdict: a real scheduler liveness bug in vLLM 0.35.0 and in main (`89353a379`), not a
harness artefact.** The harness's own block sizes are ones `vllm serve` would not produce; the stall
also occurs with block sizes it does accept, but that needs a non-default `--prefix-match-unit`.

**Mechanism** (line numbers: 0.35.0)
1. A hybrid request starts an async host load. Its reservation (`_request_remaining_blocks`,
   `scheduler.py:1513, 1624`) is taken before the loaded blocks are cached.
2. The loaded hit ends inside a Mamba block. At promotion, `_cache_partial_tail_block` marks a
   copy-on-write (`single_type_kv_cache_manager.py:2771`), so the request needs one more block
   (:2279) than was reserved. Meanwhile another load was admitted into that block.
3. The head of `kv_holding_waiting` fails `allocate_slots` and the loop breaks (`scheduler.py:1540`).
   Only running requests can be preempted (:1891) and none is running, so no block is ever freed.
   Every later request waits behind it until a client aborts.

In the reproducer, request A needs 0 blocks before promotion and 1 after, with 0 free. The earlier
text above says `r10` was "`PREEMPTED` again": that is only the status a promoted, previously
preempted request gets (:3870), not a second preemption.

**Reproducer** (`spike/arch/stall/repro.py`, no `idcheck` imports; output in `repro.out.txt`):
vLLM's scheduler and `SimpleCPUOffloadConnector` scheduler side, stub worker. Two prompts (49 and 113
tokens) are computed once, the GPU prefix cache is reset, and both come back together. Block size 32,
Mamba block 32, `--prefix-match-unit 16`, 9 blocks, `max_model_len` 160.

| Run (1,944 scenarios each) | 0.35.0 | main |
|---|---|---|
| FCFS, async scheduling | 24 stalls | 24 stalls |
| priority | 24 | 24 |
| synchronous scheduling | 24 | 24 |
| `--prefix-match-unit` unset (default) | 0 | 0 |
| `--max-num-inflight-kv-loads 1` | 0 | 0 |

`scale.py`: also stalls with 21 blocks and prompts of 49 and 497 tokens; none found for 977 or 1,969.

**Harness seeds** (`probe.py`, `sweep.py`; nothing written to `runs.jsonl`)
- Deterministic. The 8 `fix:73405` seed/mode runs in `runs.jsonl` that were replayed all end the same
  way: nothing running, two requests in `kv_holding_waiting`, both loads done, head needs more than is
  free. 500157 and 501278 also stall in the faithful tier.
- Per 4,000 sync `offload-hybrid` workloads: priority `fix:73405` 6, priority `stock` 6, FCFS
  `fix:73405` 8. So the harness's preemption patch is not the cause.
- 0 stalls in 4,000 each: offload removed (FCFS), attention-only offload (FCFS), Mamba block set equal
  to the attention block (FCFS).
- Fed back to the scheduler: sampled tokens, `finished_recving` (only once vLLM's own worker code sees
  the load event complete) and completed store events. No `finished_sending`, no `invalid_block_ids`.
  The reproducer stalls without any harness code.

**Configuration**
- Harness: Mamba block 32 with attention block 16. With prefix caching, `vllm serve` overwrites the
  Mamba block size with the attention block size (`platforms/interface.py:1204`). Its 16-block pool
  with `max_model_len` 2048 would also fail the startup memory check
  (`kv_cache_planning.py:99-135`).
- Reproducer: equal block sizes, `resolve_kv_cache_block_sizes` accepts `prefix_match_unit` 16, and the
  pool passes the one-max-length-request check. Not run through `vllm serve` with a real hybrid model
  (no GPU); the KV groups are synthetic, as in vLLM's scheduler tests.

**Main and existing reports** (read-only; nothing posted)
- Main includes #75724 "Unify KV admission and reservation accounting" (merged, `e1f75835d`), which
  fixes other undercounts. It does not fix this one.
- [#65938](https://github.com/vllm-project/vllm/issues/65938) (open): same symptom; the maintainer
  attributes it to a sliding-window undercount, not to Mamba.
- [#71661](https://github.com/vllm-project/vllm/pull/71661) (open, needs rebase): preempts loaded
  waiting requests when nothing runs. By its description it would break this stall too; not tested.
- Related open or closed: #66724, #66379 (closed unmerged), #69777, #70256.
- No report of the Mamba partial-tail undercount was found in the searches run.

Main was run on CPU with 0.35.0's venv and compiled op wrappers mocked (`on_main.py`; checkout in
`~/idc/vllm-main`).

## Stage 5: campaign infrastructure (2026-12-26)

**Built:** `idcheck/campaign.py` (coordinator, fork-after-import pool, `Random` strategy),
`idcheck/store.py` (`campaigns.db`, importer, report), CLI `--workers --timeout --resume`, `report`,
`import-runs`. `run.py` keeps the run itself; `campaign()` moved out of it.

**Setup:** WSL, Ryzen 7 4800H, 6 workers. A k3s server was also running in WSL (about 0.2 of a core).
Commands below run from the repo root with the venv and `HF_HUB_OFFLINE=1`.

**Import:** `python -m idcheck import-runs` put 173,690 of 173,690 `runs.jsonl` rows into 38 `legacy:`
campaigns (24 s, database 21 MB; 25 MB after the runs below). `runs.jsonl` is left in place.

**Throughput** (`campaign --n 3000 --workers 6 [--model M --async]`)

| Profile | runs/s | 1,000-seed comparison run |
|---|---|---|
| fast, attention (sync) | 89.5 | 83.4 |
| fast, hybrid (async) | 27.4 | 26.1 |
| offload (async) | 50.6 | 62.4 |

- The first build measured 58.3 runs/s (attention). Three changes, none altering a result, took one
  run from 40 to 28 ms serial: cache `G` and `F`, test for claims before copying them in `consume`,
  and inline the label check in `Oracle.read`. The margin over 80 is small and laptop load can eat it.
- Memory: parent PSS 492–527 MB, workers 97 MB before the hash caches and 129–140 MB after;
  `MemAvailable` stayed above 3.4 GB. With the faithful tier and 3 workers: 220–240 MB each.

**Kill and resume** (`bash spike/arch/s5/kill.sh`, 3,000 seeds)
- `kill -9` of the coordinator: 678 rows committed, 0 processes left. `--resume` ran 2,322. Then
  `count(*), count(DISTINCT seed), min, max` = (3000, 3000, 0, 2999); state `done`.
- `kill -9` of one worker: `worker_deaths` 1, the seed was retried, (3000, 3000, 0, 2999), and the
  statuses equal the resumed campaign's (2,992 clean, 8 violation).

**Pool = serial** (`PYTHONPATH=. python spike/arch/s5/compare.py attn|hybrid|offload`): 6 workers
against the `runs.jsonl` rows for the same seeds and flags, comparing status and check names.

| Case | Seeds | Legacy rows compared | Seeds that differ |
|---|---|---|---|
| attention, stock, seeds 0–999 | 1,000 | 4,000 | 0 |
| hybrid, `fix:73405,revert:70068`, async | 1,000 | 1,300 | 0 |
| offload, `fix:73405,inject:fence`, async, random | 1,000 (from 600000) | 1,000 | 0 |

**Shrink** (#73405, `stock` replays; `python -m idcheck shrink replays/<sha>.json`)
- `6a1d42ab3c1c2059`: 7 → **3** requests. `eaf257fb26e4b5e8`: 7 → 3. `af2c0f4798e2941d`: 13 → 4.
- `39bb9bd347919665` and `34705e2db2f73d71` (14) stop at 6: the greedy shrinker has local minima.

**Classification** (`pytest tests/test_campaign.py`): a fault that makes vLLM's scheduler raise →
`engine-exception`; one that makes `idcheck`'s step loop raise → `harness-exception`; a sleep past
`--timeout` → `harness-timeout`; a worker that dies on every try → `harness-exception` (`WorkerDied`).
The side is now the deepest traceback frame that is in vLLM or `idcheck`, so a library called from
vLLM counts as engine. Status names changed from `engine_exception`/`harness_error`; no row or replay
had used them.

**Differences from v1 §6 and limits**
- One `runs` row per seed instead of `run_batch`; `findings` keeps the first seed and a count per
  (campaign, tier, signature). No `bench_result`, `min_replay_sha` or triage status yet.
- The strategy interface is `next(seed, corpus, feedback)`: resume replays by seed. The coordinator
  passes no corpus or feedback yet; Stage 6 has to wire that, and a feedback-driven strategy will
  also need its corpus stored to resume.
- No stop after K harness errors; no per-batch summary.
- `--seconds` leaves a campaign `running` (resumable).

## Stage 5b: path coverage (2026-12-26)

**Question:** can the checker model sliding-window attention, `OffloadingConnector` and synchronous
KV loads, find a fault planted in each, and stay quiet on `fix:73405` without one?

**Answer:** yes for the first two parts. The controls are not all quiet: every non-clean run is in one
of two vLLM 0.35.0 behaviour candidates (A and B below). Neither is confirmed on a GPU or searched
upstream. vLLM was not changed. `bench/heldout.json` was not opened or edited, and no held-out issue,
PR, diff or release note was read.

### Source facts (vLLM 0.35.0; paths under `vllm/`)

| Fact | Where |
|---|---|
| `SlidingWindowManager` frees blocks behind the window and puts `null_block` in the table | `v1/core/single_type_kv_cache_manager.py:801-860`, `1072`, `1317` |
| Connector call order: handle_preemptions, bind, sync loads, forward, async loads, prepare_store_kv, get_finished | `v1/worker/gpu/kv_connector.py:160-322` |
| `handle_preemptions`: submit flushed and deferred stores, then wait for `jobs_to_flush` | `distributed/kv_transfer/kv_connector/v1/offloading/worker.py:243-269` |
| A finished request's stored blocks are fenced by flush, not by ref count | `.../offloading/scheduler.py:1300-1347`, `1622-1676` |
| Sync loads exist only if `sync_load_budget_bytes` > 0 (default 0) | `.../offloading/scheduler.py:1006-1013`; `v1/core/sched/scheduler.py:1634` |
| New blocks are zeroed in `update_requests`, which runs before `kv_connector.pre_forward` | `v1/worker/gpu/model_runner.py:1399-1401`, `1883`, `2177`/`2201` |
| Zeroing is on for the whole engine if any cache config needs it (hybrid does) | `v1/core/kv_cache_planning.py:1477-1479` |
| `vllm serve` sets the Mamba block size to the attention block size | `platforms/interface.py:1204` |

### Rules added
- **Window:** a token sees itself and the `window - 1` before it. The ledger folds only those values.
  Positions behind the first live block may be null; reading them is wrong; addresses are compared
  from the first live block. Full + sliding window + Mamba is `unmodeled`.
- **OffloadingConnector (P4):** vLLM's own scheduler, `CPUOffloadingManager`, connector worker and
  transfer handlers run on fake streams and events, so the happens-before edges are vLLM's code. A
  store's source must keep its content until the transfer reads it; the flush wait is the edge that
  allows reuse. Zeroing and copy-on-write run on the compute stream before `pre_forward`.
- **Sync loads:** the forward must wait for the load.
- **Not run:** connector mid-step polling (it only delays reports).

### Injected faults (`bash spike/arch/s5b_inject.sh`; table from `python spike/arch/s5b_inject_report.py`)

Seed0 920000, runs that found the fault / runs.

| Fault | Profile | Fast sync | Fast async | Paired sync | Paired async |
|---|---|---|---|---|---|
| `swa-free`: window frees one block too many | swa | 230/300 | 49/300 | 111/150 | 23/150 |
| `swa-free` | swa-full | 238/300 | 51/300 | 118/150 | 23/150 |
| `swa-free` | swa-hybrid | 206/300 | 45/300 | 105/150 | 19/150 |
| `noflush`: flush submits but does not wait | offloading | 15/1,000 | 2/1,000 | 4/150 | 0/150 |
| `noflush` | offloading-sync | 15/1,000 | 1/1,000 | 0/150 | 0/150 |
| `earlysync`: forward does not wait for the sync load | offloading-sync | 74/300 | 75/300 | 37/150 | 37/150 |

`noflush` is rare: its paired detection rests on the sync-scheduling `offloading` profile.

The same profiles are clean without the injection (controls below). Small regression tests:
`tests/test_paths.py`.

### Controls on `fix:73405` (`bash spike/arch/s5b_controls.sh fast|paired`)

Fast: seeds 900000+ (sync) and 901000+ (async), 1,000 each. Paired: 910000+ and 911000+, 150 each.
Tier divergences: **0**. `step_cap` rows: **0**.

| Profile | Fast clean / 2,000 | Paired clean / 300 | Non-clean |
|---|---|---|---|
| swa | 2,000 | 300 | none |
| swa-full | 2,000 | 300 | none |
| swa-hybrid | 2,000 | 300 | none |
| offloading | 2,000 | 300 | none |
| offloading-sync | 2,000 | 300 | none |
| offloading-hybrid | 1,958 | 297 | B: 42 fast, 3 paired |
| offloading-hybrid-sync | 1,774 | 267 | A: 187 fast, 28 paired; B: 39 fast, 5 paired |

Totals per path: sliding window 6,000 fast / 900 paired; `OffloadingConnector` (async loads) 4,000 /
600; sync loads 4,000 / 600.

### Triage (`python spike/arch/s5b_triage.py`: 0 rows left unexplained)

**A. Sync load on hybrid: admission passes, allocation raises.** `ValueError: Cannot get 1 free blocks
from the pool` out of `scheduler.schedule()`. Admission
(`single_type_kv_cache_manager.py:2219`, `MambaManager.get_num_blocks_to_allocate`) counts one block
fewer than allocation (`:441`, external then new) takes. vLLM-only reproducer, no `idcheck`:
`cd ~/idc/vllm-src && python -P <repo>/spike/arch/syncload/repro.py` — pool 7 raises, pool 6
refuses, pool 8+ is fine; async loads and attention-only are fine. Needs a non-default
`sync_load_budget_bytes`. Replay: `replays/70df65a229bf52d4.json`.

**B. New block zeroed before the store that reads it is flushed.** Hybrid only (zeroing on).
`update_requests` zeroes a reallocated block; `handle_preemptions` submits or waits for the store of
that block's old content later in the same step. The store then copies zeros or the new owner's state,
and the CPU tier publishes it under the old key. Two forms: the store is still deferred, or it was
submitted last step and is still in flight. Evidence: skipping the zeroing for exactly those blocks,
with the same random draws, makes every B run clean. The classifier reruns paired rows in the fast
tier (no divergences, so the verdicts match). Replay: `replays/ca1d5afd5af42357.json` (identical in
fast; also a violation in paired). Limits: the shadow store overlays attention and Mamba in one
tensor; not run on a GPU, where a 1-step-old copy has usually finished but no edge guarantees it.

**Harness bugs found and fixed** (all before the numbers above): window range in the worker; window
profile pool smaller than vLLM admits; faithful null-block order; copy of a stale slot; zero/CoW
order against sync loads; store trace logging Mamba leftovers; dedup by `id()` of a temporary tuple
(older, made reports nondeterministic); `np.int32` in paired JSON; unequal Mamba/attention block
sizes in a profile; hash-seed nondeterminism (`PYTHONHASHSEED=0` is now set by the CLI); a store
created and flushed in the step that reallocates its source read correct bytes as `uninit`
(seed 901972; test in `tests/test_paths.py`); with async scheduling the fast tier reported
`null-block` at schedule time and the faithful tier at execute time (6 `tier-divergence` rows in the
`swa-free` campaigns, all gone after the fix; test added). The controls have no `null-block` report,
so that last fix cannot change their results and they were not rerun.

### Unchanged results
`python spike/arch/s5/compare.py attn|hybrid|offload`: 0 of 1,000 seeds differ in each case (4,000,
1,300 and 1,000 legacy rows). `pytest`: 56 passed.

**Note:** resetting the Stage 5b campaigns also deleted the Stage 5 acceptance campaign
`attn-20261226-041826-4788` (seeds 2,000,000+). It was rerun under the same id: 3,000 seeds, 2,992
clean, 8 violation, 6 findings identical to the originals. Its timestamps and `secs` differ.

### Still `unmodeled` or not exercised
- Fail closed: speculative decoding; P/D and every connector other than `SimpleCPUOffloadConnector`
  and `OffloadingConnector`; full attention + sliding window + Mamba; unknown `SchedulerOutput`,
  connector-metadata and offload-job fields; `has_sync_kv_loads` without `OffloadingConnector`.
- Not exercised: `SimpleCPUOffload` with a sliding window (it has no sync loads); disk, filesystem and
  remote tiers; `blocks_per_chunk` > 1; more than one worker, TP or PP; aborts; load failures; lazy
  offload; other KV cache group types.

### Stage 5b candidates A and B: blind-check verdict (2026-12-26)
Compared in a separate pass with access to the held-out issues; verdict in
`spike/arch/blind-check/verdict.md`. The search side stays blind.
- **Held-out overlap:** neither A nor B is the same bug as any held-out entry. Both are
  "related" (same code path, different root cause) to one held-out entry; all others unrelated.
- **A = vLLM issue #70742**, fixed by PR #70743 (merged 2026-12-08; in v0.36.0). The check
  hand-ported the fix into 0.35.0: the pool-7 reproducer then refuses admission instead of raising.
- **B = vLLM issue #59409**, fixed by PR #59410 (merged 2026-12-07; in v0.36.0), with
  third-party GPU reproductions on hybrid models with `OffloadingConnector`. B is **not** a
  harness artefact: 0.35.0 aliases cache groups from byte 0 (`v1/worker/utils.py:596-642`,
  `v1/core/kv_cache_planning.py:544`), and `KVBlockZeroer` zeroes attention pages of a block id
  (`v1/worker/utils.py:105`) before `handle_preemptions` drains pending stores
  (`v1/worker/gpu/model_runner.py:1399-1401` vs `:2177`). Attention→attention reuse needs no
  overlay at all.
- **Reading:** two blind rediscoveries of real 0.35.0 bugs by generic random search, neither
  aimed at. Not new (G4 still open). Not yet done: check that B's violations disappear when the
  adapter models the v0.36.0 ordering.

## Stage 6a: search strategies on the dev set, then frozen (2026-12-26)

**Question:** on the seven dev bugs, with equal wall-clock budgets, does any v2 §5 strategy find a bug
sooner, or find more violation signatures, than random generation?

**Answer:** `pct` does on the offload-side bugs (`inject:fence` clearly; #45704 and candidate B
weakly). `dependency` and `conflict` never do. All seven dev bugs are easy for random: its median
time to detection is 0.2–15 s, and it detects in 70 of 70 cells.

### What was built
- `idcheck/strategies.py`: `random`, `novelty`, `dependency`, `conflict`, `pct`, `targeted`, all
  `next(seed, corpus, feedback) -> RunSpec`.
- Feedback: `run(spec, life=True)` returns claim-lifecycle tuples (claim type, transition, generation
  distance, Pending-window length, tier) and the windows in which a claim was Pending or a store was
  in flight. The oracle hooks only append; no check reads them.
- Corpus: table `corpus` in `campaigns.db`, written in the same transaction as the runs, so
  `--resume` rebuilds it. `novelty` keeps runs with a new tuple or check name; `dependency` and
  `conflict` keep the last 64 small runs with an open window.
- `python -m idcheck campaign --strategy NAME --budget SECS`.
- `spike/arch/s6/eval.py` (run via `spike/arch/s6/run.sh`): one campaign with one worker per cell,
  4 cells at once in shuffled order, scratch databases in `~/idc/s6eval` (not `campaigns.db`).

### Strategy notes
- `pct`: on offload profiles, the existing PCT controller with depth 1–3. Without offload, vLLM
  leaves one order per lag choice, so `pct` only draws sync or async (ignoring the bug's setting).
- `conflict`: preemption and block reuse only; the driver has no aborts.
- `novelty`'s corpus saturates at 4–14 runs: the lifecycle tuples are few.
- Tuning (dev set only, 3 seeds, half budgets): `dependency` and `conflict` now draw a fresh spec half
  the time and do not keep parents over 12 requests. Nothing else was tuned.

### Dev set, 10 seeds per cell
Profiles: #73405 `attn` `stock` sync; #70066 `hybrid` async; keycollide `attn` sync; fence and #45704
`offload` (attention) async; A `offloading-hybrid-sync` sync; B `offloading-hybrid` sync. A is
detected only as the "free blocks" `engine-exception`, B only as a violation that disappears under
the `s5b_triage.py` zeroing counterfactual.

Each entry is **median seconds to detection / median runs before detection / mean distinct
violation signatures per cell**. Detections are 10/10 except where marked.

| Bug (budget) | random | novelty | dependency | conflict | pct | targeted |
|---|---|---|---|---|---|---|
| #73405 (90 s) | 14.8 / 296 / 3.5 | 21.5 / 340 / 3.6 (9/10) | 17.1 / 299 / 3.2 | 9.7 / 178 / 4.2 | 15.3 / 296 / 3.5 | 16.5 / 421 / 3.4 (9/10) |
| #70066 (30 s) | 0.91 / 3.5 / 6.2 | 1.62 / 8 / 5.4 | 1.49 / 5 / 5.6 | 1.24 / 5 / 6.4 | 3.07 / 15 / 5.4 | 2.10 / 10 / 6.2 |
| keycollide (5 s) | 0.16 / 0 / 1.2 | 0.14 / 0 / 1.4 | 0.14 / 0 / 1.2 | 0.13 / 0 / 1.2 | 0.14 / 0 / 1.1 | 0.12 / 0 / **3.9** |
| fence (20 s) | 2.06 / 26 / 7.0 | 1.36 / 16 / 6.6 | 2.30 / 26 / 5.5 | 1.80 / 21 / 6.7 | **0.24 / 0.5 / 11.1** | 2.10 / 31 / 7.3 |
| #45704 (20 s) | 1.70 / 21 / 4.1 | 1.23 / 11 / **7.2** | 1.50 / 15 / 4.9 | 1.81 / 19 / 4.2 | **0.60 / 6** / 5.2 | 2.02 / 24 / 5.0 |
| A #70742 (20 s) | 0.64 / 5 / 9.4 | 1.91 / 17 / 9.0 | 0.91 / 9 / 9.2 | 0.86 / 6 / 8.7 | 0.68 / 5 / **11.8** | 1.07 / 11 / 10.7 |
| B #59409 (40 s) | 1.04 / 9 / 10.5 | 2.94 / 25 / 11.3 | 1.32 / 11 / 9.6 | 1.26 / 11 / 11.0 | **0.71 / 4 / 11.9** | 1.74 / 18 / 11.3 |

Bold: better than `random` at one-sided rank-sum p < 0.05. Per-cell data, p-values and the union of
signatures: `spike/arch/s6/dev.json`.

| Strategy | Beats random on time to detection | On signatures per cell |
|---|---|---|
| pct | fence (p < 0.001), #45704 (p = 0.046), B (p = 0.015) | fence, A, B |
| novelty | none | #45704 |
| targeted | keycollide only (0.04 s, at run 0 for both: timing noise) | keycollide |
| dependency | **none** (flagged) | **none** |
| conflict | **none** (flagged) | **none** |

- About 100 comparisons at p < 0.05, uncorrected: expect a few by chance. Only the fence result is far
  outside that.
- No strategy beats random on #73405 or #70066 (`conflict`'s lower median on #73405 has p = 0.26).
- Median times of 1 s or less are a handful of runs; they rank the strategies poorly.

### Checks
- `pytest`: 66 passed (56 before, plus `tests/test_strategies.py`: seed determinism, clean runnable
  specs, resume with corpus for each strategy, feedback leaves the result unchanged).
- `compare.py attn|hybrid|offload`: 0 of 1,000 seeds differ each.
- Clean controls (`controls.json` + `controls_patch.py`, `fix:73405`, 5 profiles, 6 strategies, 2
  seeds, 15 s, frozen code): 10,360 runs, no result outside candidates A and B.
- Dev evaluation: 420 cells, 185,361 runs, 0 harness failures, 0 `step_cap`. Campaign time (sum of
  budgets) 3.75 h, about 1 h wall; tuning added roughly 0.7 h of campaign time.

### Freeze and 6b
`bench/strategies.lock.json`, sha256
`8b86ffa13f42366829e020fc1064f2d5f899ad04353b4744fed07c375379aecd`: hashes of `idcheck/**/*.py`,
`eval.py`, `run.sh`, `w.sh`, and the budgets.

```
bash spike/arch/s6/run.sh --seeds 10 --jobs 4 --bugs spike/arch/s6b/bugs.json \
    --patch spike/arch/s6b/patch.py --json spike/arch/s6b/heldout.json
```
The 6b run writes `bugs.json` (entries like `BUGS` in `eval.py`; `budget` 90 each) and
`patch.py`, which registers revert variants (append to `vllm035.VARIANTS`, install the hooks) and any
new `DETECTORS`, so no locked file changes. Only the detector part of `--patch` has been exercised.

### Limits
- Times were taken with 4 cells sharing a laptop; use runs-before-detection when load matters.
- fence and #45704 were evaluated on the attention offload profile only, not `offload-hybrid`.
- Distinct signatures for A and B include each other's family where the profile can hit both.
- `--faithful-share` refuses feedback strategies (its reruns rebuild a spec from the seed alone).
- A held-out bug on a path the harness does not model (speculative decoding, P/D, other connectors)
  cannot be evaluated by any strategy.

`bench/heldout.json` was not opened or edited (hashed only: unchanged). No held-out issue, PR or its
cross-references, and nothing from #59409, #59410, #70742 or #70743, was read.

## Stage 6b: held-out evaluation (2026-12-26)

**Question:** which of the six held-out bugs do the frozen oracle and strategies find?

**Answer:** as frozen, **1 of 6** (#31210), by all six strategies, almost always on the first run.
#72696 is found only after 6b restored 0.35.0's step order in `patch.py`, so it is not a
blind result. The other four need paths that fail closed. The held-out set does not separate the
strategies: nothing differs from `random`.

### Evaluability
| Held-out bug | On 0.35.0 | Verdict |
|---|---|---|
| #70440 load overwrites KV the drafter is writing | stock load has no compute wait (`simple_kv_offload/worker.py:330-345`) | not evaluable: the unfenced reader is the drafter; spec decode is unmodelled |
| #63653 never-written KV for sliding-window chunks | fixed (#63652, `offloading/store_triggers/candidates.py:192`) | not evaluable: the revert needs chunks of several GPU blocks; the harness ends those runs `unmodeled(offload_store_shape)` (probe in `reach.py`) |
| #53912 / #43559 MTP + prefix cache on hybrid | #53912 open; #43559 only partly fixed | not evaluable: spec decode (MTP) |
| #72696 / #70632 sync loads on hybrid Mamba | stock-buggy: Mamba pre-copy (`model_runner.py:1971`) precedes the sync load (`:2177`/`:2201`) | **harness gap**: the frozen harness orders the load first (the order of open PR #70633). Evaluated only with `stock-order:70633` |
| #31210 bad KV restored from CPU under load | fixed (#31341) | evaluable: `revert:31341` (no compute wait on the store stream; store submitted after the forward) |
| #43996 P/D + spec decode trims the wrong block | — | not evaluable: P/D and spec decode |

### Method
- Detection is differential: a run is non-clean on the bug variant and the same RunSpec is clean
  without the bug flag. No signature-keyed detector. Candidates A and B appear on both variants, so
  they do not count.
- Files: `spike/arch/s6b/{patch.py,bugs.json,reach.py,reach.txt,heldout.json,heldout.log}`.
  Both bugs run async (vLLM's default), budget 90 s.

### Reach check (`bash spike/arch/w.sh python spike/arch/s6b/reach.py`; 200 controller seeds)
| Scenario | Flagged on bug and clean on fixed (sync / async) | Labels | Also flagged by O0 |
|---|---|---|---|
| #31210 | 161 / 161 | stale-store:uninit, war-race, read:uninit, ready-mismatch (uninit, wrong-history), output-mismatch | 43 of 161 |
| #72696, frozen harness | 0 / 0 | none | — |
| #72696, order restored | 200 / 200 (pool 18) | mamba/read and read wrong-history, mamba/read:uninit, unsatisfied-consume, output-mismatch | all |

The first #72696 scenario used a pool of 14 blocks. With async scheduling, candidate A raised on
both variants in all 200 seeds, so it was flagged 0 times. Pool 18 was added after seeing that; only
the directed scenario changed, before the search run. `reach.txt` has both.

### Search (the locked command, run once, exit 0)
```
bash spike/arch/s6/run.sh --seeds 10 --jobs 4 --bugs spike/arch/s6b/bugs.json \
    --patch spike/arch/s6b/patch.py --json spike/arch/s6b/heldout.json
```
Median seconds / median runs before detection / mean distinct signatures per cell. All 10/10.

| Strategy | #31210 | p (secs, runs) | #72696 order restored | p (secs, runs) |
|---|---|---|---|---|
| random | 0.19 / 0 / 11.0 | — | 0.30 / 0.5 / 16.0 | — |
| novelty | 0.20 / 0 / 11.0 | 0.40, 0.76 | 0.43 / 0.5 / 15.9 | 0.58, 0.70 |
| dependency | 0.20 / 0 / 11.0 | 0.39, 0.76 | 0.34 / 0.5 / 15.8 | 0.57, 0.56 |
| conflict | 0.20 / 0 / 11.0 | 0.40, 0.76 | 0.30 / 0.5 / 15.9 | 0.26, 0.50 |
| pct | 0.17 / 0 / 11.0 | 0.20, 0.76 | 0.29 / 0 / 15.9 | 0.22, 0.15 |
| targeted | 0.19 / 0 / 11.0 | 0.34, 0.50 | 0.26 / 0 / 15.9 | 0.14, 0.47 |

120 cells, 104,120 runs, 0 harness failures, 0 `step_cap`. Engine exceptions (candidate A) occur only
in the hybrid-sync cells, at most 150 per cell.

### Limits
- #31210 rests on the maintainer's attribution to #31341 and the reporter's confirmation; the issue
  was later closed as stale. Only that diff is reverted, not the rest of 0.13.0.
- #31210 is the same kind of missing edge as dev bug #45704 (another connector), so it is a weak test
  of generalisation.
- #72696's correction was written after reading the bug. The frozen harness would report stock
  0.35.0 as clean here: a false negative to fix in the adapter.
- Signature counts include candidates A and B and are saturated, so they rank nothing.
- Fast tier and fake streams only; nothing run on a GPU.
- Lock check before and after: `strategies.lock.json` `8b86ffa1…aecd`, all 19 files match;
  `heldout.json` `969321f3…96ee` unchanged.

## Stage 5c: the step order, fixed and checked mechanically (2026-12-26)

**Question:** does each harness step follow vLLM 0.35.0's `execute_model` order, can a test keep it so,
and what changes once it does?

**Answer:** it now does, and `tests/test_order.py` compares the two on every hooked call. Stock
`offloading-hybrid-sync` is flagged (#72696). The restored order also exposes a second writer for
candidate B (#59409): the Mamba pre-copy, not only zeroing, writes a block before the flush.

### Order (vLLM paths under `vllm/v1/`)

| # | Step | vLLM 0.35.0 | Fast tier | Faithful tier |
|---|---|---|---|---|
| 1 | request state, block tables | `worker/gpu/model_runner.py:1880-1888` | `run.py:364` (planner) | `faithful.py:229-232` |
| 2 | zeroing | `model_runner.py:1401` | `worker.py:22` | vLLM `update_requests`, `faithful.py:231` |
| 3 | copy-on-write | `model_runner.py:1406` | `worker.py:24` | same |
| 4 | `prepare_attn` | `model_runner.py:1966` | null-block reports, `worker.py:27` | `faithful.py:255` |
| 5 | Mamba `preprocess_state` (pre-copy) | `model_runner.py:1971` | `worker.py:29-33` | `faithful.py:272-275` |
| 6 | `handle_preemptions`, bind | `model_runner.py:2177/2201` → `worker/gpu/kv_connector.py:167-168` | `offload.py:205-206`, `offloading.py` `_flush` | same |
| 7 | sync loads | `kv_connector.py:178` | `offloading.py` `_start_transfers` | same |
| 8 | forward (KV write/attend, Mamba update) | `model_runner.py:2201-2220` | `worker.execute`, `run.py:443` | `faithful.execute` |
| 9 | sample | `model_runner.py:2330` | end of `worker.execute` | same |
| 10 | async loads, store submission, completions, meta | `model_runner.py:2392` → `kv_connector.py:227-248` | `offload.py` / `offloading.py` `post_forward`, `run.py:444` | same |
| 11 | `postprocess_state` | `model_runner.py:2419` → `:1851` | `worker.postprocess` (no-op) | `faithful.postprocess` |
| 12 | scheduler sees completions | `engine/core.py:734` (sync), `:867` (async) | `run.py:392`, `:371` | same |

A step with no tokens takes `kv_connector.no_forward` (`model_runner.py:1896`): 2, 3, 6, 7, 10.
`finish_forward` (`:2221`) does nothing for these two connectors and is not modelled.

**What was wrong:** the pre-copy ran inside the forward op, after `pre_forward`; `postprocess_sampled`
ran inside it too; `SimpleCPUOffload` queued zeroing after `handle_preemptions`. All three now follow the
table (`run.py:_split_prepare`, `worker.prepare`, `faithful.prepare/execute/postprocess`).

**Second harness bug, found by the paired controls:** `Oracle.copy_state` turned a stale source into a
written destination; the real kernel keeps the stale mark. 28 of 150 `offloading-hybrid-sync` async paired
runs diverged on the label alone (`wrong-history` vs `uninit`). Fixed; the rerun has 0.

### The check: `tests/test_order.py` (14 tests)
It **runs** the real `GPUModelRunner.execute_model` + `sample_tokens`, `ActiveKVConnector`, both connector
classes and `EngineCore.step` / `step_with_batch_queue` on CPU, with the model and device kernels replaced
by recorders. An AST walk was not needed: running took well under the half-day budget and follows the real
branches. The harness side records the same hooks during real runs, in both tiers. Per step the two
sequences must be equal; an unknown connector call, a missing attribute or a missing event fails.

Failing demonstration: `_split_prepare` moved below `pre_forward` in `run.py`, then
`pytest tests/test_order.py -k harness_step_order` gives **2 failed** (both tiers), e.g. harness
`[handle_preemptions, bind_connector_metadata, zero, ...]` against vLLM
`[zero, copy, handle_preemptions, ...]`. `test_the_check_fails_on_the_old_order` keeps a version of this in
the suite.

### #72696 (`bash spike/arch/s5c/campaigns.sh 72696`, then `spike/arch/s5c/triage.py 72696`)
`fix:72696` ports merged PR #72696: Mamba models get no sync loads. `offloading-hybrid-sync`, seeds
930000+ (sync) and 933000+ (async), 2,000 each, same RunSpecs per variant.

| Variant | Scheduling | Flagged | Of them clean with `fix:72696` |
|---|---|---|---|
| stock | sync | 1,172 / 2,000 | 986 |
| stock | async | 1,084 / 2,000 | 1,054 |
| `fix:73405` | sync | 1,153 / 2,000 | 967 |
| `fix:73405` | async | 1,082 / 2,000 | 1,052 |

Main labels (stock sync): `mamba/read:uninit` 1,036, `read:wrong-history` 1,032, `unsatisfied-consume`
894, `ready-mismatch:wrong-history` 871, `output-mismatch` 447. Flagged includes A (engine exception),
which needs sync loads and so also goes away with the fix. Attributed to #72696 by swapping only the
pre-copy and the sync load: 1,656 `fix:73405` runs, plus 28 that also need B's fix. With `fix:72696`,
216 of 4,000 runs stay non-clean, all B.

### Controls on `fix:73405` (`campaigns.sh fast|paired`, `triage.py fast|paired`)
Fast 1,000 sync + 1,000 async per profile (22,000 runs); paired 150 + 150 (3,300). Tier divergences: 0.
No `OTHER` rows.

| Profile | Fast non-clean / 2,000 | Paired non-clean / 300 |
|---|---|---|
| attn, hybrid, offload, swa, swa-full, swa-hybrid, offloading, offloading-sync | 0 | 0 |
| offload-hybrid | 0 | 1 `step_cap` (seed 950058: the Stage 4 stall; same on the old tree) |
| offloading-hybrid | B 98 (Stage 5b: 42) | B 10 |
| offloading-hybrid-sync | A 197, #72696 826, #72696+B 60, B 23 | A 27, #72696 122, #72696+B 7, B 6 |

**B has a second writer.** Of 181 `fix:72696` leftovers that sparing zeroed blocks did not explain (first
pass), all go away when `handle_preemptions` runs before the request updates and pre-copy, which is the
order of B's upstream fix (PR #59410, issue #59409); 158 also go away when only the pre-copy moves after
the flush. So the same root cause and the same fix, with the Mamba pre-copy as the overwriting step.
**Judgement to confirm:** #59409 names zeroing and copy-on-write, not the pre-copy. Replays:
`replays/05d659a5c74524fc.json` (pre-copy form), `replays/043151613efe9217.json` (needs the flush first).

### Other effects
- `compare.py attn`, `hybrid`: 0 of 1,000 seeds differ. `offload`: **30** differ, because
  `SimpleCPUOffload` now queues the pre-forward work and `postprocess` as their own ops, which shifts the
  choice controller's draws. With the old queueing restored: 0 of 1,000 differ.
- Injected faults on `offload`, 2,000 seeds, old → new: `fence` war-race 57/25 → 67/33 (sync/async),
  `revert:46278` stale-store:uninit 26/31 → 47/49; no fault: 0 → 0. Three tests had a pinned seed and
  moved (19→70, 71→253, 86→14).
- Dev set, `random`, 5 seeds (`s6/run.sh --seeds 5 --strategies random`): 7 of 7 bugs, 5/5 each
  (`spike/arch/s5c/dev_random.json`).
- `pytest`: 80 passed.
- `spike/arch/s6b/patch.py`'s `stock-order:70633` is obsolete: stock order is now the harness's. It and
  `bench/` were not edited; the Stage 6a code hashes in the lock no longer match, as expected.

### What the order check cannot see
- Order inside a kernel or a worker method, and timing between streams.
- `execute_model` of step k+1 against `update_from_output` of step k: unordered in vLLM, not compared.
- Only the eager, single-worker path: CUDA-graph FULL (`:2177`), PP, DCP, ubatching and speculation are
  not exercised. Connector mid-step polling is not modelled.
- `finish_requests`/`add_requests`, `model_state.prepare_attn` and arguments to calls are not compared;
  `prepare_attn` is compared in the faithful tier only.
- No `OffloadingConnector` workload does copy-on-write.

## Stage 7: vLLM main (2026-12-26/27)

**Result: no new bug candidate. Gate G4 is not met.** All stock campaigns on main are clean, with 0 tier
divergences.

### Target
- vLLM main `31f9bd03b1e86ecfeaf42666074b59aa8f779931`, nightly wheel
  `0.36.0rc1.dev886+g31f9bd03b` (torch 2.14.0+cu130), in `~/idc/.venv-main`. Test helpers come from
  `~/idc/vllm-31f9` (a git worktree of `~/idc/vllm-src`). The 0.35.0 venv is unchanged.
- C: free space: 18 GB before the install, 18 GB after it, 17 GB after the campaigns.
- Wrapper: `bash spike/arch/w_main.sh <cmd>`. `idcheck/adapters/vllm035.py` switches on the installed
  version (the module name is kept).

### Order and API deltas against 0.35.0 (`v1/worker/gpu/model_runner.py`)

| Step | 0.35.0 line | main line |
|---|---|---|
| connector `handle_preemptions` | inside `pre_forward` | **1976, first** (the #59409 fix) |
| `update_requests` (zeroing, CoW) | 1883 | 1985 |
| `prepare_attn` | 1966 | 2079 |
| `preprocess_state` (pre-copy) | 1971 | 2084 |
| `pre_forward` (bind, sync loads) | 2177, 2201 | 2313, 2340 |
| `post_forward` | 2392 | 2536 |

Other changes the harness now models: Mamba prefill checkpoints are planned by the scheduler
(`mamba_prefill_checkpoints`, detached block); `NewRequestData.packed_block_ids`; `OffloadingConnector`
flush is a compute-stream wait and its CPU worker moved to `v1/kv_offload/cpu/worker.py` with a copy
engine; sync loads are off for Mamba with a partial recurrent group; the planner sets
`global_kv_cache_groups`, `pipeline_stages` and `needs_kv_cache_zeroing` (the harness sets all three).
New or unhandled scheduler fields still fail closed.

`tests/test_order.py` passes on both targets. Full `pytest`: 0.35.0 80 passed, 1 skipped (main only); main
79 passed, 2 skipped (both replay `revert:70068`, whose code main rewrote).

### Regression (`spike/arch/g4/regress.py`; 200 seeds x sync, async unless noted)
Stock was clean in every row.

| Known bug | Profile | Flag that restores it | Flagged / runs |
|---|---|---|---|
| #73405 | attn | `revert:73405` | 21 / 10,000 |
| #73405 | hybrid | `revert:73405` | 101 / 10,000 |
| #70066 | hybrid | none (code rewritten) | stock clean only |
| #45704/#47282 | offload | `revert:46278` | 15 / 400 |
| #45704/#47282 | offload-hybrid | `revert:46278` | 391 / 400 |
| #70742 (A) | offloading-hybrid-sync | none for A alone | no engine exception, also under `revert:72696` |
| #59409 (B) | offloading-hybrid | `revert:59409` | 40 / 400 |
| #59409 (B) | offloading-hybrid-sync | `revert:59409` | 35 / 400 |
| #72696 | offloading-hybrid-sync | `revert:72696` | 222 / 400 |
| #31210 | offloading | `revert:31341` | 391 / 400 |
| `inject:keycollide` | attn | | 400 / 400 |
| `inject:fence` | offload | | 13 / 400 |
| `inject:swa-free` | swa / swa-full / swa-hybrid | | 187 / 196 / 178 of 400 |
| `inject:noflush` | offloading | | 3 / 400 |
| `inject:earlysync` | offloading-sync | | 91 / 400 |

Every flagged run above was clean without the flag on the same RunSpec. #76065 is not modelled
(speculative decoding).

The **Stage 4 stall still reproduces** on main (`spike/arch/g4/stall_on_main.py`, pmu=16, fcfs, async:
24 stalls in 1,944 scenarios). Known, not new: issue #65938 and PR #71661 were both open when checked on
2026-12-26.

### Campaigns (`spike/arch/g4/campaigns.sh random|pct|pct-async|paired`; rows in `*.jsonl`)
66 campaigns, 294,827 runs, about 3.7 hours. `random` and `pct` use the fast tier with 10% faithful share.

| Profile | random sync | random async | pct sync | pct async | paired (sync+async) |
|---|---|---|---|---|---|
| attn | 9,092 | 10,976 | 10,410 | 9,927 | 200 |
| hybrid | 3,260 | 3,070 | 2,543 | 2,769 | 200 |
| offload | 9,141 | 8,233 | 7,800 | 7,224 | 200 |
| offload-hybrid | 5,848 | 6,056 | 4,584 | 5,172 | 200 |
| swa | 8,730 | 8,894 | 15,421 | 7,477 | 200 |
| swa-full | 6,079 | 5,700 | 10,463 | 5,258 | 200 |
| swa-hybrid | 6,341 | 5,946 | 9,874 | 4,933 | 200 |
| offloading | 7,024 | 6,665 | 9,599 | 4,573 | 200 |
| offloading-hybrid | 4,689 | 5,176 | 3,846 | 4,241 | 200 |
| offloading-sync | 7,343 | 7,109 | 6,163 | 5,540 | 200 |
| offloading-hybrid-sync | 5,206 | 4,858 | 4,668 | 4,706 | 200 |

Triage: every run is `clean`, so there is nothing to classify. Path reach (`spike/arch/g4/reach.py`)
shows zeroing, checkpoint exports, CoW, preemptions, loads, stores and flushes are exercised. Gaps: sync
loads occur only in `offloading-sync` (main disables them for the hybrid profile); no `offloading`
workload does copy-on-write.

### Still unmodelled on main
Speculative decoding, P/D, PP and DCP, ubatching, CUDA graphs, KV checksums, load-failure recovery,
mid-step polling, KV events, encoder cache, LoRA, aborts, `reset_prefix_cache` in campaigns, NIXL and
other connectors, tiering, the `ON_PREEMPTION` store trigger, lazy offload.

### Limits of "clean"
The copy engine is a memcpy stub; the Mamba shadow holds one temporal state and the SSM scale pages are
patched out; `#70066` has no revert check on main; source-patched bugs from `bench/` were not restored on
main.
