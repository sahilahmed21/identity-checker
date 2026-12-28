> Dated 2026-12-25. Kept as a record. **Superseded by [architecture-v2.md](architecture-v2.md).**

# Architecture: history-claim checker for LLM inference engines

I read "so the project is not…" as "so the project is now…". Two parts of that one-line description are now backed by tests and one isn't. **Deterministic**: verified. **Discovering silent correctness bugs**: verified. **State-guided**: disproven so far (see E5). So the core of the design is the history-claim oracle. Search strategy is a pluggable part that must beat random to stay.

## 1. Executive summary

**Objective.** Turn the spike into a system that runs the real vLLM scheduler and KV manager without a GPU. Each piece of saved state carries a checkable claim about which history it holds. The system checks every claim when it is published, copied and read. Failing runs shrink into small, exact replays.

**What exists today.** About 330 lines of untracked spike code in `spike/`. It has the hash-only shadow KV, read and publish checks, an injection switch for the upstream fix, a key-collision injection, and code-coverage search that turned out useless. It works only on vLLM 0.35.0, full attention only, sync plus a depth-2 async pipeline.

**Experiments run for this phase** (scripts in the scratchpad, no repo files changed):

| # | Question | Result |
|---|---|---|
| E1 | Can vLLM's real worker-side Mamba state-index Triton kernel run on CPU? | **Yes.** Correct under `TRITON_INTERPRET=1`, including the kernel's pointer-to-pointer table access. About 10 ms per launch |
| E2 | Can the real GPU-worker `BlockTables` (staged writes, fused writer, slot-mapping kernel) run on CPU? | **Yes**, with one override: `current_platform.device_type='cpu'`. Slot mappings correct, about 20 ms per launch |
| E3 | Is a run deterministic across processes and hash seeds? | **Yes.** Full scheduler traces are bit-identical for 5 workloads under PYTHONHASHSEED 1, 2 and 3, sync and async |
| E4 | Can failures be shrunk automatically? | **Yes.** 14 requests → 6 in 15 s (1,612 runs); async 7 → 3 in 4 s, the size of upstream's hand-written test |
| E5 | Does state-guided search beat random? | **No.** 5 seeds × 3,000 async runs: median first hit at run 427 for random vs 1,126 guided, and one guided seed never hit |
| E6 | Memory cost of parallel workers? | Forking after importing vLLM leaves about 9 MB private memory per worker (PSS 98 MB) instead of 1.2 GB. 6 workers run about 100 workloads/s with the publish check |
| R1 | How to model offload copies? | vLLM's `OffloadingWorker` interface (`submit_store`/`submit_load`/`get_finished`) plus its CPU-only `MockOffloadingWorker.complete_jobs()` gives explicit start and completion points. Verified in source, not executed |
| R3 | How fast does the engine contract change? | Fast. 0.34→0.35: `kv_cache_interface.py` +269/−990 lines, `scheduler.py` +479/−286. Releases come every 2–3 weeks |
| Env | Can findings be confirmed on a GPU here? | The RTX 3050 Laptop's driver (566.07, CUDA 12.7) is too old for the installed torch build (CUDA 13). Confirmation needs a driver update or a CUDA-12 build |

**Direction.** Build an engine-neutral identity core around claims checked at three moments: publish, copy and consume. Behind it sit three things:
- one adapter per engine version that runs real scheduler-side code and, where needed, real worker-side bookkeeping;
- a shadow store of int64 history hashes;
- deterministic campaigns with exact replays and shrinking.

Random generation over a sharing-aware workload grammar is the baseline search. Every other strategy has to beat it on a known-bug bench.

## 2. Existing architecture (verified)

- **`harness.py`** (monolithic). It builds `ModelConfig` once (Hugging Face rate limit), then `VllmConfig` and the real `Scheduler`/`AsyncScheduler`.
  - It hooks `BlockPool.get_new_blocks` to reset shadow slots, which is how it tells "uninitialised" apart.
  - It reads block tables from `kv_cache_manager.get_block_ids()`, a peek at the manager. It does not rebuild them from `SchedulerOutput`, so worker-side mapping bugs are invisible.
  - Each step writes first, then checks reads; the opposite order gave false positives.
  - The publish check maps vLLM block hashes to expected history slots.
  - The history hash uses Python `hash()` on int tuples. It is deterministic within one Python version, but that is not a stable contract.
- **`guided.py`.** Branch coverage plus mutation. It saturates at 572 edges, so it is no better than random.
- **`replay_pr73405.py`, `inject_keycollide.py`.** Hand-run checks.
- **No persistence**: printed lines plus `results/*.txt`. No campaign resume and no deduplication.
- **Established decisions that still hold:**
  - Hash-only state.
  - The real scheduler is the system under test.
  - The fake worker derives tokens from the history hash.
  - The upstream fix as ground truth.
  - FCFS and the fixed version as negative controls.
- **Weaknesses:**
  - The manager peek, as above.
  - No Mamba, speculative decoding or connector support.
  - Unknown `SchedulerOutput` fields are silently ignored.
  - Python `hash()` is used for identity.
  - The workload generator can't produce shared blocks at new offsets, which is why the injected key bug was never triggered at random.

## 3. Recommended architecture

```
              ┌──────────────── Campaign Coordinator (single writer) ───────────────┐
 CLI ──────▶  │ seeds/strategy ─▶ fork pool (N workers, forked after importing vLLM) │──▶ Finding Store
              └──────────┬──────────────────────────────────────────────▲───────────┘    (SQLite + replays/)
                         │ RunSpec (workload + choice trace)            │ RunResult
                ┌────────▼──────── Run Executor (one process, one thread, deterministic) ──────┐
                │  Workload Generator ─▶ Engine Adapter (vLLM@version) ◀─▶ real Scheduler/KV   │
                │                          │  SchedulerOutput → WorkerPlan                     │
                │                          ▼                                                   │
                │   Choice Controller ─▶ Shadow Worker (fast | faithful tier) ─▶ Shadow Store  │
                │   (arrivals, aborts,      │ ops: write/read/copy/zero/CoW                    │
                │    copy completion)       ▼                                                  │
                │                     Identity Checker (claims: publish / copy / consume)      │
                └──────────────────────────────────────────────────────────────────────────────┘
                 Shrinker (reuses Run Executor)        Confirmer (optional, GPU, offline)
```

| Component | Responsibility | Owns | Notes |
|---|---|---|---|
| **Identity model** | Defines history hashes and claim types | Hash definition | Hand-written by you. blake2b-64 chain over (previous hash, token, position, identity extras: adapter, weight version, multimodal hash, salt) |
| **Identity checker** | Checks claims at publish, copy-complete and consume. Labels each violation `uninit` (an init-only check would also catch it) or `wrong-history` | Per-run claim table (in memory) | Pure, engine-neutral |
| **Shadow store** | int64 tensors: one value per KV slot, one per Mamba state block, plus an offload tier | Shadow contents | Real tensors, so real worker kernels can move them |
| **Shadow worker** | Runs a `WorkerPlan` in vLLM's per-layer order: zero new blocks → apply copy-on-write → writes → reads | — | **Fast tier**: pure Python. **Faithful tier**: vLLM's own `BlockTables` and Mamba kernels under the Triton interpreter (E1, E2) |
| **Engine adapter** (vLLM, one per version) | Builds the scheduler from a profile. Turns `SchedulerOutput` into a `WorkerPlan` and claims. Builds `ModelRunnerOutput`/`KVConnectorOutput`. Hosts the shadow offloading worker | Nothing durable | Only version-specific code. **Fails closed** on any non-empty output field it doesn't model |
| **Choice controller** | Decides every nondeterministic point: arrival step, abort step, async depth, copy completion step, when a copy reads its source within [start, end] | The choice trace | Records choices so replays are exact |
| **Workload generator** | Seed → `WorkloadSpec`. Grammar with sharing shapes (forks, repeated tool outputs, blocks at new offsets) and swarm-style parameter subsets | — | Pure function of the seed |
| **Search strategy** | Picks the next `RunSpec`: random (required baseline), swarm, PCT over copy completions, state-guided (experimental) | Corpus (in coordinator memory, saved as replays) | Kept only if it beats random on the bench |
| **Run executor** | Runs one `RunSpec` with a deterministic step cap and returns a `RunResult` | — | Also used by the shrinker and replay |
| **Campaign coordinator** | Hands seed batches to the pool, collects results, writes to the store, recycles hung or crashed workers | Campaign progress | Single writer |
| **Shrinker** | Greedy delta-reduction of the workload and choice trace while the violation signature stays the same | — | E4 |
| **Finding store** | SQLite plus content-addressed replay JSON | Authoritative record of campaigns and findings | §6 |
| **Known-bug bench** | Engine version × variant (fix reverted, ported or injected) × expected verdict | Bench definitions | Acceptance criteria and false-positive guard |
| **Confirmer** (optional) | Replays a minimized case on a GPU with a glassbox checkpoint (llmkat-style) or a real model and compares tokens | — | Offline; blocked on the driver |

**One step, end to end** (async depth 2):
1. The coordinator sends seed `s` to a worker.
2. The generator builds a `WorkloadSpec` and the adapter builds the scheduler.
3. Each step:
   - The choice controller injects arrivals and aborts.
   - `schedule()` returns a `SchedulerOutput`.
   - The adapter turns it into a `WorkerPlan` plus `ClaimEvents`. It **records which call site published each claim**, by wrapping `cache_full_blocks` and the Mamba checkpoint publish.
   - In async mode, `update_from_output(step−1)` runs here.
   - The shadow worker executes the plan.
   - The checker runs consume checks on reads, then publish checks on every claim live after execution.
   - Offload jobs are submitted, and their completion lands in a step the choice controller picks. On completion, the copy check runs.
4. The `RunResult` (violations, counters, choice trace) goes to the coordinator. A violation writes the replay file first, then the finding row.
5. A later shrink job reduces the case and updates the finding.

**One failure path** (non-empty `kv_cache_block_copies` while the adapter's copy-on-write handling is off): the adapter raises `Unmodeled("kv_cache_block_copies")`. The run ends as `unmodeled`, not clean. The coordinator counts it per field and the campaign summary shows it, so a silent false "clean" can't happen.

## 4. Core design decisions

| Decision | Why | Trade-off | Alternative rejected | Evidence |
|---|---|---|---|---|
| **Claims checked at three moments: publish, copy, consume** | Publish-time found 4× (sync) and 9× (async) more failing workloads, and catches upstream's own test case, where nobody ever reads the bad block | Each claim type needs a claim→history map | Consume-only checking, like KVGuard | Spike tables; replay_pr73405 |
| **Keep `uninit` vs `wrong-history` labels on every violation** | Measures "beyond KVGuard" per finding, which is the project's claim to originality | None | One violation type | #73405 was all `uninit`; injected key bug was `wrong-history` |
| **Real scheduler code; worker as a shadow with two tiers** | GPU worker orchestration can't run on CPU, but its bookkeeping parts can (E1, E2). The fast tier makes search feasible | Thin orchestration copied from `model_runner` can drift | Running vLLM's CPU backend: its worker is a separate implementation (`vllm/v1/worker/cpu/*`), so it would test code GPU users don't run | E1, E2, source inspection |
| **Faithful tier for replay, bench and a sampled differential; fast tier for search** | Interpreter launches cost 10–20 ms, so the faithful tier is far too slow for search | A bug only the faithful tier sees surfaces only through sampling | Faithful-only, too slow; fast-only, blind to worker-side mapping bugs | E1, E2 timings; E6 throughput |
| **Shadow contents are real int64 tensors** | vLLM's own copy-on-write, zeroing and Mamba copy kernels then move hashes exactly as they would move data | Doesn't model numerics or layout (out of scope) | Python dicts, which real kernels can't operate on | E1, E2 |
| **Adapter fails closed on unmodeled fields** | Unmodeled behaviour must not read as "clean" | More aborted runs early on | Ignoring unknown fields (spike behaviour) | Unknown fields would otherwise pass silently |
| **One adapter per vLLM version, shared core** | The contract churns heavily between releases | Adapter upkeep each release | Supporting many versions from one adapter | R3 |
| **Determinism: run = f(engine commit, profile, workload, choice trace)** | Exact replays, shrinking, deduplication | Wall-clock-dependent engine behaviour must be pinned, or it becomes a choice | Record-and-replay of live traces | E3 |
| **blake2b-64 chained history hash** | Stable across Python versions and processes, fits int64 tensors | Tiny collision risk (~n²/2⁶⁵) | Python `hash()` (spike) | — |
| **Random generation over a sharing-aware grammar is the baseline; other strategies are plugins kept only if they win** | State-guided lost to random; code coverage saturated | The "guided" story becomes a result to earn, not an assumption | Hard-wiring state guidance | E5; guided.py |
| **PCT-style randomized ordering for copy completion and async lag** | These are real choice points with a small depth, which is where PCT's probabilistic bounds apply | Needs choice points exposed (R1 says they are) | Exhaustive enumeration of interleavings | R1 |
| **Fork-after-import worker pool, one coordinator, SQLite as single writer** | 9 MB per extra worker; no concurrent-writer problem | One machine only | A distributed queue, or one fresh process per run | E6 |
| **No pickle in replays: JSON with a schema version** | Replays get shared; pickle executes code | Explicit serializers | pickle | — |

## 5. Interfaces and data flow (final now)

**`WorkloadSpec`** (JSON, schema v1):
```
{ schema: 1, profile: {blocks, block_size, max_num_seqs, max_batched_tokens,
                       long_prefill_threshold, policy, async_depth, model_kind: "attn"|"hybrid", connector: null|"offload"},
  requests: [{id, arrival_step, prompt: [int], priority, max_tokens, extras: {adapter, salt, mm_hashes}}] }
```

**`ChoiceTrace`**: an ordered list of `{step, point: "abort"|"copy_complete"|"copy_read_at", target, value}`. If a replay has choices left over or missing, it is rejected as a version mismatch.

**`RunSpec`** = `{engine: "vllm", engine_commit, adapter_version, harness_version, workload, choices, tier: "fast"|"faithful", variant}`. Here `variant` is a named patch set: `stock`, `fix:73405`, `revert:70068`, `inject:keycollide`.

**`WorkerPlan`** (adapter → shadow worker, one per step), applied in this fixed order:
1. `zero(block_ids)`
2. `cow(src→dst)`
3. `write(req, group, positions, slots)`
4. `mamba_write(req, group, state_block, upto_tokens)`
5. `read(req, group, positions, slots)`
6. `offload_submit(job_id, kind, src, dst)`

Every write in a step lands before any read in that step (per-layer semantics).

**`ClaimEvent`**: `{claim_id, type: "prefix_block"|"mamba_state"|"offload_chunk"|"transfer", store_ref, history_hash, num_tokens, published_step, publisher_site}`. Lifecycle: published → (copied)* → consumed* → retracted (evicted or freed). A claim retracted without ever being satisfied still counts if it was live at the end of a step.

**`Violation`**: `{kind: "uninit"|"wrong-history", check: "publish"|"copy"|"consume", claim_type, step, store_ref, request, publisher_site}`.

**`RunResult`**: `{status: "clean"|"violation"|"engine_exception"|"harness_error"|"unmodeled"|"step_cap", violations[≤64], counters, choice_trace, exception: {type, origin: "engine"|"harness", frames}}`. The origin is decided by where the traceback's deepest frame lives: inside `vllm/` counts as engine, inside our package as harness. A scheduler `RuntimeError` such as #76141 is therefore a finding, while a harness bug isn't.

**Adapter protocol** (internal, synchronous, single-threaded):
- `build(profile, variant) -> EngineHandle`
- `step_plan(out) -> (WorkerPlan, [ClaimEvent])`
- `fake_outputs(exec_result) -> (ModelRunnerOutput, KVConnectorOutput)`
- `self_test() -> bool`

**Errors and idempotency:**
- A run is a pure function of its `RunSpec`, so retrying it is always safe.
- Findings are deduplicated by `(campaign_id, seed)` and grouped by `signature = (claim_type, kind, check, publisher_site, variant)`.
- Cancellation is cooperative between steps. The coordinator enforces a wall-clock timeout per batch by killing and replacing the worker.

**Can wait:** grammar productions, guidance features, the confirmer's API, the SGLang adapter.

## 6. Storage (new; nothing exists today)

A single SQLite file, `campaigns.db`, written only by the coordinator, plus a `replays/` folder of content-addressed files.

| Table | Fields | Constraints and indexes | Notes |
|---|---|---|---|
| `campaign` | id TEXT PK, created_at, engine, engine_commit, adapter_version, harness_version, profile_json, strategy, variant, seed_base INT, next_seed INT, status | status ∈ {running, done, aborted} | `next_seed` advances only after a batch commits |
| `run_batch` | campaign_id FK, seed_from, seed_to, runs, clean, violations, engine_exc, harness_err, unmodeled_json, step_cap, wall_ms | PK (campaign_id, seed_from) | Upserted, so replaying a batch is idempotent |
| `finding` | id PK, campaign_id FK, seed, signature, kind, check_, claim_type, publisher_site, replay_sha, min_replay_sha NULL, status, created_at | UNIQUE (campaign_id, seed); INDEX (signature); status ∈ {new, minimized, confirmed, duplicate, flaky, false_positive} | `flaky` means the replay didn't reproduce, which signals a determinism break |
| `bench_result` | bench_id, engine_commit, variant, expected, observed, run_at | PK (bench_id, engine_commit, variant) | Release gate |

- **Write order:** replay file (temp file, then rename) before the finding row. An orphaned replay file is harmless and gets cleaned up. A finding row never points at a missing file.
- **One transaction per batch:** `run_batch`, its findings and the `campaign.next_seed` update commit together.
- **Retention:** only replays for findings are kept. Traces regenerate deterministically.
- **Migration:** a `schema_version` pragma, forward-only.
- **Engine upgrades:** replays are valid only for their `engine_commit`. Re-running a replay on a new commit answers "still reproduces?", and the answer is recorded as a new row, never an edit.

## 7. Reuse versus redesign (spike)

| Item | Verdict | Why |
|---|---|---|
| Hash-only shadow; tokens derived from history | **KEEP** | Proven |
| Write-then-read order within a step | **KEEP** | Fixed a real false positive |
| Publish check | **EXTEND** to all claim types plus publisher-site capture | The best lever found |
| Consume check | **KEEP** | Catches readers that pick the wrong block under a correct claim |
| `harness.py` structure | **REDESIGN** into identity model, shadow store and worker, adapter, executor | Monolithic, with engine-specific code mixed into the checks |
| Block table from manager peek | **REDESIGN**: rebuild from `SchedulerOutput` (fast tier) or use vLLM's `BlockTables` (faithful tier) | Hides worker-side mapping bugs |
| Python `hash()` | **REPLACE** with blake2b-64 | Not a stable contract |
| `IDC_FIX` monkeypatch, `IDC_INJECT` | **EXTEND** into bench variants | Keeps ground truth and the adequacy test |
| `gen_workload` | **EXTEND** into a grammar with sharing shapes and swarm parameters | It never triggered the injected key bug |
| `guided.py` (code coverage) | **REMOVE** | Saturates after about 200 runs |
| Async depth-2 pipeline | **KEEP** as a profile parameter | Matches vLLM's two batches in flight |
| `ModelConfig` cache, `HF_HUB_OFFLINE` | **KEEP**, and vendor the `config.json` | No network and deterministic |

Behaviour to preserve: the spike's result table must reproduce exactly: 12 of 5,000 at publish (sync), 9 of 5,000 (async), 0 with the fix or FCFS.

## 8. Failure handling and production readiness

| Failure | Detection | Handling | Residual risk |
|---|---|---|---|
| **False positive from shadow infidelity** (worst case) | Bench negative controls; fast-vs-faithful differential on sampled runs and on every minimized finding; FCFS and fixed variants | A finding becomes `minimized` only if both tiers agree. A disagreement is a `harness_error` against the adapter | Orchestration both tiers share could be wrong in the same way. The GPU confirmer is the only full answer |
| Unmodeled engine behaviour | Adapter fails closed per field | `unmodeled` status with per-field counts; the campaign summary shows coverage | Coverage gaps are visible but still gaps |
| Engine exception | Traceback origin | Engine origin → finding. Harness origin → `harness_error`; after K of these the campaign stops | Misattribution if vLLM calls back into our code; the frame rule handles it |
| Hang or infinite schedule | Deterministic step cap; per-batch wall timeout | `step_cap` status; replace the worker; replay the seed alone | Slow but legitimate workloads get capped |
| Worker crash or OOM | Pool detects a dead worker | Re-run the batch's seeds one at a time; a seed that crashes again becomes a finding (`harness_error`) with its replay | — |
| Coordinator crash | — | Restart from `campaign.next_seed`; upserts and UNIQUE(seed) mean nothing is double-counted | The in-flight batch is recomputed |
| Replay doesn't reproduce | Re-run at minimize time | Status `flaky`, plus an alert: a determinism break is a harness bug | — |
| Engine upgrade breaks the adapter | `self_test` and a bench subset at campaign start | The campaign refuses to start | Adapter upkeep per release (R3) |
| Memory exhaustion | Workers capped from measured parent RSS (~830 MB) plus about 100 MB PSS per worker | Fixed pool size per machine. WSL here: at most 6 | Me starting 11 unforked processes already crashed WSL once this session; the pool rule prevents a repeat |
| Hash collision | — | blake2b-64 | Negligible at campaign sizes |

- **Scaling:** one machine, about 100 runs/s with the fast tier on 6 workers. **Measurable trigger to revisit:** more than 10⁸ runs per campaign, or a confirmed need for several machines. Seed-range sharding then needs no new consistency mechanism, because runs are pure.
- **Security:**
  - Local only; replays are plain data.
  - Hugging Face configs are vendored or pinned to a revision.
  - No secrets in the system.
  - The confirmer downloads checkpoints at pinned revisions.
- **Visibility:** a per-batch summary; findings grouped by signature; unmodeled-field coverage report; bench pass/fail per engine commit.

## 9. Final architecture

- **Required:**
  - Identity model and checker (3 check points, 2 violation labels).
  - Shadow store and worker (fast tier).
  - vLLM-0.35 adapter that fails closed.
  - Choice controller.
  - Workload grammar.
  - Random strategy.
  - Run executor.
  - Coordinator with a forked pool.
  - SQLite store with replays.
  - Shrinker.
  - Known-bug bench.
- **Required for the project's thesis:**
  - Faithful tier (vLLM `BlockTables` and Mamba kernels under the interpreter).
  - Hybrid/Mamba claims.
  - Offload adapter through a shadow `OffloadingWorker` with PCT-style completion ordering.
- **Optional:**
  - State-guided and swarm strategies (each must beat random on the bench).
  - GPU confirmer.
  - vLLM-main nightly.
  - A second engine.
- **Flow, state and recovery:** as in §3, §6 and §8.
  - Authoritative state lives only in SQLite and the replay files.
  - Everything inside a run is derived and can be thrown away.
  - Recovery always means re-running a pure function.

## 10. Implementation plan

**S0. Core, porting the spike** (identity model, shadow, fast tier, vLLM-0.35 adapter, executor).
- **Accept when:**
  - The spike table reproduces exactly.
  - E3-style replay is bit-identical.
  - Self-test fires.
  - The key-collision injection gives `wrong-history`.
  - FCFS and the fix give 0.
  - `SchedulerOutput`-rebuilt block tables match the manager view on 10,000 runs.

**S1. Campaigns** (coordinator, SQLite, shrinker, replay CLI).
- **Accept when:**
  - At least 80 runs/s on 6 workers.
  - A `kill -9` mid-campaign resumes with no duplicate or missing seeds.
  - #73405 shrinks to 4 or fewer requests.
  - Engine and harness exceptions are classified correctly by injected faults.

**S2. Faithful tier, high risk, early.**
- **Do first:** check that vLLM's copy-on-write, zeroing and Mamba state-copy kernels move int64 hashes correctly under the interpreter. This assumption is untested.
- **Accept when:**
  - Zero fast-vs-faithful divergence on 2,000 runs.
  - An injected worker-side mapping fault is caught only by the faithful tier.
  - Faithful-tier speed is measured.

**S3. Hybrid/Mamba claims: the gate.**
- Revert #70068 on 0.35.0 and find #70066 from general hybrid workloads.
- **Accept when:**
  - Found within a fixed budget.
  - Labelled `wrong-history`, which a KVGuard-style init check would not catch.
  - Zero findings with the fix present.
- **If it fails, stop and fall back to project 3.**

**S4. Offload connector.** Plug in the shadow `OffloadingWorker` and add the copy check and completion choice points.
- **Accept when:**
  - The injected fence removal (your doc's 306/1,000 case) is found.
  - A reverted real connector bug is found. Choose it from #70440 or the SimpleCPUOffload stream-sync lineage after reading their diffs.

**S5. Strategy evaluation.** Random vs swarm vs PCT vs state-guided on the bench.
- Report time to first bug over at least 10 seeds.
- Keep only strategies that win.

**S6. Point it at vLLM main** (new adapter version) and look for new bugs.
- Your week-8 gate applies: one bug confirmed by maintainers.

**S7. Optional:** GPU confirmer once the driver is updated; second-engine decision.

## 11. Verdict

- **Recommended design:** an engine-neutral history-claim checker, checked at publish, copy and consume. Real scheduler code; worker-side code real where it can run on CPU and shadowed where it can't. Deterministic, replayable, shrinkable campaigns.
- **Why:** every part that carries weight is backed by a test: publish-time detection, determinism, shrinking, cheap parallel workers, and running real worker bookkeeping on CPU.
- **Biggest trade-off:** simulating the worker instead of running it. Silent infidelity is defended with fail-closed adapters, a two-tier differential and negative controls, but a GPU confirmation is the only full proof.
- **Biggest risk:** S3. Finding #70066 needs a faithful model of where the worker writes Mamba state, and it is the only class proven to be beyond KVGuard. Second risk: the release-to-release churn of the engine contract.
- **Not building:**
  - Numerics or layout checking.
  - A distributed runner.
  - A service or web UI.
  - Code-coverage guidance.
  - SGLang before S3 and S4 succeed.
  - Pickle replays.
- **Open decisions:**
  1. Which reverted connector bug to use in S4 (needs a diff review; doesn't change the architecture).
  2. The GPU confirmation path (driver update vs a CUDA-12 build).

## 12. Implementation readiness

**Ready, with bounded assumptions.** None of these blocks S0 or S1.
- **A1.** vLLM's copy-on-write, zeroing and Mamba copy kernels move int64 shadow tensors correctly under the interpreter. Only the index and slot-mapping kernels are proven so far. Validated on day 1 of S2.
- **A2.** The faithful tier is fast enough for replay, bench and sampled differential runs (10–20 ms per launch, so perhaps 1–5 s per run). Measured in S2. If it's too slow, sample less; the design doesn't change.
- **A3.** The offloading plugin path loads on CPU through a custom `OffloadingSpec`. This is verified in source, not executed. Validated at the start of S4.
- **A4.** Guided search may never beat random (E5). The architecture already treats it as optional, so this only affects the research story.