# Architecture v2: history-claim checker for LLM inference engines

2026-12-25. This version supersedes [architecture-v1.md](architecture-v1.md). Evidence is in
[../experiments/EXPERIMENTS.md](../experiments/EXPERIMENTS.md).

**Working title:** a deterministic checker that tests an inference engine's *claims about the history
of saved state* against an independent reference, over searched event orders, without a GPU.
"State-guided" is not part of the title. Search is an open research question (§5), not a premise.

## 0. What changed from v1, and why

| Critique | v1 problem | v2 change | Where |
|---|---|---|---|
| A. Order | Campaign infrastructure (S1) came before the hypothesis (S2/S3) | Hypothesis-first plan. Gate G1 (Mamba #70066) runs in week 1–2 on a minimal core. Pool, SQLite and resume wait until G1 passes | §7 |
| B. Tier gap | The faithful tier only re-checked fast-tier findings; a disagreement was labelled `harness_error` | The faithful tier gets its own budget and generator profile. A disagreement becomes the outcome `tier-divergence`, a first-class finding, triaged three ways | §4 |
| C. Oracle | Expected history came from `req.all_token_ids`, which is engine state | Formal oracle: the ledger comes from the workload plus our model M only. Explicit rules on what may be shared. Generations, padding, partial blocks, speculative tokens and Mamba are each defined. **Tested in E9** | §2 |
| D. Claim semantics | A single "publish check at end of step" | Claim lifecycle Pending → Ready → Consumed → Retracted, with three checks. Happens-before is justified per execution path, and steps expand into event lists | §3 |
| E. Search | "State-guided disproven" | One feature set lost (E5). Five strategy families stay open, to be judged under equal wall-clock budgets on a sealed held-out bug set | §5 |
| F. GPU | "Optional, blocked on driver" | The compatibility issue is diagnosed and the fix chosen. Confirmer v0 is specified with acceptance on #73405 and runs in parallel from day 1 | §6 |

## 1. Thesis and gates

**Thesis.** Inference engines publish *claims* such as "block B holds the KV for history h" or "state
S is the recurrent state after n tokens". Some bugs make such a claim wrong while the storage
stays allocated, owned and initialised. Structural checkers (KVGuard) can't see these
**wrong-history** bugs. They can be found on CPU by running the real scheduler against an
independent reference.

| Gate | Question | Pass | Status |
|---|---|---|---|
| G0 | Is the oracle independent of the engine and still sensitive? | A known bug gives O1 (wrong delivered tokens) under an oracle that shares only the prompt; zero false positives on the controls | **Passed (E9)**: O1 in 3 of 5,000 sync and 1 of 5,000 async workloads; fixed, async-fixed and FCFS all 0 |
| G1 | Do wrong-history bugs exist that only this checker catches, and can it find them? | Revert #70068 on 0.35.0 → #70066 found by search within budget B; labelled `wrong-history`; O0 (KVGuard mode) silent; fixed version clean | **Passed (2026-12-26)**: 160 sync / 1,384 async treatment workloads, all `mamba/ready-mismatch:wrong-history`, 0 O0; control clean on all 1,528 flagged seeds. See EXPERIMENTS "Stage 2" |
| G2 | Does the faithful tier see worker-side bugs the fast tier can't? | Injected worker-side mapping fault caught only by the faithful tier; every divergence on 2,000 runs triaged | **Passed (2026-12-26)**: 230/230 faithful vs 0 fast; 2,600 paired, 0 divergences. See EXPERIMENTS "Stage 3" |
| G3 | Do async copies add a bug class? | Injected fence removal found, and one reverted real offload bug found | **Passed (2026-12-26)**: `inject:fence` and `revert:46278` (#45704) found by search, both tiers; fixed clean under random and PCT. See EXPERIMENTS "Stage 4" |
| G4 | Is it new? | One new bug confirmed by maintainers on vLLM main | **Not met (2026-12-27)**: vLLM main `31f9bd03` clean on 294,827 workloads over 11 profiles. See EXPERIMENTS "Stage 7" |

**If G1 fails:**
- **Search problem:** directed replay of the #70066 scenario detects the bug but search doesn't.
  Keep the oracle and fix search.
- **Oracle problem:** directed replay doesn't detect it either. Stop and fall back to project 3.

## 2. Oracle: formal definition (C)

### 2.1 Objects
- **Workload** W = {r: (P_r prompt, m_r max_tokens, X_r identity extras {adapter, salt, mm
  hashes, weight version}, a_r arrival)} plus the choice trace C (aborts, async lag, copy timing,
  drafter proposals).
- **Reference model** M = (d0, G, F, S). Each is a fixed, deterministic function that our team
  writes:
  - d0(X_r): the initial digest. It folds in the identity extras, so a request with a different
    adapter or salt has a different history from position 0.
  - G(tok, d): the value written at a position, given the digest of everything before it.
  - F(d, v): the digest update, which stands in for attention or recurrence over the prefix.
  - S(d): the next token.
  - All of these use a blake2b-64 hash. The spike's Python `hash()` is retired.

### 2.2 Expected history (the ledger): derived only from W and M
For each request r:
- d_0 = d0(X_r).
- For each position p: V_r[p] = G(T_r[p], d_p) and d_{p+1} = F(d_p, V_r[p]).
- T_r = P_r ++ O_r, with O_r[k] = S(d_{|P_r|+k}).
- Ledger L_r = (T_r, V_r, d). Expected recurrent state after n tokens: **R_r(n) = d_n**. The
  digest is exactly a recurrent summary, so the Mamba state needs no separate model.
- Expected key of a full block i: K_r(i) = key(T_r[0 : (i+1)·bs], X_r), computed with **our copy**
  of the key function (§2.4).

### 2.3 Observed history: what the worker actually saw
At step t, for each scheduled chunk [s, s+n) of request r, the worker:
- gets addresses A_t(r, p) from engine-supplied data: `SchedulerOutput` block ids in the fast
  tier, or vLLM's own `BlockTables` and Mamba index kernels in the faithful tier;
- reads Obs[A(r, p)] for every p < s, folds them into its digest, and writes G(tok_engine[p], d)
  for each p in the chunk;
- returns S(d) as the sampled token.

So observed values encode whatever the engine actually caused to be read.

### 2.4 What the two sides may share
| Information | Reference side | Worker or observed side |
|---|---|---|
| W (prompts, extras, arrivals, choices) | yes | yes (the engine receives the requests) |
| Request ids | yes, to join records | yes |
| Engine addresses, block ids, slot mappings, claims | **never** | yes, only to *locate* observed values |
| Engine token lists, `num_computed_tokens`, block hashes | **never** | yes, as a real worker would use them |
| Key function | our pinned copy, captured before any injection; later an independent re-implementation, checked against the pinned copy on reference tokens | the engine's (possibly buggy) version |

The rule that **no engine state flows into the expected side** is enforced in code. The reference
module may not import the engine, and an import-graph test checks this.

**Why the oracle can't inherit an engine bug.** An engine fault has to show up in at least one of
three places:
- addresses: the observed value then differs from the ledger;
- tokens: the value differs, and O1 differs too;
- claims: the claimed key or content differs from the ledger.

**Remaining shared dependencies:**
- **M itself.** The mitigation is a self-test that corrupts one slot and must be flagged.
- **The key function, if the bug is in the key function.** Mitigations: the pinned copy, the
  independent re-implementation, and the `unknown-key` check, which fires on any published key
  with no reference history.
- **The translation layer between engine output and addresses**, which both tiers share. The
  mitigation is the GPU confirmer (§6).

E9 tested the key-function path. With the injected parent-ignoring hash, `unknown-key` fired in
3,000 of 3,000 random workloads, while O1 stayed at 0. The pinned key copy is **per engine
version**. After an upgrade, an `unknown-key` storm means the hash scheme changed: triage it as a
contract change, not a bug.

### 2.5 Oracle levels and how they combine
| Level | Checks | Role |
|---|---|---|
| O0 structural | uninit, stale-ref, permission (KVGuard-equivalent) | Baseline; used to label findings |
| O2 claim | Claim lifecycle checks against the ledger (§3) | Main detector |
| O1 end-to-end | Engine-delivered tokens = O_r | Proof of a semantic effect |

How to read combinations:
- **O1 without O2:** a gap in our claim model. Always investigate.
- **O2 without O1:** latent. The state is wrong but never consumed within this run. It is still a
  bug when a published claim is wrong (cache poisoning), so the triage step runs a directed
  follow-up workload that consumes it.
- **O2 and O1:** confirmed semantic in M. The GPU confirmer then checks real tokens.

E9 measured O2 on 12 workloads against O1 on 3 (sync), and 9 against 1 (async). Most poisoned
claims are latent, which is why publish-time checking matters.

### 2.6 Storage identity: generations, reuse, stale references
- **Storage unit** u: a KV block (group, block id), a Mamba state block (group, index), or an
  offload chunk (tier, chunk id).
- **Generation** g(u) goes up on every allocation (hook on `get_new_blocks` and the Mamba
  equivalent). Freeing a block doesn't erase it; reallocating does bump g.
- **Slot record:** (value, gen_written, writer = (r, p), step, tentative).
- **References carry generations.** When a request receives block u (new or a cache hit), the
  adapter records (u, g(u)) in that request's view. Every read or claim goes through a
  generation-tagged reference.

**Labels:**

| Label | Condition | Would a structural checker catch it? |
|---|---|---|
| `uninit` | Current generation, slot never written in it (or gen_written < g(u)) | yes |
| `stale-ref` | Reference generation < g(u): the request points at a block that was since reallocated | yes (permission) |
| `wrong-history` | Current generation, written, but value ≠ ledger | **no**: only this checker |
| `tentative-claim` | A claim covers a tentative (speculative, not yet accepted) slot | partly |

### 2.7 Edge cases
- **Partial blocks.** vLLM keys only full blocks for the prefix cache. A claim covers exactly the
  tokens counted by `block_hash_num_tokens` or the full block. Slots past that are outside the
  claim and never checked against it. A Mamba claim covers "state after n tokens" for its own n.
- **Padding and dummy positions.** CUDA-graph padding and dummy tokens write to the null block.
  The null block may never be claimed. A real (r, p) address that resolves to the null block is
  a violation, and so is a read from it as real history.
- **Positions.** The ledger is indexed by absolute position and values are chained, so position
  needs no separate encoding. The worker uses the engine's position (`num_computed_tokens` plus
  offset). A wrong position produces a wrong address or a wrong value, and is caught.
- **Zeroed blocks** (`new_block_ids_to_zero`) hold ZERO(g). For Mamba, a zero state is legal
  only where the ledger expects R(0).
- **Copy-on-write** (`kv_cache_block_copies`) copies (value, gen_written, writer) into the
  destination, then bumps the destination's generation. The copied content must equal the
  ledger for the destination's claim.
- **Speculative tokens.**
  - Draft positions are written with tentative = true.
  - The drafter is a glassbox choice point. Its proposals come from the choice trace. Acceptance
    means proposal[i] = S(d), so the reference stays a pure function of W, C and M.
  - When k tokens are accepted, the first k slots are committed.
  - Rejected tentative slots may never be claimed (`tentative-claim`). They must be rewritten
    before a committed read.
  - A Mamba state that includes rejected tokens may never be checkpointed. That is the #53912
    class.

## 3. Claim semantics and happens-before (D)

### 3.1 Lifecycle
```
publish ──▶ PENDING ──(all producer writes HB-complete)──▶ READY ──▶ CONSUMED* ──▶ RETRACTED
              │                                                          ▲
              └──(producer cancelled: preempt / abort / never executed)──┘ ORPHANED
```
- **publish(c):** the scheduler calls `cache_full_blocks` or the Mamba checkpoint publish. We
  record the key, the units, n_tokens, the call site and the step.
  - vLLM hashes blocks at `schedule()` time, before the compute runs. **Pending is therefore the
    normal state between scheduling and execution.** That is why a single step-level "check
    after the step" both hid and invented ordering: it couldn't tell a legal Pending claim from
    an orphan.
- **ready(c):** the producer writes that cover the claim have completed under happens-before.
- **consume(c, reader):** a read event through a cache hit on c.
- **retract(c):** the claim is evicted, freed, or its hash is removed.

### 3.2 Checks
| Violation | Condition | Example |
|---|---|---|
| `ready-mismatch` | When c becomes Ready, its content ≠ ledger for its key | key collision (injected) |
| `unsatisfied-consume` | A consume event that isn't HB-after ready(c) | load consumed before the transfer finished |
| `orphaned-claim` | c is still published when its producer is cancelled without completing | **#73405**, now stated formally |
| `unknown-key` | c's key matches no reference history | a key-function bug |

### 3.3 Happens-before for each supported execution path
A step is expanded into an **event list with HB edges**. The fast tier executes one
topological order that the choice controller picks among the orders the HB graph allows. It
therefore can't invent an order the hardware can't produce, and it can explore every order the
hardware might produce.

| Path | Event order and HB edges | Source (vLLM 0.35.0) | Orders allowed |
|---|---|---|---|
| P1 attention, sync | zero → copy-on-write → [per layer: KV write → attend] → sample. One stream, FIFO. Step t before step t+1 | `model_runner.py:1399–1410`; `attention.py:590–630` (write, then attend, ordered by a dummy dependency) | 1 |
| P1a write inside attention (`forward_includes_kv_cache_update`) | Same order, inside the kernel | Allowlist per backend | 1 |
| P1b KV-sharing layers | The layer reads another (earlier) layer's cache and writes nothing | Same file | 1 |
| P2 async scheduling | Same device order as P1. The scheduler's view lags: schedule(t+1) runs before update(t), so claims at t+1 rest on outcomes not yet known | Our depth-2 pipeline; E3 deterministic | 1 per lag choice |
| P3 Mamba hybrid | zero → copy-on-write → `prepare_attn` → `preprocess_state` (Mamba align and pre-copy) → forward (Mamba state update, KV write and attend) → sample → `postprocess_state` (post-align, uses the number accepted) | `model_runner.py:1971, 1851`; `model_states/mamba_hybrid.py:180, 387` | 1 |
| P4 offload (separate stream) | Per job j: TS submit (at step t, after that step's forward); TR the moment the source is read, a choice anywhere in [TS, TE]; TE transfer end; TC completion seen by the scheduler through `get_finished` at a later step. HB edges are **only** the ones vLLM creates (event record and wait; the scheduler waits for TC before reusing or publishing) | `OffloadingWorker` API (R1). The exact event and wait calls per connector are still to be read (V3) | many: this is the search space for PCT |

**P4 checks:**
- A store's value at TR must equal the ledger, else `stale-store`.
- A source unit written or reallocated between TS and TR with no HB edge is a WAR race (the
  #45704 class).
- A load destination consumed before TE is an `unsatisfied-consume`.

**Out of scope:** races inside a kernel, weak memory ordering within a kernel, and multi-GPU
collectives. The GPU confirmer covers what it can of these.

**Fail closed.** The run ends as `unmodeled(field)` instead of passing silently if it meets any of
these that it doesn't model:
- a `SchedulerOutput` field;
- an attention backend;
- a connector type;
- a speculative-decoding method;
- a model-state class.

## 4. Two tiers with separate budgets (B)

| | Fast tier | Faithful tier |
|---|---|---|
| Addresses from | `SchedulerOutput` block ids rebuilt in Python (no manager peek) | vLLM's real `BlockTables`, slot-mapping kernel and `mamba_utils` kernels under `TRITON_INTERPRET=1` (E1, E2) |
| Copies and zeroing | Python | vLLM's copy-on-write, zeroing and Mamba copy kernels on int64 shadow tensors (assumption A1; checked first in Stage 2) |
| Throughput | ≈100 runs/s on 6 workers (E6) | ~1–5 s per run (estimate: 10–20 ms per launch); measured in Stage 3 |
| Budget | Most wall-clock time | **Its own share** (start at 20% of campaign wall-clock), with its own generator profile: fewer requests, more hybrid, offload and speculative events, odd block sizes, many small steps |
| Also runs | — | Every fast-tier finding, plus a random 1% sample of fast-tier clean runs |

**`tier-divergence`** happens when both tiers run the same RunSpec but their event traces differ at
the first point: addresses, written values, claims or verdict. It is a finding with a replay and is
never discarded automatically. Triage compares each side against the *documented contract* for
`SchedulerOutput`, meaning what the scheduler intends the worker to do:
1. **Fast-model bug.** Our Python re-derivation is wrong. Fix the adapter and add a regression
   replay.
2. **Faithful-harness bug.** Our way of driving vLLM's kernels is wrong. Fix it.
3. **Real worker-side bug.** vLLM's worker code does something other than what the scheduler
   intended. **This is a bug report.**

If the contract is ambiguous, the question goes to vLLM maintainers. The shared orchestration glue
is a blind spot for both tiers, and the GPU confirmer is what covers it.

## 5. Search: a research question with a protocol (E)

E5 showed that one feature set, scheduler-state signature pairs, did worse than random on one bug
with 5 seeds. That is one data point, not a disproof. Strategies are plugins behind one interface,
`next(corpus, feedback) → RunSpec`:

| Strategy | Feedback signal |
|---|---|
| Random over a sharing-aware grammar | none. **Required baseline** |
| Semantic state novelty | New claim-lifecycle tuples: (claim type, transition, generation distance, Pending-window length, tier) |
| Dependency-aware | Prefer requests that share prefixes with live Pending or Ready claims |
| Conflict-driven | Schedule events that conflict with pending operations: preempt or abort a producer while its claim is Pending; reuse a unit with a copy in flight |
| PCT | Randomised orders over the HB graph of P2 and P4 events, with a small bug depth |
| Targeted generation | Grammar productions for known shapes: forks, repeated tool output, prefixes at new offsets |

**Protocol:**
- Equal wall-clock budgets, at least 10 seeds per strategy.
- Metrics: time to first detection, and the number of distinct violation signatures.
- **Bug split, frozen before any strategy work:**
  - **Dev set** (tuning allowed): #73405, the #70066 revert, the injected key collision, the
    injected fence removal.
  - **Sealed held-out set** (evaluated once): candidates are #70440 (offload realloc), #45704 or
    #47282 (SimpleCPUOffload stream sync), #63653 (sliding-window load of never-written KV) and
    #53912 (MTP plus prefix cache on hybrid models).
  - The list is written into `bench/heldout.json`, and its hash is recorded in the journal before
    Stage 6. Bugs that need unsupported paths (speculative decoding, sliding window) join when
    their path is modelled.

## 6. GPU confirmation (F)

**Diagnosis:**
- The laptop's RTX 3050 has driver 566.07, which supports CUDA ≤ 12.7.
- The installed torch is built for CUDA 13 and needs an R580+ driver.
- vLLM 0.35.0 on PyPI ships only a CUDA-13 x86_64 wheel (plus `+cpu` and `+xpu`).
- WSL uses the **Windows** driver, so nothing needs installing inside Linux.

**Options:**

| Option | Effort | Notes |
|---|---|---|
| **F1 (recommended):** update the Windows NVIDIA driver to the current R580+ branch | ~15 min, user action | The minimum for CUDA 13 is from the CUDA 13.0 release notes (≥ 580); confirm on NVIDIA's page. Then `torch.cuda.is_available()` in WSL. 4 GB of VRAM fits a 0.5B model with a small KV pool |
| F2: free cloud T4 (Kaggle or Colab) | ~1 h | sm75: check which attention backend vLLM 0.35 picks on a T4 |
| F3: build vLLM 0.35.0 from source against CUDA 12.x | hours | fragile; last resort |

**Confirmer v0** (built in parallel from day 1, run once F1 or F2 is available):
1. Load the minimised replay JSON.
2. Build `EngineCore` directly (not the server), so steps are under our control:
   - `num_gpu_blocks_override` = the profile's block count, `enable_prefix_caching`, priority
     policy;
   - the same `max_num_seqs`, `max_num_batched_tokens` and `long_prefill_token_threshold`;
   - model opt-125m (the tokenizer-free config the shadow uses) or Qwen2.5-0.5B.
3. Add each request at its arrival step and call `step()` once per shadow step.
4. Compare tokens:
   - **Isolation differential:** each request run alone, no prefix cache, greedy decoding.
   - `VLLM_BATCH_INVARIANT=1` (present in 0.35, `envs.py:651`), so batch composition alone
     can't change tokens.
5. **Accept:**
   - The #73405 replay gives a token mismatch on stock 0.35.0 and matches once PR #73405 is
     applied.
   - The FCFS control matches.

   That independently confirms one semantic failure.
6. Later: llmkat-style glassbox checkpoints to confirm Mamba (#70066) on a GPU. A GDN or Mamba
   model may not fit in 4 GB; the fallback is a cloud T4.

**Risk:** shadow steps and real engine steps may not line up, because real steps can cut chunks
differently when token counts differ. The replay records the shadow's `SchedulerOutput` per step,
and the confirmer asserts that the real engine schedules the same chunk sizes. If it doesn't, the
run is reported as `step-misaligned`, not as confirmed or refuted.

## 7. Plan, hypothesis first (A)

| Stage | Scope | Accept when | Time |
|---|---|---|---|
| **0. Minimal core** | §2 oracle module (blake2b M, ledger, generations, labels); fast tier with addresses from `SchedulerOutput`; claim lifecycle for P1/P2; JSON replays; the E4 shrinker; `runs.jsonl` | E9 numbers reproduce; fixed and FCFS clean; self-test fires; `SchedulerOutput` addresses = manager view on 10,000 runs; directed key collision gives `ready-mismatch` + `unknown-key`; import-graph test passes | wk 1 |
| **1. GPU confirmer v0** (parallel) | §6 | #73405 mismatch on stock, match on fixed | days 1–3 after F1 |
| **2. Mamba gate G1** | Day 1: A1 (copy, zeroing and Mamba copy kernels move int64 correctly under the interpreter). Then Mamba claims with R(n) = d_n, the P3 event order, hybrid profiles, revert #70068, search | §1 G1; budget B = 2 CPU-hours on 6 workers; kill at 4×B | wk 1–2 |
| **3. Faithful tier** | §4 with its own budget; divergence triage | G2 | wk 3 |
| **4. Offload** | P4 event model; shadow `OffloadingWorker` (A3); PCT over completions | G3 | wk 4–5 |
| **5. Campaign infrastructure** | Fork pool (E6 design), SQLite store and resume (v1 §6 schema). **Only after G1 passes** | v1's S1 criteria | wk 5 |
| **6. Search evaluation** | §5 protocol on the sealed set | Report; keep only strategies that beat random | wk 6 |
| **7. vLLM main** | New adapter version; nightly run | G4 | wk 7–8 |

**Until Stage 5, storage is files only:** `replays/<sha>.json` (schema v1, no pickle) plus
append-only `runs.jsonl`. The SQLite schema from v1 §6 stays the target for Stage 5.

## 8. Components (changes from v1 only)
- **Identity model and oracle.** It now owns M, the ledger, generations, labels and the claim
  lifecycle. It doesn't import the engine. You write this part by hand; your project doc reserves
  identity rules, the async-copy model and the commit path for hand-writing.
- **Event planner** (new, inside the adapter). Turns `SchedulerOutput` into the step's event list
  plus HB edges for paths P1–P4. Fails closed.
- **Choice controller.** Adds HB-order choices, the TR read instant, and drafter proposals.
- **Tier router** (new). Assigns budgets, profiles and sampling to each tier, and emits
  `tier-divergence`.
- **Confirmer.** Promoted from optional to a Stage 1 deliverable.
- **Everything else** (shrinker, workload grammar, coordinator, store) is unchanged, but its build
  comes later.

## 9. What the oracle guarantees, and what it doesn't
- **Sound with respect to M:** every O2 or O1 violation is a real disagreement between the
  engine-driven worker and the reference, given the workload.
- **What false positives can come from:** only (a) our translation of engine output into
  addresses or events, or (b) a bug in M. The defences:
  - negative controls (fixed versions, FCFS);
  - the self-test;
  - the tier differential;
  - the GPU confirmer.
- **Not complete:**
  - Unmodelled paths fail closed, but they stay unchecked.
  - Numeric and layout bugs (the N class in the corpus) are out of reach.
  - Intra-kernel races are out of scope.
- **Differentiation (honest):** the novel combination is wrong-history detection at claim time for
  hybrid, offload and speculative state, against an engine-independent ledger, with each finding
  labelled against an O0 baseline, run on CPU over searched orders. If G1 fails, the project
  shrinks to "KVGuard on CPU plus a publish check". That is useful, but it isn't a research
  contribution.

## 10. Open verifications (each is small and bounded)
| # | What | When |
|---|---|---|
| V1 | A1: copy, zeroing and Mamba copy kernels move int64 shadow tensors correctly under the interpreter | Stage 2, day 1 |
| V2 | Which `forward_includes_kv_cache_update` backends a CPU-built profile selects; build the allowlist | Stage 0 |
| V3 | The exact event record and wait calls for each offload connector (for the P4 HB edges) | Start of Stage 4 |
| V4 | The minimum R580 driver version for CUDA 13 on Windows | Before F1 |
| V5 | Whether the confirmer's real engine matches shadow chunk sizes step for step | Stage 1 |

## 11. Readiness
**READY FOR STAGES 0–2.** Stages 3 and later are gated on G1. The design no longer rests on any
untested load-bearing assumption except A1, which is checked on day 1 of Stage 2 and has a
fallback: if it fails, the fast tier's Python copies are used for G1, and the faithful tier waits.
