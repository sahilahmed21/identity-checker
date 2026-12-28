# Journal

Newest entries at the bottom. Each entry says what was done, what was decided, and why.

## 2026-12-25

### Are projects 1 and 2 worth pursuing?
- Researched both against prior art. Details are in `research/`.
- **Decision.**
  - Pursue project 1, narrowed to searching event orders.
  - Project 2 has a real gap: PyTorch #210364 and #210490 are confirmed, and the distributed debug
    tooling has no tensor identity. The risk is that it collapses into a small PyTorch name-tag
    patch.

### Deep dive and spike on project 1
- Built `spike/` against the real vLLM 0.35.0 scheduler, using a hash-only shadow KV.
- **Findings:**
  - Reproduced #73405 (priority preemption) in 12 of 20,000 workloads. All were `uninit`. With
    the fix ported: 0.
  - Checking at publish time finds 4–9× more failing workloads than checking at read time. It
    also catches upstream's own test scenario, which read-time checking misses.
  - The injected key collision gives `wrong-history`, but only through a directed workload.
  - Code-coverage guidance is useless: it saturates at 572 edges.
- **Decision:** conditional go. Reframed around publish-time claims plus hybrid/Mamba state, the
  only class proven to be beyond KVGuard. Writeup: `spike/FINDINGS.md`.

### Architecture v1
- Challenged "state-guided" after E5 came out negative.
- Ran experiments E1–E6 and research checks R1 and R3 (`experiments/EXPERIMENTS.md`).
- Wrote v1, ready with bounded assumptions (`architecture/architecture-v1.md`).

### Scored review and architecture v2
- **Review points on v1 (A–F):**
  - A: hypothesis before infrastructure.
  - B: the gap between the two tiers.
  - C: define the oracle formally.
  - D: claim lifecycle and happens-before.
  - E: search is not disproven.
  - F: GPU confirmation early.
- **Ran E9, an independent oracle.** The reference ledger comes from the prompt alone, and keys
  use a pinned copy of the key function.
  - #73405 changes output tokens (O1) in 3 of 5,000 sync and 1 of 5,000 async workloads.
  - Fixed sync, fixed async and FCFS async: all 0.
  - Key-collision injection: `unknown-key` in 3,000 of 3,000 workloads.
- **Verified in vLLM source:**
  - KV write happens before attend, in each layer.
  - Per-step order: zero → copy-on-write → Mamba pre-copy → forward → sample → Mamba post-align.
  - `VLLM_BATCH_INVARIANT` exists in 0.35.
- **Wrote architecture v2.** Main decisions:
  - **Plan order:** the gates come first. G1 (Mamba) is in week 1–2, and the campaign
    infrastructure is deferred until G1 passes.
  - **Tiers:** the faithful tier gets its own budget, and a disagreement between tiers is a
    finding (`tier-divergence`), not a harness error.
  - **Oracle:** O0, O1 and O2 levels; generations; the `stale-ref` label; speculative writes as
    tentative; R(n) = d_n for Mamba state.
  - **Claims:** the lifecycle Pending → Ready → Consumed → Retracted, with `orphaned-claim`
    describing #73405 formally. Each step becomes an event list with happens-before edges, per
    execution path.
  - **Search:** strategy plugins, equal wall-clock budgets, and a sealed held-out bug set.
  - **GPU:** recommended fix is updating the Windows driver to R580+; the confirmer drives
    EngineCore step by step with an isolation differential.
- **Persistence:** created `docs/` (this folder) and copied the experiment scripts into
  `spike/arch/`.
- **Open:**
  - Update the driver, or choose a cloud T4.
  - Freeze `bench/heldout.json` before Stage 6.

### Implementation started
- **Gating rule:** before the next stage starts, that stage's acceptance
  checks from architecture v2, §7, are rerun.
  - Stage 1 (GPU confirmer) is code only until the driver is updated.
  - Stages 3 and later start only if G1 passes.
- **Stage 0:** the `idcheck/` package (model, oracle, vLLM 0.35 adapter, fast tier, run
  and replay, shrinker, CLI, tests).

## 2026-12-25: Stage 0 built
- **Built:** `idcheck/` (model, oracle, vLLM 0.35 adapter, shadow worker, runner, shrinker, CLI)
  and `tests/` (20 passing).
- **Measured:** stock reproduces E9 (O2 on 12 sync / 9 async of 5,000; O1 on 3 / 1); fixed and
  FCFS controls 0; address rebuild 0 mismatches; 0 `unmodeled`. Full table in
  [experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md), section "Stage 0".
- **Open:** claims are observed only through `BlockPool.cache_full_blocks`, so another publish path
  would go unnoticed rather than fail closed. The attention-backend allowlist (V2) is not built.

### Review: Stage 0 accepted
- **Rerun:**
  - pytest: 20 of 20 pass.
  - Stock, 800 workloads: seed 695 flagged as `orphaned-claim` plus an output mismatch.
  - Fixed async, 800 workloads: clean.
  - Address cross-check: 0 mismatches out of 105k request-steps.
- **Oracle change checked:** the stage changed the Ready rule so that "a claim over positions
  already executed is Ready when published". This still runs the content check (`_ready`), so it
  can't hide `uninit` or `wrong-history`.
- **Carried into Stage 2:**
  - Fail closed on unknown claim publish paths. Stage 0 only hooks `cache_full_blocks`.
  - Campaigns never triggered the copy-on-write or zeroing paths.
- **Stage 2 (G1) started.**
  - It runs with fix:73405 in both arms, so #73405 can't mask the result.
  - Revert #70068 by monkeypatching `_decode_resume_block_idx`.
  - Budget B ≈ 2 CPU-hours. If the bug isn't found within B, run a directed replay to tell a
    search problem from an oracle problem.
- **Order change:** Stage 1 (GPU confirmer code) is deferred until after G1, so only one vLLM-heavy
  job runs at a time (memory limit).

## 2026-12-26: G1 passed
- **Result:** treatment flagged 160 sync / 1,384 async hybrid workloads, all
  `mamba/ready-mismatch:wrong-history`, O0 silent on all; control clean on all 1,528 flagged
  seeds; 0 address/index mismatches on ~250k checks; shrunk replay reproduces and is clean with
  the fix. Details: EXPERIMENTS "Stage 2". G1 row in architecture-v2 §1 marked passed.
- **Stage 3 (faithful tier, G2) started**, on one vLLM process while the G1 control ran.
- **Still open:** Stage 1 needs the driver update or a cloud T4; Stage 5 campaign
  infrastructure is now unblocked but waits behind Stages 3–4.
- **Later totals** agree with those above.
  Extra arm: T async from seed 1,000,000 flagged 699 of 12,770 (first at the 4th workload).
  Recorded for later:
  - **Deviations from v2:** a block copy no longer bumps the destination's generation;
    preempted-request claims are cancelled after vLLM frees the blocks; the claim-path
    fail-closed check covers block hashes only.
  - **Risk, independence:** Mamba checkpoint placement comes from vLLM's own helper and is not
    checked independently, yet the bug depends on it. Add an expected-side placement rule
    before G4.
  - **Risk, search optimism:** the hybrid generator was written knowing the bug's shape, so
    G1's time-to-detect is optimistic. The Stage 6 sealed set must use generators frozen first.

## 2026-12-26: Stage 3 built (faithful tier, gate G2)
- **Built:** `idcheck/faithful.py` (vLLM's GPU-worker state code under the Triton interpreter),
  trace comparison and `tier-divergence` in `run.py`, a minimal tier router (`--tier`,
  `--faithful-share`), the `faithful` generator profile, `inject:slotmap`.
- **Measured:** injected slot-mapping fault flagged on 230/230 seeds by the faithful tier and 0/230 by
  the fast tier; 2,600 paired runs on `fix:73405`, 0 divergences; G1 replay flagged identically.
  About 3 s (attention) and 14 s (hybrid) per paired run.
- **Triage:** two faithful-harness bugs found and fixed (stale bytes erased on reallocation;
  column-major copy list causing a segfault). No fast-model or worker-side bug.
- **Open:** review rerun of G2. Numbers and limits are in EXPERIMENTS.md, "Stage 3".

### Review: Stage 3 accepted (2026-12-26)
- **Rerun:** pytest 32/32; G1 replay in the faithful tier gives the same
  `mamba/ready-mismatch:wrong-history` (`identical: true`); campaign rows from line 73,720:
  2,600 paired `fix:73405` runs, all clean, 0 divergences.
- **Detector sensitivity (new check):** `inject:slotmap` in *paired* mode on fresh seeds
  1000+ gives `tier-divergence` on 35 of 35 (15 attention, 15 faithful profile, 5 hybrid), so
  the zero-divergence campaign is not a blind detector.
- **Carried forward from the stage's open risks:** the faithful tier hasn't exercised CUDA-graph
  padding, spec decode, conv state, the checkpoint exporter or sliding window; attention and
  Mamba share one shadow tensor for zeroing; Mamba copy tiling set to 1. Possible upstream
  hardening (column-major copy list without pinned memory) is untested on GPU: not a bug claim.

### Held-out set frozen early (2026-12-26)
- `bench/heldout.json`, sha256 `969321f36aff6a6bee2d155171dce023a664a7a98fb3ed2bc041752fa10596ee`.
- **Why now, not before Stage 6:** G3 needs a real offload bug, and two of v2's held-out
  candidates were offload bugs. Building Stage 4 against them would contaminate the set.
- **Change from v2 §5:** #45704/#47282 moves to the dev set as G3's real bug (the only offload
  bug modellable on 0.35.0 without spec decode or sliding window). Added to held-out: PR #72696,
  #31210, #43996. Held-out bugs all need paths not yet modelled, so Stage 6 may evaluate only
  part of the set.

## 2026-12-26: Stage 4 built (offload, gate G3)
- **Built:** `idcheck/offload.py` (vLLM's `SimpleCPUOffloadWorker` and copy loop on fake streams and
  events; `random` and `pct` choice controllers), P4 checks in the oracle, profiles `offload` and
  `offload-hybrid`, variants `inject:fence` and `revert:46278`, `tests/test_offload.py`.
- **#45704 is fixed in 0.35.0; #47282's worker code is not**, but it isn't reachable on the modelled
  paths (the scheduler defers block frees). So G3's real bug is the revert of #46278.
- **Measured:** both found, labelled `stale-store`/`war-race`; controls clean (8,000 fast, 4,000
  paired, 0 divergences); 41 tests pass; non-offload results unchanged on 2,400 seeds. PCT beats
  random by about 20x on `inject:fence` and 2x on the attention revert; random matches or beats PCT
  on the hybrid revert. Details: EXPERIMENTS "Stage 4".
- **Observed, not chased:** 11 hybrid control runs stall in vLLM's scheduler (two block-holding
  requests, nothing running). Unconfirmed.
- **Held-out set:** not edited (hash unchanged); no held-out diff read or reproduced.
- **Open:** review rerun of G3.

### Review: Stage 4 accepted, G3 passed (2026-12-26)
- **Rerun:** `bench/heldout.json` hash unchanged; campaign rows match the stage's
  table; 0 violations in any `fix:73405` offload arm; both replays (`55b0edb9d8040517` fence,
  `d8108ccb47b1aa76` revert:46278) identical in fast and faithful tiers and clean when fixed
  (`spike/arch/g3/*_fixed.json`).
- **New check: fixed version under PCT** (the Stage 4 controls were random only): 600 runs
  each of offload attn d=3 async, offload-hybrid d=3 async, offload-hybrid d=1 sync → 1,798
  clean, 2 step_cap, 0 violations (`spike/arch/g3/pct_ctl_*.json`). So the PCT detection rates
  contain no false alarms from order alone.
- **Reading of G3:** the reverted #45704 shows up as `stale-store:uninit`, an S-class label. A
  structural check at copy time would also catch it, so G3 supports "async copies need a
  model", not "identity is needed". The identity case still rests on G1.
- **Gaps carried:** TR = TE (no partial copies); `OffloadingConnector` fails closed; #47282's
  load half isn't reachable on modelled paths.
- **Next:** triage the hybrid-offload stall (possible vLLM scheduler head-of-line deadlock)
  outside the harness before Stage 5.

2026-12-26: Stage 4 stall triaged. Real vLLM liveness bug (0.35.0 and main 89353a379): an async load ending inside a Mamba block is under-reserved by one block. Needs --prefix-match-unit; standalone reproducer in spike/arch/stall/. See EXPERIMENTS.md "Stall triage". Nothing filed upstream.

### Review: stall triage (2026-12-26)
- **Rerun:** `spike/arch/stall/repro.py` (imports only vLLM and vLLM's test utils,
  no `idcheck`) on 0.35.0: 24 of 1,944 scenarios stall, first at 9 blocks, matching the first run.
- **Verdict accepted:** a real scheduler liveness bug (mid-Mamba-block load hit → copy-on-write
  needs one block the reservation didn't count → head-of-line block with nothing running to
  preempt). It is still present on main `89353a379`.
- **Strength of the claim:** shown only at toy scale (9–21 blocks, prompts ≤ 497 tokens) and
  only with non-default `--prefix-match-unit`; no stall at 977 or 1,969 tokens; not run on a GPU
  with a real hybrid model. Related: #65938 (open, similar symptom), PR #71661 (open, would
  likely mask it). Nothing posted upstream.
- **Fit to the thesis:** a liveness bug, not wrong state. It is a by-product of driving the real
  scheduler, not evidence for the identity check. It could count toward G4 only if liveness bugs
  are counted.
- `~/idc/vllm-main` (364 MB, WSL) kept for reruns.

### Stage 5: campaign infrastructure (2026-12-26)

- Fork pool, `campaigns.db`, `--resume`, `report`; `runs.jsonl` imported (173,690 rows), new campaigns
  write only to SQLite.
- v1 S1 checks: 89.5 runs/s attention on 6 workers (hybrid 27.4, offload 50.6), kill and resume with
  no duplicate or missing seed, #73405 shrinks to 3 requests, faults classify, pool equals
  `runs.jsonl` on 3 × 1,000 seeds; 47 tests pass. Details: EXPERIMENTS "Stage 5".
- `bench/heldout.json` not read or edited.
- **Open:** review rerun.

### Review: Stage 5 accepted (2026-12-26)
- **Rerun:** pytest 47/47; 88.4 runs/s attention on 6 workers (seeds 2,000,000+;
  worker PSS ≈ 130 MB, 3.5 GB available); `spike/arch/s5/kill.sh` worker kill → (3000, 3000,
  0, 2999), 1 death retried; pool = `runs.jsonl` on 1,000 hybrid seeds, 0 differ.
- **Oracle speed edits checked:** caches on the pure hash functions G and F; `consume` skips
  units with no claims; `read` inlines `_label`. Equivalent (they differ only if a slot was
  written with the value `None`). No check was removed.
- **Blocker found for Stage 6:** every held-out bug needs an unmodelled path (spec decode,
  sliding window, `OffloadingConnector`, synchronous loads, P/D). Stage 6 as written can't
  evaluate anything.
- **Decision:** insert **Stage 5b (path coverage)**: model sliding window, `OffloadingConnector`
  and synchronous loads from vLLM 0.35.0 source only, without reading held-out issues or fixes.
  Spec decode is left for later (largest). G4 on main needs these paths anyway.

### Stage 5b: sliding window, OffloadingConnector, synchronous loads (2026-12-26)
- All three paths are modelled in both tiers; a planted fault in each is found by search. 56 tests
  pass; earlier results unchanged on 1,000 seeds × 3.
- Controls on `fix:73405`: sliding window and attention-only offloading are clean. Hybrid offloading
  is not: two vLLM 0.35.0 candidates, (A) sync-load admission one block short and (B) new block zeroed
  before the deferred store is flushed. Not fixed, not reported, not checked on a GPU or upstream.
- Whether A or B overlaps a held-out bug was not checked (implementer did not read the held-out set).
  To check before Stage 6 uses either path as a control.
- A Stage 5 acceptance campaign was deleted by mistake and rerun under the same id (findings
  identical). Details: EXPERIMENTS "Stage 5b".
- `bench/heldout.json` not read or edited.
- **Open:** review rerun.

### Review: Stage 5b (2026-12-26)
- **Rerun:** pytest 56/56; `bench/heldout.json` hash unchanged; `s5b_triage.py`
  accounts for every non-clean control run as candidate A (`engine-exception`) or B
  (`violation`); the deleted Stage 5 campaign is back (3,000 of 3,000 seeds; 2,992
  clean and 8 violations).
- **Candidate A reproduced with vLLM only** (`cd ~/idc/vllm-src && python -P
  spike/arch/syncload/repro.py`; it needs vLLM's `tests/`, so don't run it through `w.sh`,
  whose `PYTHONPATH=.` shadows them): with a 7-block pool, a hybrid synchronous load raises
  `Cannot get 1 free blocks`, while pools of 6 (refused) and 8 (runs) are fine. Admission is off
  by one.
- **Candidate B not reproduced outside the harness.** It rests on attention and Mamba sharing one
  shadow tensor (flagged unchecked in Stage 3).
- **Possible overlap with held-out bugs** (A is near PR #72696's path, B near #31210's). A separate
  blind comparison with the held-out issues reports verdicts only, so the search code is built
  without seeing them. If one matches, generic search found a sealed bug
  before Stage 6, which is an uncontaminated detection, and the journal will record it as such.

### Blind-check verdict on A and B (2026-12-26)
- Neither A nor B is a held-out bug, and the held-out set stays sealed. A = #70742 (fix PR #70743), B = #59409 (fix PR #59410),
  both fixed in v0.36.0 (released 2026-12-25). B confirmed real (0.35.0 aliases groups).
  Details: EXPERIMENTS "Stage 5b candidates A and B".
- **Consequences:**
  - A and B join the dev set (public, known now). `bench/heldout.json` is unchanged.
  - Stay pinned to 0.35.0 until Stage 6's held-out evaluation has run, and implementers must not
    read #59409, #59410, #70742 or #70743 threads' cross-references.
  - v0.36.0 is out, so Stage 7 targets main (or 0.36.0) after Stage 6.
- **Next: Stage 6 in two phases, per v2 §5.**
  - **6a:** build and tune the strategy plugins on the dev set only, then freeze the code (record
    its hash).
  - **6b:** a separate pass prepares the held-out variants (it must read their fixes) and
    runs the frozen strategies once.

### Stage 6a: strategies built, tuned on dev, frozen (2026-12-26)
- Six strategies behind `next(seed, corpus, feedback)`; corpus stored for resume;
  `campaign --strategy --budget`; `spike/arch/s6/eval.py`.
- Dev set, 10 seeds × 7 bugs: `pct` beats random on `inject:fence` (clearly), #45704 and B (weakly);
  nothing beats random on #73405 or #70066; `dependency` and `conflict` never beat it (kept, flagged).
  The dev bugs are all found by random within seconds, so the set separates strategies poorly.
- Frozen: `bench/strategies.lock.json`, sha256
  `8b86ffa13f42366829e020fc1064f2d5f899ad04353b4744fed07c375379aecd`. Nothing changed after it.
- 66 tests pass; `compare.py` 0 differences ×3. No held-out material read; `bench/heldout.json`
  unchanged.
- **Open:** review rerun; 6b as a separate pass (command in EXPERIMENTS "Stage 6a").

### Review: Stage 6a accepted (2026-12-26)
- **Check:** `bench/strategies.lock.json` sha256 `8b86ffa1…aecd`; all 19 locked file
  hashes match; held-out hash unchanged; pytest 66/66; `dev.json` fence cells agree with the
  stage's table (pct median runs-to-detect 1 vs random 25).
- **Reading:** dev bugs are easy for random (70 of 70 cells detected). Only `pct` on `inject:fence`
  clearly beats random; `dependency` and `conflict` never do. The dev set separates strategies
  weakly.
- **Stage 6b** runs as a separate pass that may read held-out fixes but may not edit
  locked files. Detection is differential (flagged on the bug variant, clean on the same RunSpec
  without it), and a directed-replay reach check separates oracle reach from search.

### Stage 6b: held-out evaluation run once (2026-12-26)
- Oracle as frozen reaches 1 of 6 held-out bugs (#31210); all six strategies find it, 10/10, at run 0.
- #72696 is a **harness gap**: the frozen harness puts sync loads before the Mamba pre-copy, stock
  0.35.0 does the opposite. Found 10/10 by every strategy once `s6b/patch.py` restores stock order
  (not blind).
- Not evaluable: #70440, #53912/#43559, #43996 (spec decode, P/D); #63653 (multi-block offload chunks
  fail closed).
- No strategy differs from random. Locked command run once; lock and held-out hashes unchanged.
  Details: EXPERIMENTS "Stage 6b".

### Review: Stage 6b (2026-12-26)
- **Check:** all 19 locked hashes match after the run; held-out hash unchanged.
  Step order confirmed in vLLM 0.35.0 source: `preprocess_state` (Mamba pre-copy,
  `v1/worker/gpu/model_runner.py:~1971`) runs before `kv_connector.pre_forward` (sync load,
  `:2177`/`:2201`). The harness had them reversed.
- **Held-out result, blind and as frozen:** 1 of 6 found (#31210, via `revert:31341`). All six
  strategies find it on about the first run, so none differs from random. 4 of 6 are not
  evaluable (spec decode, P/D, multi-block offload chunks).
- **Harness false negative:** stock 0.35.0 still has #72696, and the frozen harness reports it
  clean because of the order inversion. With the order restored it is flagged 200/200 with
  `wrong-history`, but that is **not** a blind result.
- **Lessons:**
  - The hand-written step order is the "shared orchestration glue" blind spot that v2 §4 named,
    and it produced a real miss. Fix the order, and check every hand-written step order against
    `model_runner.py` mechanically, not by reading.
  - #31210 is the same class as dev bug #45704 (missing wait), so the generalisation evidence is
    weak.
  - The strategy question is unanswered: every evaluable bug is too easy. A harder benchmark
    would need bugs that random misses.
- **Held-out set is now spent.** Any future generalisation claim needs a new sealed set.

### Stage 5c: step order fixed and checked (2026-12-26)
- The harness step now follows `execute_model`: zero, CoW, pre-copy, connector `pre_forward`, forward,
  sample, `post_forward`, `postprocess_state`. `tests/test_order.py` runs vLLM's real runner and engine step
  on CPU and fails on any difference (shown failing with the order swapped back).
- Stock `offloading-hybrid-sync` is flagged (stock sync 1,172/2,000; #72696), and most are clean with
  `fix:72696`. Not a blind result.
- B (#59409) also covers the Mamba pre-copy writing before the flush; the old order hid it. Needs a blind
  confirmation.
- Second harness bug fixed: `copy_state` lost the stale mark (28 tier divergences, now 0).
- 80 tests pass; no `OTHER` control rows. Details: EXPERIMENTS "Stage 5c".

### Review: Stage 5c accepted (2026-12-26)
- **Rerun:** pytest 80/80; `tests/test_order.py` 14/14, including
  `test_the_check_fails_on_the_old_order`. The order check runs vLLM's real `execute_model`,
  `sample_tokens`, connectors and engine step on CPU with the model and kernels stubbed, so the
  step order is now derived from vLLM, not hand-written.
- **#72696 now flagged on stock 0.35.0** (1,172 of 2,000 sync), mostly clean under `fix:72696`.
  Not a blind result.
- **Classification accepted:** the newly exposed Mamba pre-copy overwrite before a pending store
  is flushed counts as B (#59409). Same root cause (stores not drained before this step's
  writes), and the same upstream fix (#59410) removes it.
- **Next: Stage 7** (vLLM main or 0.36.0 adapter, campaigns, triage) aimed at G4.

### Stage 7: checker ported to vLLM main (2026-12-27)

- Target: main `31f9bd03b` in `~/idc/.venv-main`; 0.35.0 still works from the same code.
- 66 campaigns, 294,827 runs: all clean, 0 tier divergences. **No new candidate; G4 not met.**
- Known bugs are fixed on main and still detected with the revert or fault flag where one exists.
- The Stage 4 stall (#65938, PR #71661 open) still reproduces on main.
- Nothing posted upstream. Details: EXPERIMENTS "Stage 7".

## 2026-12-27: Review of Stage 7 (vLLM main 31f9bd03): accepted, G4 not met

- **Tests rerun:** on 0.35.0, 80 passed and 1 skipped. On main (`0.36.0rc1.dev886+g31f9bd03b`), 79 passed and 2 skipped. Both match the first run, and `test_order.py` passes on both.
- **Campaign logs** (`spike/arch/g4/*.jsonl`): 66 campaigns over 11 profiles, 294,827 runs, every one `clean`, with 0 tier divergences.
- **No weakened checks:** `oracle.py` and `model.py` have not changed since Stage 5c. Stage 7 edited only the adapter, the offload modules, `faithful.py`, `run.py` and `campaign.py`.
- **Fresh-seed regression:** `spike/arch/g4/orch/regress_fresh.py`, seeds 5,000,000 and up, 200 runs a row, results in `regress_fresh.jsonl`. Every stock run is clean, and every flagged run is clean on its stock pair. The rates fit the stage's 0..N rows:

  | Bug | Flagged / 200 |
  |---|---|
  | #73405 attn | 0 (first run: 0.2%) |
  | #73405 hybrid | 3 |
  | #59409 offloading-hybrid | 18 |
  | #59409 -sync | 20 |
  | #72696 | 106 |
  | #31210 | 198 |

- **Pool hang:** my first wrapper, which imported `regress` and opened the pool at module level, hung inside the fork pool. That was a problem in my own script, not a finding; copying `regress.py` with only the seed range changed ran normally.
- **Verdict:** accepted. G4 is not met, because there is no new candidate on main.
- **What a clean result here does not show:** the expected side takes Mamba checkpoint placement from main's own scheduler (`mamba_prefill_checkpoints`), so a placement bug would pass as clean. That is the open "expected-side placement rule" item. The copy engine and the Mamba shadow are stubs, and spec decode, P/D, PP/DCP, aborts, lazy offload and other connectors are not modelled. A negative G4 is a statement about the modelled paths only.
