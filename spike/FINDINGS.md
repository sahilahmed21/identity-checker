# Project 1 deep dive: identity checker for inference-engine state

Date: 2026-12-25. Everything in "Tests" was run on this laptop (WSL, CPU only) against the real
vLLM 0.35.0 scheduler. The research parts come from papers and issues read through search and
fetch tools, mostly abstracts plus issue and PR pages. Check every number before citing it.

## Bottom line

Worth a 2-week trial, but not in the form the original plan describes.

- **The pain is real and growing.** I found more than 30 silent wrong-state bugs filed in 2026
  across vLLM, SGLang and LMCache, all in the features this project targets: preemption, priority,
  async scheduling, hybrid/Mamba state, speculative decoding, CPU offload and connectors.
- **The core idea works on the real scheduler.** Hash-only shadow KV plus the real vLLM scheduler
  found the bug upstream fixed on 16 Dec (PR #73405). It reported nothing with the fix applied and
  nothing under FCFS, in both sync and pipelined-async modes.
- **The plan has three weak points.**
  1. The bug it found is one KVGuard would also catch: every finding was an *uninitialised*
     read.
  2. Guided search by code coverage did nothing: branch coverage saturates after about 200 runs.
  3. The identity and provenance-rules idea is already published (arXiv 2609.38706).
- **The best lever I found is checking at publish time, not at read time.** It flags each
  occurrence of the bug, not just the rare ones where someone later reads the bad block: 4× more
  workloads in sync mode and 9× more in async mode, with no false alarms. Published rivals don't
  frame it this way.

## Tests run

Harness: `harness.py`. Each KV slot holds hash(token history up to that position) instead of a
tensor. A fake worker runs the real `Scheduler` / `AsyncScheduler`, and sampled tokens are derived
from the history hash. Two checks:

- **read**: before a request's attention reads a position, the slot must hold *that request's*
  history.
- **publish**: after each step, every block the prefix cache advertises must hold the history its
  hash claims.

Each finding is classed as `uninit` (slot never written since allocation, which a KVGuard-style
init check also sees) or `wrong-history` (written and owned, but the wrong history, which only an
identity check sees).

| Setup (vLLM 0.35.0, random workloads) | Workloads | Read check | Publish check |
|---|---|---|---|
| Priority, sync | 20,000 | 12 (all `uninit`) | — |
| Priority, sync | 5,000 | 3 | **12** |
| Priority, sync, upstream fix ported | 20,000 + 5,000 | 0 | 0 |
| Priority, async (pipelined depth 2) | 20,000 | 8 (all `uninit`) | — |
| Priority, async | 5,000 | 1 | **9** |
| Priority, async, fix ported | 20,000 + 5,000 | 0 | 0 |
| FCFS sync / FCFS async | 20,000 / 5,000 | 0 / 0 | 0 / 0 |
| Self-test (one slot corrupted on purpose) | 10 | 8 flagged | 8 flagged |

Other tests:

- **Upstream PR #73405's own scenario** (`replay_pr73405.py`). The poisoned block is evicted
  before anyone reads it, so the read check sees nothing in any arrival timing I tried. The
  publish check flags it (`pub-uninit` on block 9) and goes quiet with the fix applied.
- **Guided vs random** (`guided.py`, 2 seeds × 10,000 runs). The results are identical: 4 and 3
  hits, with first hits at runs 1308 and 3801. Branch coverage over the scheduler and KV manager
  plateaus at 572 edges, so the corpus never grows past 7 and the mutation stage never engages.
  **Code coverage is not a usable guide for this bug class.**
- **Injected cache-key bug** (`inject_keycollide.py`, with the block hash made to ignore its
  parent). This is the class of LMCache #4086 and the provenance paper. The identity check flags
  `wrong-history`. An init or ownership check passes by construction, because the block was
  written and is shared legally. **This class is the one only an identity checker can see.**
  However, 2,000 random workloads never triggered it: the generator never repeats a block at a
  different offset. **The workload grammar decides what the checker can ever see.**
- **vLLM's own fuzzer misses it.** `tests/v1/core/test_priority_scheduler_random.py` (20,000
  steps, prefix caching, many preemptions) shipped in 0.35.0 next to this bug. It checks only
  that the scheduler output is structurally valid, not that it is the right data.

Fidelity gaps in this spike:

- The block table is read from the manager rather than rebuilt from `SchedulerOutput`, so
  worker-side mapping bugs (KVGuard's "wrong block mapping" class) are invisible.
- No hybrid/Mamba state, speculative decoding, connectors or offload.
- Async is modelled as a fixed depth-2 pipeline.
- One known bug, so the 4× and 9× ratios come from about 12 and 9 positive workloads. That is
  small, so don't quote them as stable.

## Prior work that sets the bar

| Work | What it covers | What it leaves open |
|---|---|---|
| KVGuard (arXiv 2611.06138, Nov) | Shadow record per block: per-request permission plus an init bit. Five checks covering async scheduling, offload, speculative decoding and SSM kernels. Replayed 29 old bugs and found 8 new. Run on an H100, no code link seen | Says it doesn't cover cache-key correctness. Data written in the right lifetime but describing the wrong history passes it |
| Provenance in shared KV caches (arXiv 2609.38706, Sep) | Key contract over adapter, precision, weight version, KV format and tenant salt. A differential checker for key omissions. vLLM + LMCache, SGLang HiCache | Config-level only: no preemption, async, spec-decode, hybrid or event-order coverage. Says it is "not a discovery oracle" |
| llmkat (github.com/sansblues/llmkat) | Hand-built checkpoints whose correct answer is known, so any wrong state shows as a wrong token. Found 3 vLLM bugs including #70066 (Mamba state under the wrong position). Runs on a laptop RTX 3050 Ti | Fixed sweep with no search. Needs a GPU. No async, offload or connectors listed. 0 stars |
| vLLM `kv_checksum` | Content checksums on P/D transfers, checked when the load finishes | Transfers only, not scheduling history |
| vLLM PR #73790 (open) | Snapshot-based hybrid prefix cache with 1,760 randomised test runs ("every hit returned the right blocks") | Test-time, not a runtime invariant. Could change the code the checker targets |
| Others | 2611.30720 (quantised KV, historical restore; cites GRIEF as a multi-request fuzzer), 2612.07778 (KV trace identity), 2605.24259 (resident KV claims), 2609.33477 (SuffixReplay) | Mostly specs or measurements, not bug finders |

## Bug corpus (2026 issues, my reading of titles and snippets, untested)

- **Wrong history while initialised and owned (identity check only, about 12):**
  - vLLM: #70066 (Mamba state at the wrong position), #53912/#43559 (MTP + prefix cache, state
    written by speculative tokens), #43996 (P/D + spec decode drops the wrong block), #72696
    (Mamba CPU-tier hits).
  - SGLang: #44735 and #39830 (HiCache host-tier hit on a hybrid model gives wrong output), #33713.
  - LMCache: #4086 (multimodal hash truncation), #6257/#4492 (stale KV after restart).
  - The provenance paper's adapter, precision and salt cases.
- **Uninitialised or ownership violations (KVGuard catches too, about 7):**
  - vLLM: #73405/#59907 (confirmed above), #63653 (loads never-written SWA KV), #70440 (load
    overwrites in-use block), #29781 (offload race with preemption).
  - LMCache: #4991 (failed store still visible).
- **Copy races needing a start/end model of async copies (about 4):** vLLM #45704/#47282 (missing
  cross-stream sync), LMCache #6673.
- **Below a hash checker's reach (layout, kernel, numerics, about 5):** vLLM #60004 (LHBNC
  layout), LMCache #4463 (packed layout), LMCache #6019, SGLang #29633 (M=1 recompute).

On this reading, more than the original doc's "3 of 10" fall outside KVGuard, but it is a reading
of titles. Step 2 of the plan (a fixed list of about 40 bugs, checked before starting) is still
needed to turn it into a number.

## How to go into it (revised plan)

1. **Make publish-time claim checking the core idea.** Every cache index entry (prefix hash,
   Mamba checkpoint, offloaded chunk, connector key) is a claim about a history. Check the claim
   when it is published and when it is consumed. This shrinks the rare-ordering search problem
   without solving it, and is easy to explain in an interview.
2. **Guide search by state, not code.** Use provenance-flow features: who wrote the block I read,
   how many steps ago, whether that writer is now preempted or finished, and whether the claim was
   published in the same step it was scheduled. Use workload grammars with agent-shaped sharing
   (forks, repeated tool outputs, blocks recurring at new offsets).
3. **Go where KVGuard can't: hybrid/Mamba checkpoints and speculative state.** The first real
   target is reverting vLLM PR #70068 in 0.35.0 and finding #70066 from random hybrid workloads.
   That needs a faithful model of where the worker writes each Mamba state, which is the hard,
   defensible part.
4. **Use llmkat as the confirmation oracle.** Reproduce each CPU finding as wrong tokens on a real
   GPU. This also turns a possible rival into a reason to cooperate.
5. **Gates:**
   - By the end of week 2, find #70066 (fix reverted) plus one connector or offload bug from
     general workloads.
   - By week 8, get one new bug confirmed by maintainers.
   - Otherwise fall back to project 3.

## Run it

```
wsl -d Ubuntu
cd ~/idc && source .venv/bin/activate        # vLLM 0.35.0, source at ~/idc/vllm-src
cd /mnt/c/Users/sahil/.t3/projects/identity-checker/spike
export HF_HUB_OFFLINE=1
python harness.py -n 5000 [--async] [--policy fcfs]   # IDC_FIX=1 ports PR #73405
IDC_SELFTEST=1 python harness.py -n 10                 # checker must fire
python replay_pr73405.py ; IDC_INJECT=keycollide python inject_keycollide.py
```

Each process needs about 1.2 GB of RAM. Run three or fewer at a time on this machine.
