# Bug corpus: silent wrong-state bugs in 2026 (vLLM, SGLang, LMCache)

Status: classified from titles, snippets and a few full pages. **Untested** except where marked.
These classes predict which oracle could catch each bug:

- **H (history):** written and owned, but the wrong history. Only an identity check catches it.
- **S (structural):** uninitialised, stale reference, or ownership violation. KVGuard-style checks
  also catch it.
- **A (async copy):** needs an explicit model of a copy's start, source-read and end.
- **N (numeric or layout):** below a hash-level checker's reach.
- **?** unknown.

## vLLM
| Issue / PR | Summary | Class | Status / notes |
|---|---|---|---|
| PR #73405 / issue #59907 | Same-step priority preemption leaves hashed, never-computed blocks in the prefix cache | S | **Confirmed by our tests** (all `uninit`). Fix merged 2026-12-16, after 0.35.0 |
| #59907 (R1, R4) | Encoder-cache hash left without the encoder running; priority inversion | S / ? | Open; PR #59963 |
| #70066 / PR #70068 | Mamba prefix caching caches a block's state under the wrong position after preemption (async) | **H** | Closed 2026-11-26; the fix is in 0.35.0. **Primary hypothesis target** (revert the fix) |
| #53912, #43559 | MTP + prefix caching corrupts output on hybrid models (state overwritten by speculative tokens) | H | Reported unfixed in 0.28 |
| #60174 | DFlash2/DSpark drafter + prefix-cache hit collapses NVFP4 output | ? | Closed after 0.31 |
| #39146 | KV block corruption in base scheduler with spec decode | ? | |
| #43996 | P/D + spec decode: prefix-cache trimming drops the wrong block | H | |
| #29781 | LMCache CPU offload: wrong output under concurrency (preempted blocks overwritten mid-copy) | A / S | |
| #31210 | OffloadingConnector restores bad KV under load | ? | 0.13.0 |
| #45704, #47282 | SimpleCPUOffload: missing cross-stream sync (store, then load WAR) | A | PR #46278 fixed half |
| PR #70440 | Load overwrites in-use KV blocks (draft model) after free and realloc | S | |
| #60004 | OffloadingConnector with LHBNC layout gives wrong output on CPU hits | N | |
| #63653 | Offloading loads never-written KV for sliding-window layers | S | |
| PR #72696 | Hybrid Mamba sync loads give wrong output; workaround disables them | H / ? | |
| #76141 | `reset_prefix_cache` RuntimeError under async + deferred block free | crash | Open, 2026-12-21. Our engine-exception class would report it |
| #52897, #40696 | Hybrid prefix cache never hits | perf | Not correctness |

## SGLang
| Issue / PR | Summary | Class |
|---|---|---|
| #44735, #39830 | HiCache host-tier hit on hybrid GDN model returns wrong output (recurrent state) | H |
| #30850, #39745 | Hybrid-Mamba prefix ending on a chunk boundary is never backed up | S / H |
| #33713 | Mamba nodes pruned instead of downgraded on eviction | H / ? |
| #29633 | M=1 recompute corrupts the first token | N |
| #59189, #24121 | HTTP 500 / CUDA-tensor crash | crash |

## LMCache
| Issue / PR | Summary | Class |
|---|---|---|
| #4086 | Multimodal key collision (16-bit mm-hash truncation, ignored extra_keys) | **H** (key) |
| #4463 | Silent corruption on vLLM 0.26 fused/packed layout | N |
| #6257, #4492 | KV corruption after vLLM restart while the MP server stays up | H |
| #4991 | Failed stores stay visible to lookups | S / H |
| #6673 | Torch fallback memcpy not ordered with the transfer stream | A |
| PR #6019 | Corruption when the backend doesn't support the configured block size | N / ? |

## KVGuard's 29 historical and 8 new bugs
Listed in [prior-art.md](prior-art.md). By KVGuard's construction they are S-class; that is the
baseline our checker must also cover.

## Rough tally (titles only)
H ≈ 12, S ≈ 7, A ≈ 4, N ≈ 5, unknown ≈ 4. Turning this into a measured number is the
"fixed list of ~40 bugs" step; see the architecture's validation bench.
