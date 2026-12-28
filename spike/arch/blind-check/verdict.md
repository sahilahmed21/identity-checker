# Blind-check verdict: candidates A and B (2026-12-26)

**Bottom line: neither A nor B is a new bug.** Both are real in vLLM 0.35.0, both were already reported upstream, and both are fixed in v0.36.0 (released 2026-12-25) and on main. Do not file them.

## 1. Held-out overlap

A vs PR #70440: unrelated
A vs #63653: unrelated
A vs #53912 / #43559: unrelated
A vs PR #72696: related. A is a block-count error in hybrid admission that makes `schedule()` raise on a synchronous connector load; it shares that path but never changes KV contents.
A vs #31210: unrelated
A vs #43996: unrelated

B vs PR #70440: unrelated
B vs #63653: unrelated
B vs #53912 / #43559: unrelated
B vs PR #72696: related. B's root cause is block zeroing running before the pending store is drained, and it has its own upstream report and fix.
B vs #31210: unrelated
B vs #43996: unrelated

No candidate is "same" as any held-out entry. Confidence note: #31210 has no confirmed root cause upstream, so that row rests on B needing a hybrid model with zeroing on, and on A needing a sync load on a hybrid model.

## 2. Does B depend on a harness artefact? No. Real vLLM 0.35.0 overlays the groups

Paths are under `vllm/` in the installed 0.35.0. There is no `shared_by` field; the sharing is by address.

- `v1/worker/utils.py:596-642` (`allocate_kv_cache`): every `KVCacheTensor` is a view into **one** backing buffer; "Cache groups overlay each other, so tensors may address the same bytes."
- `v1/core/kv_cache_planning.py:544` (in `get_kv_cache_config_from_groups`, :513): "Groups alias from byte 0". Layer-compact layouts require matching strides so that the overlay is exact (`_overlaid_layers_match`, :453).
- `v1/kv_cache_interface.py:629-648` (`KVCacheTensor`): overlapping ranges alias, "sound because a block ID is owned by one group at a time".
- `v1/worker/utils.py:105` onwards (`KVBlockZeroer`): zeroes the attention layers' pages of a block ID; Mamba layers are skipped as *views*, but their bytes lie in the same block.
- `v1/core/single_type_kv_cache_manager.py:229`, `:1854`: only blocks allocated by managers with `zeroes_new_blocks` are recorded; `MambaManager` sets it `False`.

So, more precisely than the Stage 5b text:

| Old owner of the block (store pending) | New owner | Old data destroyed by zeroing? | Needs the overlay? |
|---|---|---|---|
| attention | attention | yes | **no** (same group, same bytes) |
| Mamba | attention | yes, over the attention span | yes |
| any | Mamba | not by the zeroer | n/a |

B therefore does not rest on the overlay alone. It needs zeroing to be on, which a hybrid model does (`v1/core/kv_cache_planning.py:1477-1479`). If the Mamba state is wider than the attention pages in a block, the Mamba-old-owner case is only partly overwritten.

Ordering in 0.35.0: `v1/worker/gpu/model_runner.py:1883` calls `update_requests`, which zeroes at `:1399-1401`; `handle_preemptions` runs only later, from `pre_forward` (`model_runner.py:2177`/`:2201` → `v1/worker/gpu/kv_connector.py:167`).

## 3. Upstream status

### B: reported and fixed

- Issue: https://github.com/vllm-project/vllm/issues/59409 ("V2 runner handles KV preemptions after request updates can overwrite pages", opened 2026-09-30, closed). Its comments include third-party GPU reproductions on hybrid models with `OffloadingConnector` (one reports user-visible corrupted output on 0.30.0).
- Fix: https://github.com/vllm-project/vllm/pull/59410, merged 2026-12-07T07:39Z. It is **not** in v0.35.0.
- v0.36.0 has it: `handle_preemptions` at `v1/worker/gpu/model_runner.py:1930`, before `update_requests` at `:1939`. Main (local checkout) the same, `:1976` before `:1985`.
- By source, the reorder covers both of B's forms (deferred and in flight), since `handle_preemptions` submits and waits for `jobs_to_flush` before any zeroing. The checker was **not** rerun on the fixed code.
- Not the same as https://github.com/vllm-project/vllm/issues/76065 (open; a Mamba hand-off store with speculative decoding, which the checker does not model).

### A: reported and fixed

- Issue: https://github.com/vllm-project/vllm/issues/70742 (same error, same function `MambaManager.get_num_blocks_to_allocate`, same one-block-per-Mamba-group under-count). Also affects `DecodeBenchConnector` and MoRIIO READ.
- Fix: https://github.com/vllm-project/vllm/pull/70743, merged 2026-12-08T01:49Z. Not in v0.35.0.
- v0.36.0 has it (`v1/core/single_type_kv_cache_manager.py:2402`, `:2443`); main has it too (`:2541-2582`).
- Checked here: a temporary copy of 0.35.0 with the predictor change hand-ported (the patch does not apply cleanly) makes `spike/arch/syncload/repro.py` refuse admission at pool 7 instead of raising; pools 8-10 schedule. Unpatched still raises at pool 7.

## Which are new-bug candidates, and what a report would need

**Neither.** No maintainer report is needed. They can be described as blind rediscoveries of two real 0.35.0 bugs with public fixes, subject to:

- **B:** we have no GPU or real-model run of our own. Claiming it independently needs a 0.35.0 hybrid model on a GPU with `OffloadingConnector`, comparing the CPU-tier bytes (or outputs) against recompute, then the same on v0.36.0.
- **A:** the CPU scheduler repro already suffices for 0.35.0. A real-model run is optional.
- **Checker:** confirm B's violations disappear when the adapter models the v0.36.0 ordering.

**Blinding caution:** keep the target pinned at 0.35.0 until Stage 6 has run, and have implementers not browse the linked threads before then. I found no held-out numbers in the bodies or comments of #59409, #59410, #70742 or #70743, but GitHub's cross-reference timelines were not checked for all four.
