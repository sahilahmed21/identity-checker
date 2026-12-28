"""Scheduler liveness stall: two async host loads in a hybrid model each hold blocks, neither can run.

vLLM only, 0.35.0 (and main through on_main.py) (Scheduler + SimpleCPUOffloadConnector scheduler side + vLLM's test helper for
KV groups). The "worker" is a stub: every load and store a step asks for is reported done with that
step's output. Needs ~/idc/vllm-src (vLLM's tests/) for new_kv_cache_group.

Block sizes follow what `vllm serve` resolves for a hybrid model with prefix caching
(mamba_block_size == block_size, platforms/interface.py:1204), with --prefix-match-unit at half a block.

Usage: python repro.py [--pmu N] [--policy fcfs|priority] [--sync-sched] [--blocks N]
"""
import argparse
import logging
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
sys.path.append(os.path.expanduser("~/idc/vllm-src"))

import torch
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig
from vllm.config.kv_transfer import KVTransferConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1 import kv_cache_interface as KVI
from vllm.v1.core import kv_cache_utils as KU
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor, MambaSpec
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata
from vllm.v1.structured_output import StructuredOutputManager

logging.disable(logging.WARNING)
KU.init_none_hash(sha256)

BS = 32  # attention block size == mamba block size
MAX_LEN = 160


MAX_INFLIGHT = None  # --max-num-inflight-kv-loads


def build(blocks, pmu, policy, async_sched):
    mc = ModelConfig(model="facebook/opt-125m", dtype="float16", seed=0, skip_tokenizer_init=True,
                     max_model_len=MAX_LEN)
    sc = SchedulerConfig(max_num_seqs=8, max_num_batched_tokens=512, max_model_len=MAX_LEN,
                         enable_chunked_prefill=True, is_encoder_decoder=False, policy=policy,
                         async_scheduling=async_sched, max_num_inflight_kv_loads=MAX_INFLIGHT)
    cc = CacheConfig(block_size=BS, cache_dtype="auto", enable_prefix_caching=True, mamba_block_size=BS,
                     prefix_match_unit=pmu)
    transfer = KVTransferConfig(kv_connector="SimpleCPUOffloadConnector", kv_role="kv_both",
                                kv_connector_extra_config=dict(cpu_bytes_to_use=256 * 1024, num_cpu_blocks=256))
    vc = VllmConfig(scheduler_config=sc, model_config=mc, cache_config=cc, parallel_config=ParallelConfig(),
                    kv_transfer_config=transfer)
    groups = [
        new_kv_cache_group(["attn"], AttentionSpec(block_size=BS, num_kv_heads=1, head_size=1, dtype=torch.float32)),
        new_kv_cache_group(["mamba"], MambaManager.layer_config(
            MambaSpec(block_size=BS, shapes=((1, 1),), dtypes=(torch.float32,)), enable_prefix_caching=True,
            num_speculative_blocks=0,
            # Align-mode Mamba layers that export internal prefill checkpoints (mamba/abstract.py:102);
            # their grid is --prefix-match-unit when set.
            num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=pmu or BS)),
    ]
    kc = KVCacheConfig(num_blocks=blocks, kv_cache_groups=groups,
                       kv_cache_tensors=[KVCacheTensor(size=blocks * 1024, layers=["attn"], layer_stride=0,
                                                       block_stride=1024, offset=0)],
                       prefix_cache_retention_interval=cc.prefix_cache_retention_interval)
    cc.num_gpu_blocks = blocks
    if "layers" in getattr(getattr(KVI, "KVCacheStage", None), "__dataclass_fields__", ()):  # main sizes the host pool from this, not from the tensors
        kc.pipeline_stages = (KVI.KVCacheStage(bytes_per_block=1024, layers=frozenset({"attn", "mamba"})),)
    # The engine's startup check (kv_cache_planning._check_enough_kv_cache_memory): one max-length
    # request must fit in the pool.
    needed = sum(g.max_allocated_blocks_per_request(vc) for g in groups)
    if needed + 1 > blocks:  # +1: the null block
        return None, needed + 1
    # Block sizes resolved the way EngineCore does it.
    sched_bs, hash_bs = KU.resolve_kv_cache_block_sizes(kc, vc)
    kc.hash_block_size = hash_bs
    kc.cache_hit_alignment_tokens = KU.resolve_cache_hit_alignment_tokens(kc, vc, sched_bs, hash_bs)
    cls = AsyncScheduler if async_sched else Scheduler
    s = cls(vllm_config=vc, kv_cache_config=kc, block_size=sched_bs, hash_block_size=hash_bs,
            collect_stats=False, structured_output_manager=StructuredOutputManager(vc))
    return s, needed + 1


def request(s, rid, prompt, max_tokens, priority):
    sp = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
    sp.update_from_generation_config({}, 50256)
    return Request(request_id=rid, prompt_token_ids=prompt, sampling_params=sp, pooling_params=None,
                   priority=priority, block_hasher=KU.get_request_block_hasher(s.hash_block_size, sha256))


def step(s):
    out = s.schedule()
    meta = out.kv_connector_metadata
    stores = {meta.store_event: 1} if meta.store_gpu_blocks else {}
    loaded = {r for r in meta.load_event_to_reqs.get(meta.load_event, ())} if meta.load_gpu_blocks else set()
    ids = list(out.num_scheduled_tokens)
    result = ModelRunnerOutput(req_ids=ids, sampled_token_ids=[[7]] * len(ids), logprobs=None,
                               prompt_logprobs_dict={}, pooler_output=[])
    result.kv_connector_output = KVConnectorOutput(
        finished_recving=loaded, kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(stores))
    s.update_from_output(out, result)
    return out


def drain(s, limit=200):
    for n in range(limit):
        if not s.has_requests():
            return True
        step(s)
    return False


def scenario(blocks, pmu, policy, async_sched, lens, max_tokens, verbose=False):
    """lens: per request, (tokens in the warm-up prompt, new tokens appended when it comes back)."""
    s, needed = build(blocks, pmu, policy, async_sched)
    if s is None:
        return None
    prompts = [[1000 * (i + 1) + j for j in range(n + extra)] for i, (n, extra) in enumerate(lens)]
    # 1. Warm the host cache, one request at a time, then empty the GPU prefix cache (/reset_prefix_cache).
    for i, p in enumerate(prompts):
        s.add_request(request(s, f"warm{i}", p[: lens[i][0]], 1, 0))
        assert drain(s), "warm-up stalled"
        for _ in range(3):
            step(s)  # deliver the store completions
    assert s.reset_prefix_cache(), "GPU prefix cache not reset"
    # 2. The same prompts come back together: both are host hits, both load asynchronously.
    for i, p in enumerate(prompts):
        s.add_request(request(s, "AB"[i], list(p), max_tokens, i))
    if drain(s):
        return False
    if verbose:
        kv = s.kv_holding_waiting
        pool = s.kv_cache_manager.block_pool
        print(f"STALL: running={len(s.running)} waiting={len(s.waiting)} kv_holding={len(kv)} "
              f"free_blocks={pool.get_num_free_blocks()}/{blocks} step={s.current_step}")
        for r in sorted(getattr(kv, "_heap", kv)):
            ids = s.kv_cache_manager.get_block_ids(r.request_id)
            print(f"  {r.request_id}: status={r.status.name} computed={r.num_computed_tokens} tokens={r.num_tokens} "
                  f"attn_blocks={list(ids[0])} mamba_blocks={list(ids[1])} "
                  f"still_needs={s._request_remaining_blocks(r)} "
                  f"load_done={r.request_id in s.finished_recving_kv_req_ids or r.status.name != 'WAITING_FOR_REMOTE_KVS'}")
        before = s.current_step
        for _ in range(1000):
            assert not step(s).num_scheduled_tokens
        print(f"  nothing scheduled in {s.current_step - before} further steps")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pmu", type=int, default=BS // 2, help="--prefix-match-unit; 0 = unset (serve default)")
    ap.add_argument("--policy", default="fcfs", choices=["fcfs", "priority"])
    ap.add_argument("--sync-sched", action="store_true")
    ap.add_argument("--blocks", type=int, help="only this pool size (default: search)")
    ap.add_argument("--max-inflight", type=int, help="--max-num-inflight-kv-loads")
    a = ap.parse_args()
    global MAX_INFLIGHT
    MAX_INFLIGHT = a.max_inflight
    # A warm-up prompt just past a half block leaves a mid-block state (48, 80, 112) to hit.
    lens_grid = [(n, extra) for n in (49, 81, 113) for extra in (0, 8, 17)]
    pools = [a.blocks] if a.blocks else range(8, 33)
    tried, stalls, first = 0, 0, None
    for blocks in pools:
        for la in lens_grid:
            for lb in lens_grid:
                r = scenario(blocks, a.pmu or None, a.policy, not a.sync_sched, (la, lb), 16)
                if r is None:
                    continue
                tried += 1
                if r:
                    stalls += 1
                    first = first or (blocks, la, lb)
    print(f"pmu={a.pmu} policy={a.policy} async_scheduling={not a.sync_sched} "
          f"scenarios={tried} stalls={stalls} first={first}")
    if first:
        print(f"first stall: num_blocks={first[0]} (warm_len, extra)={first[1:]} max_tokens=16 "
              f"max_model_len={MAX_LEN} block_size={BS}")
        scenario(first[0], a.pmu or None, a.policy, not a.sync_sched, first[1:], 16, verbose=True)


if __name__ == "__main__":
    main()
