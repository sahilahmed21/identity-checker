"""vLLM 0.35.0 only (no idcheck): a synchronous OffloadingConnector load into a hybrid (attention + Mamba)
model passes admission one block short, and `allocate_new_blocks` then raises.

Run: cd ~/idc/vllm-src && python -P <this file>   (uses vLLM's test helpers for groups and requests)
"""
import sys
from unittest.mock import MagicMock

import torch

sys.path.append(".")  # tests/ only; vllm itself is the installed 0.35.0
from tests.v1.core.utils import new_kv_cache_group  # noqa: E402
from vllm.config import CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig  # noqa: E402
from vllm.config.kv_transfer import KVTransferConfig  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core import kv_cache_utils as KU  # noqa: E402
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import MambaManager  # noqa: E402
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor, MambaSpec  # noqa: E402
from vllm.v1.kv_offload.base import LookupResult, OffloadingManager, OffloadingSpec, RequestOffloadingContext  # noqa: E402
from vllm.v1.kv_offload.factory import OffloadingSpecFactory  # noqa: E402
from vllm.v1.request import Request  # noqa: E402
from vllm.v1.structured_output import StructuredOutputManager  # noqa: E402

BS = 16
KU.init_none_hash(sha256)


class Spec(OffloadingSpec):
    def get_manager(self, kv_cache_layout=None):
        m = MagicMock(spec=OffloadingManager)
        m.lookup.return_value = LookupResult.HIT  # every chunk is in the CPU tier
        m.get_stats.return_value = None
        m.config_info.return_value = [{}]
        m.on_new_request.return_value = RequestOffloadingContext()
        return m

    def get_worker(self, kv_caches):
        raise NotImplementedError


OffloadingSpecFactory.register_spec("ReproSpec", __name__, "Spec")


def attempt(blocks, prompt_tokens, sync_bytes, mamba=True):
    mc = ModelConfig(model="facebook/opt-125m", dtype="float16", seed=0, skip_tokenizer_init=True, max_model_len=2048)
    sc = SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=512, max_model_len=2048, is_encoder_decoder=False,
                         enable_chunked_prefill=True, async_scheduling=False, policy="fcfs")
    cc = CacheConfig(block_size=BS, gpu_memory_utilization=0.9, cache_dtype="auto", enable_prefix_caching=True,
                     mamba_block_size=BS if mamba else None)
    vc = VllmConfig(scheduler_config=sc, model_config=mc, cache_config=cc, parallel_config=ParallelConfig(),
                    kv_transfer_config=KVTransferConfig(kv_connector="OffloadingConnector", kv_role="kv_both",
                        kv_connector_extra_config={"spec_name": "ReproSpec", "sync_load_budget_bytes": sync_bytes}))
    groups = [new_kv_cache_group(["layer"], AttentionSpec(block_size=BS, num_kv_heads=1, head_size=1,
                                                          dtype=torch.float32))]
    if mamba:
        groups.append(new_kv_cache_group(["mamba"], MambaManager.layer_config(
            MambaSpec(block_size=BS, shapes=((1, 1),), dtypes=(torch.float32,)), enable_prefix_caching=True,
            num_speculative_blocks=0, num_prefill_checkpoint_blocks=0, prefill_checkpoint_alignment=None)))
    kc = KVCacheConfig(num_blocks=blocks, kv_cache_groups=groups, prefix_cache_retention_interval=0,
                       kv_cache_tensors=[KVCacheTensor(size=blocks * 1024, layers=["layer"], layer_stride=0,
                                                       block_stride=1024, offset=0)])
    cc.num_gpu_blocks = blocks
    bs, hbs = BS, BS
    if mamba:
        bs, hbs = KU.resolve_kv_cache_block_sizes(kc, vc)
        kc.hash_block_size, kc.cache_hit_alignment_tokens = hbs, KU.resolve_cache_hit_alignment_tokens(kc, vc, bs, hbs)
    s = Scheduler(vllm_config=vc, kv_cache_config=kc, block_size=bs, hash_block_size=hbs, collect_stats=False,
                  structured_output_manager=StructuredOutputManager(vc))
    sp = SamplingParams(ignore_eos=True, max_tokens=4)
    sp.update_from_generation_config({}, 50256)
    s.add_request(Request(request_id="r", prompt_token_ids=list(range(prompt_tokens)), sampling_params=sp,
                          pooling_params=None, block_hasher=KU.get_request_block_hasher(hbs, sha256)))
    free = s.kv_cache_manager.block_pool.get_num_free_blocks()
    try:
        out = s.schedule()
    except ValueError as e:
        return f"free {free}: RAISED {e}"
    return f"free {free}: scheduled={list(out.num_scheduled_tokens)} sync={out.has_sync_kv_loads}"


if __name__ == "__main__":
    print("prompt 68 tokens, block 16; a hit of 64 tokens")
    for blocks in (6, 7, 8, 9, 10):
        print(f" hybrid, pool {blocks}, sync:  ", attempt(blocks, 68, 1 << 30))
        print(f" hybrid, pool {blocks}, async: ", attempt(blocks, 68, 0))
        print(f" attention only, pool {blocks}, sync:", attempt(blocks, 68, 1 << 30, mamba=False))
