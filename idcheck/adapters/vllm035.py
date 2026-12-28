"""vLLM adapter: real Scheduler/AsyncScheduler on CPU, SchedulerOutput -> step events.

Two targets, chosen by the installed vLLM (`MAIN`): 0.35.0, and main at commit 31f9bd03 (Stage 7).

Fails closed: a SchedulerOutput field this file does not model ends the run as `unmodeled(<field>)`.
"""
import dataclasses
import logging
import os
import sys
from dataclasses import dataclass

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")

import torch
import vllm
from vllm.config import CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils as KU
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor, MambaSpec
from vllm.config.kv_transfer import KVTransferConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker import mamba_utils as MU

from .. import keyfn  # noqa: F401  must capture the key function before any patch below

MAIN = not vllm.__version__.startswith("0.35.")
if not MAIN:
    from vllm.model_executor.layers.mamba.checkpoint import compute_mamba_prefill_checkpoints
# vLLM's own test helper comes from the source tree of the installed version.
sys.path.append(os.path.expanduser("~/idc/vllm-31f9" if MAIN else "~/idc/vllm-src"))
from tests.v1.core.utils import new_kv_cache_group  # vLLM's own test helper

VERSION = "vllm-main-31f9-1" if MAIN else "vllm035-1"
ENGINE = f"vllm-{vllm.__version__}" if MAIN else "vllm-0.35.0"
EOS = 50256
VARIANTS = ("stock", "fix:73405", "inject:keycollide", "revert:70068",
            "inject:slotmap",  # worker-side, so only the faithful tier runs the code it breaks
            "inject:fence",  # offload: no pin on a store's source blocks until the store completes
            "revert:46278",  # offload: stores don't wait for compute (#45704)
            "inject:swa-free",  # the sliding window frees blocks one token early (boundary off by one)
            "inject:noflush",  # OffloadingConnector: a flush does not wait, so blocks are reused under a store
            "inject:earlysync",  # OffloadingConnector: a sync load is not waited for
            "fix:72696",  # OffloadingConnector: no sync loads on Mamba models (#70632). Comma-separated to combine
            # main only, each undoing a merged fix. fix:73405 and fix:72696 are no-ops there.
            "revert:73405",  # preemption keeps hashes of blocks that were never computed
            "revert:72696",  # sync loads on Mamba models again
            "revert:59409",  # handle_preemptions after the request updates and the Mamba pre-copy
            "revert:31341")  # stores do not wait for compute and are submitted right away (#31210)
_NOT_ON_MAIN = frozenset({"revert:70068"})  # the code it patches was rewritten
_ONLY_ON_MAIN = frozenset({"revert:73405", "revert:72696", "revert:59409", "revert:31341"})
MAMBA_GROUP = 1

KU.init_none_hash(sha256)
# The offload connector warns once per construction and on stale host pins: noise in a campaign.
for _name in ("vllm.distributed.kv_transfer.kv_connector.v1.base", "vllm.v1.simple_kv_offload.manager",
              "vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector"):
    logging.getLogger(_name).setLevel(logging.ERROR)

# --- hooks ---------------------------------------------------------------------------
# Patched once; they act on whatever run is current.
_variant = frozenset()
_oracle = None
_producer = None  # (request id, call site) while a publish call is running
_moving = False
_offload = None  # the run's offload.Offload; also the host pool is `_host_pool`
_mamba = False  # does the run's model have a Mamba group (always group MAMBA_GROUP)?
_host_pool = None


def _publisher_site():
    f = sys._getframe(2)
    while f.f_back and not f.f_code.co_filename.endswith(("kv_cache_manager.py", "scheduler.py")):
        f = f.f_back
    return f"{f.f_code.co_name}:{f.f_lineno}"


_orig_get_new = BlockPool.get_new_blocks


def _get_new_blocks(self, n):
    blocks = _orig_get_new(self, n)
    if _oracle and self is _host_pool:
        for b in blocks:
            _oracle.host_reused(b.block_id)
    elif _oracle:
        for b in blocks:
            _oracle.allocate(b.block_id)
    return blocks


def _announced(orig):
    """Marks a publish call, so hashes it inserts are claimed for `request`. Others stay unannounced."""
    def publish(self, request, *a, **k):
        global _producer
        _producer = (request.request_id, _publisher_site())
        try:
            return orig(self, request, *a, **k)
        finally:
            _producer = None
    return publish


_orig_insert = BlockPool._insert_block_hash


def _insert_block_hash(self, block_hash, block, num_tokens):
    new = not (block.block_hash == block_hash
               or self.cached_block_hash_to_block.contain(block_hash, block.block_id))
    _orig_insert(self, block_hash, block, num_tokens)
    if self is _host_pool:
        if _oracle and new:
            _oracle.publish_host(block.block_id, bytes(KU.get_block_hash(block_hash)),
                                 _offload.cpu.get(block.block_id), _mamba and KU.get_group_id(block_hash) == MAMBA_GROUP)
        return
    if _oracle and _producer and new:
        kind = "mamba_state" if _mamba and KU.get_group_id(block_hash) == MAMBA_GROUP else "prefix_block"
        _oracle.publish(block.block_id, bytes(KU.get_block_hash(block_hash)), num_tokens,
                        _producer[0], _producer[1], kind)


_orig_remove = BlockPool._remove_cached_block_hashes


def _remove_cached_block_hashes(self, block):
    removed = _orig_remove(self, block)
    if _oracle and not _moving and self is not _host_pool:
        for h in removed:
            _oracle.retract_at(block.block_id, bytes(KU.get_block_hash(h)))
    return removed


_orig_move = BlockPool.move_block_hashes


def _move_block_hashes(self, src, dst):
    global _moving
    _moving = True
    try:
        _orig_move(self, src, dst)
    finally:
        _moving = False
    if _oracle and self is not _host_pool:
        _oracle.move(src.block_id, dst.block_id)


_orig_resume_idx = MambaManager._decode_resume_block_idx


def _decode_resume_block_idx(self, request_id, processed_tokens, num_prompt_tokens):
    if "revert:70068" not in _variant:
        return _orig_resume_idx(self, request_id, processed_tokens, num_prompt_tokens)
    # The condition before PR #70068, verbatim.
    idx = processed_tokens // self.block_size - 1
    if idx < num_prompt_tokens // self.block_size:
        return None
    checkpoint = self._checkpoints.get(request_id)
    if (
        checkpoint is not None
        and checkpoint[1] == idx
        and checkpoint[0] != (idx + 1) * self.block_size
    ):
        return None
    return idx


_orig_skipped = SlidingWindowManager.get_num_skipped_tokens


def _get_num_skipped_tokens(self, num_computed_tokens):
    skipped = _orig_skipped(self, num_computed_tokens)
    # inject:swa-free: retain window-2 tokens instead of window-1.
    return skipped + 1 if "inject:swa-free" in _variant and skipped else skipped


_orig_preempt = Scheduler._preempt_request


def _preempt_request(self, request, *a, **k):
    if "fix:73405" in _variant and not MAIN:
        # Equivalent of upstream PR #73405: drop hashes for blocks past what was computed.
        for m in self.kv_cache_manager.coordinator.single_type_managers:
            ids = {b.block_id for b in m.req_to_blocks.get(request.request_id, ())
                   if b.block_hash is not None
                   and (b.block_hash_num_tokens or 0) > request.num_computed_tokens}
            m.block_pool.evict_blocks(ids)
    result = _orig_preempt(self, request, *a, **k)
    # Cancelled afterwards: states cached while freeing cover executed positions and are Ready at once.
    if _oracle:
        self._idcheck_cancelled.extend(_oracle.cancel(request.request_id))
    return result


_orig_evict_uncomputed = KVCacheCoordinator.evict_uncomputed_blocks if MAIN else None


def _evict_uncomputed_blocks(self, request_id, num_computed_tokens):
    if "revert:73405" not in _variant:
        _orig_evict_uncomputed(self, request_id, num_computed_tokens)


_orig_hbt = KU.hash_block_tokens


def _hash_block_tokens(fn, parent, toks, extra=None):
    # inject:keycollide: a block hash that ignores its parent (provenance-blind reuse).
    return _orig_hbt(fn, None if "inject:keycollide" in _variant else parent, toks, extra)


class _Unpinned:
    """inject:fence: the GPU pool as the offload manager sees it, without the store's reference."""

    def __init__(self, pool):
        self.pool, self.storing = pool, False

    def __getattr__(self, name):
        return getattr(self.pool, name)

    # main pins through the KV cache manager, by block id
    def touch_block_ids(self, ids):
        if not self.storing:
            self.pool.touch_block_ids(ids)

    def free_block_ids(self, ids):
        if not self.storing:
            self.pool.free_block_ids(ids)

    def touch(self, blocks):
        if not self.storing:
            self.pool.touch(blocks)

    def free_blocks(self, blocks, **kw):
        if not self.storing:
            self.pool.free_blocks(blocks, **kw)


def _drop_store_fence(manager):
    pool_attr = "_kv_cache_manager" if MAIN else "_gpu_block_pool"
    proxy = _Unpinned(getattr(manager, pool_attr))
    setattr(manager, pool_attr, proxy)

    def storing(method):
        def wrapped(*a, **k):
            proxy.storing = True
            try:
                return method(*a, **k)
            finally:
                proxy.storing = False
        return wrapped

    for name in ("prepare_store_specs", "_queue_finished_eager_store", "_process_store_event",
                 *(("_release_transfer_refs",) if MAIN else ())):
        setattr(manager, name, storing(getattr(manager, name)))
    complete = manager._process_store_completion

    def complete_survivors(gpu_ids, cpu_ids, meta=None):
        # Without the pin a source can have lost its hash, which vLLM asserts on. Drop those pairs so the
        # run goes on and shows what the missing edge does.
        hashed = ((lambda b: proxy.pool.get_block_hash_info(b).block_hash) if MAIN
                  else (lambda b: proxy.pool.blocks[b].block_hash))
        kept = [i for i, b in enumerate(gpu_ids) if hashed(b) is not None]
        manager.cpu_block_pool.free_blocks([manager.cpu_block_pool.blocks[b]
                                            for i, b in enumerate(cpu_ids) if i not in kept])
        complete([gpu_ids[i] for i in kept], [cpu_ids[i] for i in kept], meta and [meta[i] for i in kept])

    manager._process_store_completion = complete_survivors


BlockPool.get_new_blocks = _get_new_blocks
BlockPool.cache_full_blocks = _announced(BlockPool.cache_full_blocks)
BlockPool.cache_partial_block = _announced(BlockPool.cache_partial_block)
BlockPool._insert_block_hash = _insert_block_hash
BlockPool._remove_cached_block_hashes = _remove_cached_block_hashes
BlockPool.move_block_hashes = _move_block_hashes
if MAIN:
    KVCacheCoordinator.evict_uncomputed_blocks = _evict_uncomputed_blocks
else:
    MambaManager._decode_resume_block_idx = _decode_resume_block_idx
SlidingWindowManager.get_num_skipped_tokens = _get_num_skipped_tokens
Scheduler._preempt_request = _preempt_request
KU.hash_block_tokens = _hash_block_tokens

# --- construction --------------------------------------------------------------------
_model_config = None


def build(profile, variant, oracle):
    global _model_config, _variant, _oracle, _offload, _host_pool, _mamba
    flags = frozenset(variant.split(","))
    if not flags <= set(VARIANTS):
        raise ValueError(f"unknown variant {variant!r}")
    if flags & (_NOT_ON_MAIN if MAIN else _ONLY_ON_MAIN):
        raise ValueError(f"variant {variant!r} does not apply to {ENGINE}")
    _variant, _oracle, _offload, _host_pool = flags, None, None, None
    off = profile.get("offload")
    connector = off.get("connector", "SimpleCPUOffloadConnector") if off else None
    if connector not in (None, "SimpleCPUOffloadConnector", "OffloadingConnector"):
        raise Unmodeled(f"connector:{connector}")
    bs, mamba = profile["block_size"], profile.get("mamba_block")
    mc = _model_config = _model_config or ModelConfig(  # built once: each one hits the HF cache
        model="facebook/opt-125m", dtype="float16", seed=0, skip_tokenizer_init=True, max_model_len=2048)
    sc = SchedulerConfig(max_num_seqs=profile["max_num_seqs"],
                         max_num_batched_tokens=profile["max_batched_tokens"], max_model_len=2048,
                         long_prefill_token_threshold=profile["long_prefill_threshold"],
                         enable_chunked_prefill=True, is_encoder_decoder=False,
                         policy=profile["policy"], watermark=0.0, async_scheduling=profile["async"])
    cc = CacheConfig(block_size=bs, gpu_memory_utilization=0.9, cache_dtype="auto",
                     enable_prefix_caching=True, mamba_block_size=mamba)
    if connector == "OffloadingConnector":
        from .. import offloading  # registers the spec, and its worker stubs
        extra = dict(spec_name=offloading.SPEC, idcheck_chunks=off["cpu_blocks"],
                     sync_load_budget_bytes=off.get("sync_bytes", 0))
    else:
        extra = off and dict(cpu_bytes_to_use=off["cpu_blocks"] * 1024, num_cpu_blocks=off["cpu_blocks"])
    transfer = off and KVTransferConfig(kv_connector=connector, kv_role="kv_both", kv_connector_extra_config=extra)
    vc = VllmConfig(scheduler_config=sc, model_config=mc, cache_config=cc,
                    parallel_config=ParallelConfig(), kv_transfer_config=transfer or None)
    window, full = profile.get("sliding_window"), profile.get("full", True)
    if window and full and mamba:
        raise Unmodeled("kv_cache_groups:full+sliding_window+mamba")
    attention = lambda: AttentionSpec(block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.float32)
    groups = []
    if full or not window:
        groups.append(new_kv_cache_group(["layer"], attention()))
    if window:
        groups.append(new_kv_cache_group(["swa"], SlidingWindowManager.layer_config(
            attention(), sliding_window=window)))
    _mamba = bool(mamba)
    if mamba:
        ckpt = profile["ckpt_blocks"]
        groups.append(new_kv_cache_group(["mamba"], MambaManager.layer_config(
            MambaSpec(block_size=mamba, shapes=((1, 1),), dtypes=(torch.float32,)),
            enable_prefix_caching=True, num_speculative_blocks=0, num_prefill_checkpoint_blocks=ckpt,
            prefill_checkpoint_alignment=bs if ckpt else None)))
    # The retention interval is the engine's default (0); KVCacheConfig alone would default to dense.
    # The offload manager sizes its host pool from the GPU tensor; 1024 bytes per block, never allocated.
    tensors = [KVCacheTensor(size=profile["blocks"] * 1024, layers=["layer"], layer_stride=0,
                             block_stride=1024, offset=0)] if off else []
    kc = KVCacheConfig(num_blocks=profile["blocks"], kv_cache_tensors=tensors, kv_cache_groups=groups,
                       prefix_cache_retention_interval=cc.prefix_cache_retention_interval)
    if MAIN:  # on main the planner sets these (`kv_cache_planning.py`); 0.35.0 derived zeroing itself
        from vllm.v1.kv_cache_interface import KVCacheStage
        kc.global_kv_cache_groups = tuple(groups)
        kc.pipeline_stages = (KVCacheStage(bytes_per_block=1024, layers=frozenset(
            n for g in groups for n in g.layer_names)),)
        kc.needs_kv_cache_zeroing = bool(mamba)  # no mixed-precision KV here
    cc.num_gpu_blocks = profile["blocks"]
    sched_bs, hash_bs, hit_align = bs, bs, bs
    if mamba:  # resolved the way EngineCore does it
        sched_bs, hash_bs = KU.resolve_kv_cache_block_sizes(kc, vc)
        hit_align = KU.resolve_cache_hit_alignment_tokens(kc, vc, sched_bs, hash_bs)
        kc.hash_block_size, kc.cache_hit_alignment_tokens = hash_bs, hit_align
    cls = Scheduler
    if profile["async"]:
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler as cls
    s = cls(vllm_config=vc, kv_cache_config=kc, block_size=sched_bs, hash_block_size=hash_bs,
            collect_stats=False, structured_output_manager=StructuredOutputManager(vc))
    s._idcheck_hit_align = hit_align
    s._idcheck_config = vc, kc
    s._idcheck_cancelled = []
    if connector == "SimpleCPUOffloadConnector":
        manager = s.connector.scheduler_manager
        _host_pool = manager.cpu_block_pool
        if "inject:fence" in flags:
            _drop_store_fence(manager)
    elif off:
        pass
    elif s.connector is not None:
        raise Unmodeled(f"connector:{type(s.connector).__name__}")
    _oracle = oracle
    return s


def make_request(rid, prompt, priority, max_tokens, arrival, block_size):
    sp = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
    sp.update_from_generation_config({}, EOS)
    return Request(request_id=rid, prompt_token_ids=list(prompt), sampling_params=sp,
                   pooling_params=None, priority=priority, arrival_time=float(arrival),
                   block_hasher=KU.get_request_block_hasher(block_size, sha256))


def runner_output(sampled):
    ids = list(sampled)
    return ModelRunnerOutput(req_ids=ids, sampled_token_ids=[sampled[i] for i in ids],
                             logprobs=None, prompt_logprobs_dict={}, pooler_output=[])


# --- SchedulerOutput -> events -------------------------------------------------------
# Consumed by the planner, or scheduler-side statistics/hints that touch no saved state.
_MODELED = {"scheduled_new_reqs", "scheduled_cached_reqs", "num_scheduled_tokens",
            "total_num_scheduled_tokens", "finished_req_ids", "preempted_req_ids",
            "new_block_ids_to_zero", "kv_cache_block_copies", "iteration_details", "skip_drafts"}
if MAIN:  # where internal prefill checkpoints go; both tiers execute it
    _MODELED = _MODELED | {"mamba_prefill_checkpoints"}
_NEW_UNMODELED = ("mm_features", "lora_request", "prompt_embeds", "replay_start")


class Unmodeled(Exception):
    pass


_OFFLOAD_FIELDS = {"kv_connector_metadata", "has_pending_kv_transfers"}  # offload.py executes these


def check_modeled(out, offload=None):
    """Fail closed on any part of a SchedulerOutput that neither tier executes. `offload`: the profile's."""
    modeled = _MODELED | _OFFLOAD_FIELDS if offload else _MODELED
    if offload and offload.get("connector") == "OffloadingConnector":
        modeled |= {"has_sync_kv_loads"}
    for f in dataclasses.fields(out):
        if f.name not in modeled and getattr(out, f.name):
            raise Unmodeled(f.name)
    if out.scheduled_cached_reqs.new_token_ids:
        raise Unmodeled("new_token_ids")
    for new in out.scheduled_new_reqs:
        for name in _NEW_UNMODELED:
            if getattr(new, name):
                raise Unmodeled(name)


@dataclass
class MambaRow:
    src: tuple | None  # pre-copy source ref
    dst: tuple  # block holding the running state during this step
    ckpt: tuple | None  # block receiving the internal prefill checkpoint
    ckpt_end: int  # token count of the checkpoint state


@dataclass
class Plan:
    zero: list
    copies: list
    rows: list  # (rid, engine request, start, n, [attention block ref])
    mamba: dict  # rid -> MambaRow
    writes: dict = dataclasses.field(default_factory=dict)  # rid -> [(ref, off)] per position
    w: int | None = None  # sliding window in tokens
    full: bool = True  # with a window: is there a full-attention group too?
    window: dict = dataclasses.field(default_factory=dict)  # rid -> [ref] of the window group, if not rows'
    writes2: dict = dataclasses.field(default_factory=dict)  # `writes` for that group
    nulls: list = dataclasses.field(default_factory=list)  # (rid, unit) null blocks the step would touch


class Planner:
    """Rebuilds each request's block tables from SchedulerOutput alone, as a worker would."""

    def __init__(self, scheduler, oracle, profile, check_index=False):
        self.s, self.oracle, self.profile = scheduler, oracle, profile
        self.tables = {}  # rid -> per group [(unit, generation when received)]
        self.mamba_block = profile.get("mamba_block")
        self.column = {}  # rid -> block-table column of the running state, as MambaHybridModelState keeps it
        self.check_index = check_index
        self.index_checked = self.index_mismatch = 0
        self.w, self.full = profile.get("sliding_window"), profile.get("full", True)
        self.two = bool(self.w and self.full)  # full-attention and sliding-window groups
        self.groups = 2 if self.mamba_block or self.two else 1

    def live_from(self, group, start):
        """First block of attention group `group` that a step starting at `start` may read."""
        if not self.w or (self.two and group == 0):
            return 0
        return max(0, start - self.w + 1) // self.oracle.bs

    def plan(self, out) -> Plan:
        check_modeled(out, self.profile.get("offload"))
        cached = out.scheduled_cached_reqs
        for rid in (out.finished_req_ids or set()) | (out.preempted_req_ids or set()):
            self.tables.pop(rid, None)
            self.column.pop(rid, None)
        start = {}
        for new in out.scheduled_new_reqs:
            self.tables[new.req_id] = self._refs(new.block_ids)
            start[new.req_id] = new.num_computed_tokens
            if self.mamba_block:
                self.column[new.req_id] = (new.num_computed_tokens - 1) // self.mamba_block
        for rid, ids, computed in zip(cached.req_ids, cached.new_block_ids, cached.num_computed_tokens):
            if ids is not None:
                self.tables[rid] = [t + new for t, new in zip(self.tables[rid], self._refs(ids))]
            start[rid] = computed
        pool, bs = self.s.kv_cache_manager.block_pool.blocks, self.oracle.bs
        rows, mamba, before, window = [], {}, {}, {}
        nulls, self.mamba_nulls = [], []  # reported when the step executes, as the faithful tier does
        for rid, n in out.num_scheduled_tokens.items():
            refs = self.tables[rid][0]
            for g in range(1 + self.two):
                table = self.tables[rid][g]
                if len(table) * bs < start[rid] + n:
                    raise Unmodeled("block_table_too_short")
                # Below the sliding window a null block is legal: nothing reads it.
                for unit, _ in table[self.live_from(g, start[rid]):-(-(start[rid] + n) // bs)]:
                    if pool[unit].is_null:
                        nulls.append((rid, unit))
            if self.two:
                window[rid] = list(self.tables[rid][1])
            rows.append((rid, self.s.requests[rid], start[rid], n, list(refs)))
            if self.mamba_block:
                before[rid] = self.column[rid]
                mamba[rid] = self._mamba_row(rid, start[rid], n)
                if MAIN:
                    mamba[rid].ckpt, mamba[rid].ckpt_end = self._ckpt(out, rid, start[rid], n)
        if self.check_index and mamba:
            self._cross_check(rows, before)
        return Plan(list(out.new_block_ids_to_zero or ()),
                    [tuple(c) for c in out.kv_cache_block_copies or ()], rows, mamba,
                    w=self.w, full=self.full, window=window,
                    nulls=nulls + self.mamba_nulls)

    def _refs(self, block_ids):
        if len(block_ids) != self.groups:
            raise Unmodeled("kv_cache_groups")
        return [[self.oracle.ref(u) for u in ids or ()] for ids in block_ids]

    def _mamba_row(self, rid, start, n):
        """preprocess_state + the checkpoint placement of one row (align mode, no speculation)."""
        refs, size, end = self.tables[rid][MAMBA_GROUP], self.mamba_block, start + n
        old, new = self.column[rid], (end + size - 1) // size - 1
        self.column[rid] = new
        null = self.s.kv_cache_manager.block_pool.null_block.block_id
        src = old if old >= 0 and old != new else None
        for col in (src, new):
            if col is not None and (col >= len(refs) or refs[col][0] == null):
                self.mamba_nulls.append((rid, null))
                if col >= len(refs):
                    raise Unmodeled("mamba_block_table_too_short")
        source = None if src is None else refs[src]
        if MAIN:  # the scheduler places the checkpoint: `_ckpt`
            return MambaRow(source, refs[new], None, 0)
        offsets, cols = compute_mamba_prefill_checkpoints(
            [end], [n], hash_block_size=self.oracle.bs, mamba_block_size=size,
            checkpoint_alignment=self.oracle.bs if self.profile["ckpt_blocks"] else None,
            cache_hit_alignment_tokens=self.s._idcheck_hit_align, num_hash_lookahead_tokens=0)
        # The export kernel skips a row whose checkpoint column is the null block.
        ckpt = cols[0] >= 0 and cols[0] < len(refs) and refs[cols[0]][0] != null
        return MambaRow(source, refs[new], refs[cols[0]] if ckpt else None, start + offsets[0])

    def _ckpt(self, out, rid, start, n):
        """main: (block, token count of its state) of this row's detached prefill checkpoint, if any."""
        plan = out.mamba_prefill_checkpoints or {}
        if set(plan) - {MAMBA_GROUP}:
            raise Unmodeled("mamba_prefill_checkpoints:group")
        offset, unit = plan.get(MAMBA_GROUP, {}).get(rid, (0, 0))
        if not offset:
            return None, 0
        if not 0 < offset <= n:
            raise Unmodeled("mamba_prefill_checkpoints:offset")
        return self.oracle.ref(unit), start + offset

    def _cross_check(self, rows, before):
        """Debug assertion: vLLM's own pre-process and index kernels against `_mamba_row`."""
        num = len(rows)
        rids = [row[0] for row in rows]
        state = torch.tensor([before[r] for r in rids], dtype=torch.int32)
        computed = torch.tensor([row[2] for row in rows], dtype=torch.int32)
        loc = torch.tensor([0] + [row[3] for row in rows], dtype=torch.int32).cumsum(0, dtype=torch.int32)
        src_col = torch.full((num,), -9, dtype=torch.int32)
        src_off = torch.zeros(num, dtype=torch.int32)
        MU.preprocess_mamba_align_fused_kernel[(1,)](
            torch.arange(num, dtype=torch.int32), state, computed, loc, torch.ones(num, dtype=torch.int32),
            src_col, src_off, num, BLOCK_SIZE=256, MAMBA_BLOCK_SIZE=self.mamba_block)
        tables = [[u for u, _ in self.tables[r][MAMBA_GROUP]] for r in rids]
        width = max(len(t) for t in tables)
        table = torch.tensor([t + [0] * (width - len(t)) for t in tables], dtype=torch.int32)
        ptrs = torch.tensor([table.data_ptr()], dtype=torch.int64)
        ends = computed + loc[1:] - loc[:-1]
        got = torch.full((1, num, 1), -1, dtype=torch.int32)
        MU.get_aligned_state_indices_multi_group_kernel[(1,)](
            ptrs, ends, got, table.stride(0), ends.stride(0), got.stride(0), got.stride(1), got.stride(2), num,
            CACHE_BLOCK_SIZE=self.mamba_block, NUM_GROUPS=1, BLOCK_GROUPS=1, NUM_STATE_SLOTS=1,
            BLOCK_STATE_SLOTS=1, BLOCK_ROWS=32, num_warps=1)
        for i, rid in enumerate(rids):
            new = self.column[rid]
            self.index_checked += 1
            self.index_mismatch += (int(src_col[i]) != before[rid] or int(state[i]) != new
                                    or int(got[0, i, 0]) != tables[i][new])

    def address_mismatches(self, plan):
        """Debug assertion: our tables against the manager's own view. Never feeds the oracle."""
        bad = 0
        for rid, _, _, _, refs in plan.rows:
            theirs = self.s.kv_cache_manager.get_block_ids(rid)
            if self.w:  # the manager nulls what has left the window; compare the blocks still in it
                first = self.live_from(0, self.s.requests[rid].num_computed_tokens)
                bad += [u for u, _ in refs][first:] != list(theirs[0])[first:]
            else:
                bad += [u for u, _ in refs] != list(theirs[0])
            if rid in plan.mamba:  # the manager nulls states it no longer needs; only the live column is comparable
                col = self.column[rid]
                bad += self.tables[rid][MAMBA_GROUP][col][0] != theirs[MAMBA_GROUP][col]
        return bad

    def audit_claims(self):
        """Fail closed: every hash in the pool must have been announced by a hooked publish."""
        pool = self.s.kv_cache_manager.block_pool
        for blk in pool.blocks:
            if blk.block_hash is None or blk.is_null:
                continue
            for h in (blk.block_hash, *pool.cached_block_hashes_by_block.get(blk.block_id, ())):
                if not self.oracle.published(blk.block_id, bytes(KU.get_block_hash(h))):
                    raise Unmodeled("claim-path")

    def still_published(self, claim):
        pool = self.s.kv_cache_manager.block_pool
        blk = pool.blocks[claim.unit]
        hashes = (blk.block_hash, *pool.cached_block_hashes_by_block.get(claim.unit, ()))
        return claim.gen == self.oracle.gen.get(claim.unit, 0) and any(
            h is not None and bytes(KU.get_block_hash(h)) == claim.key for h in hashes)

    def take_cancelled(self):
        cancelled, self.s._idcheck_cancelled = self.s._idcheck_cancelled, []
        return cancelled
