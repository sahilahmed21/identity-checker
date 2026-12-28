"""P4 for OffloadingConnector 0.35.0, including its synchronous loads.

vLLM's own code runs on both sides: `OffloadingConnectorScheduler` with `CPUOffloadingManager` (LRU) in the
scheduler; `OffloadingConnectorWorker`, `CPUOffloadingWorker` and `SingleDirectionOffloadingHandler.
transfer_async` / `get_finished` / `wait` in the worker, on the fake streams of `offload.py`. So the
happens-before edges are that code's `wait_stream`, `wait_event`, `record`, `query` and `synchronize`.
Stubbed: the device pointer arithmetic and the memcpy, which become one shadow-block transfer.

Worker call order (checked against vLLM by tests/test_order.py): zeroing, CoW and the Mamba pre-copy, then
from `ActiveKVConnector` (v1/worker/gpu/kv_connector.py:160-322): handle_preemptions,
bind, sync loads, forward, async loads, prepare_store_kv, get_finished, worker metadata.
shortcut: completions ride the step's own output; the connector's mid-step polling is not run, which only
delays a report.
"""
from collections import deque
from contextlib import nullcontext
from math import inf
from types import SimpleNamespace

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.offloading import worker as CW
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import SchedulerOffloadConfig
from vllm.v1.kv_offload import base as KB
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.factory import OffloadingSpecFactory

from . import offload
from .adapters import vllm035

if vllm035.MAIN:  # the handler moved, and copies now go through a CopyEngine
    from vllm.v1.kv_offload.cpu import worker as GW
    from vllm.v1.kv_offload.cpu.engines import torch as TE
else:
    from vllm.v1.kv_offload.cpu import gpu_worker as GW

CONNECTOR = "OffloadingConnector"
SPEC = "IdcheckShadowSpec"


class Spec(KB.OffloadingSpec):
    """Selected by `spec_name`: the real CPU manager; the worker side is assembled in `Offloading`."""

    # main validates the extra config keys
    extra_config_keys = getattr(KB.OffloadingSpec, "extra_config_keys", frozenset()) | {"idcheck_chunks"}

    def get_manager(self, kv_cache_layout=None):
        return CPUOffloadingManager(self.extra_config["idcheck_chunks"], "lru")

    def get_worker(self, kv_caches):
        raise NotImplementedError


OffloadingSpecFactory.register_spec(SPEC, __name__, "Spec")

# fix:72696, PR #72696 as merged: a Mamba model loads CPU hits asynchronously, whatever the budget.
_from_spec = SchedulerOffloadConfig.from_spec.__func__


def from_spec(cls, spec, vllm_config, kv_cache_config):
    config = _from_spec(cls, spec, vllm_config, kv_cache_config)
    if "fix:72696" in vllm035._variant and kv_cache_config.has_mamba_layers:
        config = config._replace(sync_load_budget_bytes=0)
    if "revert:72696" in vllm035._variant and kv_cache_config.has_mamba_layers:  # main already has the fix
        config = config._replace(sync_load_budget_bytes=int(spec.extra_config.get("sync_load_budget_bytes", 0)))
    return config


SchedulerOffloadConfig.from_spec = classmethod(from_spec)


class _Stream:
    """One `torch.cuda.Stream`: its own FIFO queue in the timeline."""

    def __init__(self, name):
        self.name = name

    def wait_stream(self, other):
        # revert:31341 (#31210): a store does not wait for the compute stream
        if "revert:31341" in vllm035._variant and self.name.startswith("store"):
            return
        last = offload._current.timeline.last.get(other.name)
        if last is not None:
            offload._current.timeline.waits[self.name].append(last)

    def wait_event(self, event):
        if event.op is not None:
            offload._current.timeline.waits[self.name].append(event.op)


class _Event(offload._Event):
    def __init__(self, enable_timing=False):
        pass

    def elapsed_time(self, other):
        return 0.0


class _Platform:
    """`current_platform` as the transfer code uses it."""

    def __init__(self):
        self.entered, self.kind = None, "store"

    def Stream(self):
        run = offload._current
        run.streams += 1
        name = f"{self.kind}{run.streams}"
        run.timeline.add_stream(name)
        return _Stream(name)

    def current_stream(self):
        return _Stream("compute")

    def stream(self, stream):
        self.entered = stream
        return nullcontext()


_platform = _Platform()
if vllm035.MAIN:  # the real TorchCopyEngine/TorchCopyStream on fake streams and events
    TE.torch = SimpleNamespace(Event=_Event, int64=torch.int64, empty=torch.empty, dtype=torch.dtype,
                               accelerator=SimpleNamespace(current_stream=lambda: _Stream("compute")))
else:
    GW.current_platform = _platform
    GW.torch = SimpleNamespace(Event=_Event)
    GW._new_descriptor_buffers = lambda n: (torch.zeros(1), torch.zeros(1), torch.zeros(1))
# Device pointers are only an address computation; keep the block ids instead.
GW.iter_pointer_groups = lambda ptrs, blocks_per_chunk: [SimpleNamespace(
    n_chunks=len(ptrs.blocks), group_idx=0, dev_ptr_offset=0, group_size=0, skip=0)]
CW.resolve_device_pointers = lambda spec, kv_caches: SimpleNamespace(
    blocks=[int(b) for b in spec.block_ids], group_block_counts=[])


def _handler(kind, to_cpu, run):
    h = GW.SingleDirectionOffloadingHandler.__new__(GW.SingleDirectionOffloadingHandler)
    h.blocks_per_chunk, h._transfers, h._stream_pool, h._buffer_pool = 1, deque(), [], []
    h._estimate_max_copy_ops = lambda counts: 1
    if vllm035.MAIN:
        h.device_to_cpu, h._job_transfers, h._fatal, h._quarantined = to_cpu, {}, None, []
        h._engine = TE.TorchCopyEngine(TE.TorchEngineConfig(
            device_module=_platform, copy_fn=lambda *a, **k: run.launch_transfer(), enable_timing=False),
            device_to_cpu=to_cpu)
        h._fill_ops = lambda *a: (1, 0)
    else:
        h.gpu_to_cpu, h._transfer_events, h._event_pool = to_cpu, {}, []
        h._fill_group_ops = lambda group_idx, **kw: (1, 0)
        h._swap_blocks_batch = lambda *a, **k: run.launch_transfer()
    real = h.transfer_async

    def transfer_async(job_id, ptrs, cpu_spec):
        _platform.kind, run.job = kind, (job_id, ptrs.blocks, [int(c) for c in cpu_spec.block_ids], to_cpu)
        return real(job_id, ptrs, cpu_spec)

    h.transfer_async = transfer_async
    return h


class Offloading(offload.Offload):
    """One run's OffloadingConnector worker, host shadow and device timeline."""

    def __init__(self, scheduler, oracle, cfg):
        super().__init__(scheduler, oracle, cfg)
        oracle.flush_fenced = True  # the scheduler may hand out a stored-from block; the flush is the edge
        self.streams, self.job = 0, None
        self.scheduler = scheduler.connector.connector_scheduler
        self.stores = {}  # job -> (oracle job, gpu blocks, host chunks, keys), from the step that created it
        self.host_of = {}  # offload key -> host chunk of its latest store
        inner = self.inner = GW.CPUOffloadingWorker.__new__(GW.CPUOffloadingWorker)
        inner._store_handler = _handler("store", True, self)
        inner._load_handler = _handler("load", False, self)
        inner._expedited_load_handler = _handler("load", False, self)
        w = self.worker = CW.OffloadingConnectorWorker.__new__(CW.OffloadingConnectorWorker)
        w.worker, w._kv_caches, w._is_store_writer, w._report_ready = inner, None, True, False
        w._load_jobs, w._unsubmitted_store_jobs, w._failed_recving = {}, [], set()
        w._connector_worker_meta = OffloadingWorkerMetadata()
        if vllm035.MAIN:
            w.spec = SimpleNamespace(store_triggers=(KB.StoreTrigger.ON_COMPUTE,))
            w._load_error_block_ids, w._rejected_loads = set(), set()
            w._block_error_recovery = CW._supports_block_error_recovery(scheduler._idcheck_config[1])
        manager = self.scheduler.manager
        complete = manager.complete_store

        def complete_store(keys, *a, **kw):
            removed = complete(keys, *a, **kw)
            if removed:  # main: keys dropped instead of made loadable
                keys = [k for k in keys if k not in set(removed)]
            if kw.get("success", True):
                for key in keys:
                    host = self.host_of[key]
                    mamba = vllm035._mamba and KB.get_offload_group_idx(key) == vllm035.MAMBA_GROUP
                    oracle.publish_host(host, bytes(KB.get_offload_block_hash(key)), self.cpu.get(host), mamba)
            return removed

        manager.complete_store = complete_store

    # --- the `ActiveKVConnector` calls -----------------------------------------------------
    def handle_preemptions(self, metadata):
        if not isinstance(metadata, OffloadingConnectorMetadata):
            raise vllm035.Unmodeled(f"connector_metadata:{type(metadata).__name__}")
        extra = set(vars(metadata)) - {"load_jobs", "store_jobs", "jobs_to_flush", "offloading_enabled"}
        if extra:
            raise vllm035.Unmodeled(f"offload_field:{sorted(extra)[0]}")
        for job_id, job in metadata.store_jobs.items():
            self._promise(job_id, job)
        self.metadata, self.loads_started = metadata, False
        self.yield_to_device()
        self._flush(metadata)

    def pre_forward(self, metadata, sync_loads=False):
        if not self.early_preemptions:
            self.handle_preemptions(metadata)
        if sync_loads:
            self._start_transfers()

    def post_forward(self, finished_req_ids):
        w = self.worker
        if not self.loads_started:
            self._start_transfers()
        self.yield_to_device()
        w.prepare_store_kv(self.metadata)  # `wait_for_save`: stores are submitted by the next step
        if "revert:31341" in vllm035._variant:  # ... or, before PR #31341, right away
            for job in w._unsubmitted_store_jobs:
                w._submit_store(job)
            w._unsubmitted_store_jobs.clear()
        _, recving = w.get_finished(finished_req_ids)
        return recving, w.build_connector_worker_meta()

    def _flush(self, metadata):
        flush = "make_compute_wait" if vllm035.MAIN else "wait"  # how this vLLM orders reuse after a store
        if "inject:noflush" in vllm035._variant:
            setattr(self.inner, flush, lambda job_ids: None)  # submit, but do not wait
        self.worker.handle_preemptions(metadata)
        self.inner.__dict__.pop(flush, None)

    def _start_transfers(self):
        self.loads_started = True
        if "inject:earlysync" in vllm035._variant:
            self.inner.wait = lambda job_ids: None  # the forward runs although the sync load has not
        self.worker.start_kv_transfers(self.metadata)
        self.inner.__dict__.pop("wait", None)

    # --- transfers -------------------------------------------------------------------------
    def _promise(self, job_id, job):
        """A store job exists from the step that schedules it: its source must keep this content."""
        keys = self.scheduler._job_statuses[job_id].keys
        units = [int(b) for b in job.src_spec.block_ids]
        hosts = [int(c) for c in job.dst_spec.block_ids]
        if not len(keys) == len(units) == len(hosts):
            raise vllm035.Unmodeled("offload_store_shape")
        for key, host in zip(keys, hosts):
            self.oracle.host_reused(host)
            self.host_of[key] = host
        self.stores[job_id] = (self.oracle.begin_store(units, inf), units, hosts, keys)

    def launch_transfer(self):
        """The memcpy of one job, on the stream the handler entered."""
        job_id, units, hosts, to_cpu = self.job
        stream, oracle = _platform.entered.name, self.oracle
        if to_cpu:
            job, units, hosts, keys = self.stores.pop(job_id)
            oracle.arm_store(job, units, max((op.seq for op in self.timeline.waits[stream]
                                              if op.stream == "compute"), default=0))
            sources = [(u, bytes(KB.get_offload_block_hash(k)),
                        vllm035._mamba and KB.get_offload_group_idx(k) == vllm035.MAMBA_GROUP)
                       for u, k in zip(units, keys)]

            def store(op):
                for (unit, key, mamba), host in zip(sources, hosts):
                    self.cpu[host] = oracle.store_read(job, unit, key, mamba)
                oracle.end_store(job, units)

            self.timeline.launch(stream, store)
            return
        refs = [oracle.ref(u) for u in units]
        oracle.begin_load(units, hosts)
        launched = self.timeline.seq
        rid = self.metadata.load_jobs[job_id].req_id
        upto = self.s.requests[rid].num_computed_tokens if rid in self.s.requests else 0

        def load(op):
            for host, ref in zip(hosts, refs):
                readers = [o for o, used in self.computes if not o.done and o.seq <= launched and ref[0] in used]
                oracle.load_write(ref, self.cpu.get(host) or [None] * oracle.bs, bool(readers))
            oracle.end_load(units, hosts)
            if not self.metadata.load_jobs.get(job_id) or not self.metadata.load_jobs[job_id].sync:
                oracle.settle(rid, max(upto, oracle.computed.get(rid, 0)))

        self.timeline.launch(stream, load)
