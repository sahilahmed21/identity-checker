"""P4: CPU offload over a separate stream (architecture v2 §3.3), for SimpleCPUOffloadConnector 0.35.0.

vLLM's own `SimpleCPUOffloadWorker` and `DmaCopyBackend._copy_loop` run unchanged, on fake streams and
events. So the only happens-before edges are the ones that code creates: `wait_event`, `record`,
`query`, `synchronize`, plus FIFO order within a stream. A choice controller picks when queued device
work runs, among the orders those edges allow. Only the block bytes are moved by us, in Python, on the
shadow storage of whichever tier is running.
"""
import queue
import random
from collections import deque
from types import SimpleNamespace

import torch

from vllm.v1.simple_kv_offload import copy_backend as CB
from vllm.v1.simple_kv_offload import worker as OW
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

from .adapters import vllm035
from .oracle import Slot

CONNECTOR = "SimpleCPUOffloadConnector"
STREAMS = ("compute", "store", "load")
# Every field of the connector metadata is executed by the real worker code or by `Offload.copy`.
_METADATA = {"load_event", "load_gpu_blocks", "load_cpu_blocks", "load_event_to_reqs",
             "store_event", "store_gpu_blocks", "store_cpu_blocks", "need_flush"}


class Op:
    def __init__(self, stream, run, deps, seq):
        self.stream, self.run, self.deps, self.seq = stream, run, deps, seq
        self.done, self.result = False, None


class Timeline:
    """Queued device work. An op may run once its stream predecessor and its waited events have."""

    def __init__(self, controller):
        self.queues = {name: deque() for name in STREAMS}
        self.last = dict.fromkeys(STREAMS)
        self.waits = {name: [] for name in STREAMS}
        self.controller, self.seq = controller, 0

    def add_stream(self, name):
        self.queues[name], self.last[name], self.waits[name] = deque(), None, []

    def launch(self, stream, run):
        deps, self.waits[stream] = self.waits[stream], []
        self.seq += 1
        op = self.last[stream] = Op(stream, run, deps, self.seq)
        self.queues[stream].append(op)
        return op

    def enabled(self):
        return [q[0].stream for q in self.queues.values() if q and all(d.done for d in q[0].deps)]

    def step(self, stream):
        op = self.queues[stream].popleft()
        op.result = op.run(op)
        op.done = True

    def force(self, op):
        """The host blocks on `op`: everything it needs runs now."""
        while not op.done:
            head = self.queues[op.stream][0]
            for d in head.deps:
                self.force(d)
            self.step(op.stream)

    def drain(self):
        while enabled := self.enabled():
            self.step(enabled[0])


class Controller:
    """Which queued device work runs before the host's next action.

    random: each time, run a random enabled op with probability 1/2, else let the host go on.
    pct: random priorities over {host, compute, store, load}, lowered at d-1 random points; whatever
    outranks the host runs first (Burckhardt et al.'s PCT, on streams as threads).
    """

    def __init__(self, strategy, seed, depth=2, horizon=300):
        self.rng = random.Random(f"ctl-{seed}")
        self.strategy, self.points = strategy, 0
        self.priority = dict(zip(self.rng.sample(("host", *STREAMS), 4), (4, 3, 2, 1)))
        self.changes = set(self.rng.sample(range(horizon), depth - 1))
        if strategy not in ("random", "pct"):
            raise vllm035.Unmodeled(f"controller:{strategy}")

    def yield_to_device(self, timeline):
        self.points += 1
        if self.strategy == "random":
            while (enabled := timeline.enabled()) and self.rng.random() < 0.5:
                timeline.step(self.rng.choice(enabled))
            return
        if self.points in self.changes:
            top = max(self.priority, key=self.priority.get)
            self.priority[top] = min(self.priority.values()) - 1
        rank = lambda s: self.priority[s.rstrip("0123456789")]  # a stream per direction, or several
        while True:
            ready = [s for s in timeline.enabled() if rank(s) > self.priority["host"]]
            if not ready:
                return
            timeline.step(max(ready, key=rank))


# --- fake torch for the two offload modules ----------------------------------------------
_current = None  # the Offload whose run is executing


class _Stream:
    def __init__(self, name):
        self.name = name

    def wait_event(self, event):
        if event.op is not None:
            _current.timeline.waits[self.name].append(event.op)


class _Event:
    op = None

    def record(self, stream):
        self.op = _current.timeline.last[stream.name]

    def query(self):
        _current.controller.yield_to_device(_current.timeline)
        return self.op is None or self.op.done

    def synchronize(self):
        if self.op is not None:
            _current.timeline.force(self.op)


def _copy_blocks(src, dst, params):
    _current.copy(list(src), list(dst), params)


CB.copy_blocks = _copy_blocks
CB.current_platform = SimpleNamespace(set_device=lambda device: None)
CB.torch = SimpleNamespace(Event=_Event)
OW.torch = SimpleNamespace(Event=_Event, cuda=SimpleNamespace(current_stream=lambda: _Stream("compute")),
                           Tensor=torch.Tensor)

_orig_launch_copy = CB.DmaCopyBackend.launch_copy


def _launch_copy(self, *args, **kwargs):
    # The real backend hands the queue to a thread; run the same loop to the end of the queue here.
    _orig_launch_copy(self, *args, **kwargs)
    self._queue.put(None)
    CB.DmaCopyBackend._copy_loop(self._queue, None, _Stream("load"), _Stream("store"))


CB.DmaCopyBackend.launch_copy = _launch_copy


def _wait_for_save_46278(self):
    """revert:46278, `wait_for_save` without the compute-done event (#45704)."""
    metadata = self._connector_metadata
    if metadata is not None and metadata.store_gpu_blocks:
        self._backend.launch_copy(metadata.store_gpu_blocks, metadata.store_cpu_blocks, is_store=True,
                                  event_idx=metadata.store_event, events_list=self._store_events)


def _worker():
    w = OW.SimpleCPUOffloadWorker.__new__(OW.SimpleCPUOffloadWorker)  # the constructor needs CUDA
    w._connector_metadata, w._load_event_to_reqs, w._store_compute_done = None, {}, None
    w._load_events, w._store_events, w._load_hwm, w._store_hwm = [], [], -1, -1
    w._pending_load_event_indices, w._pending_store_event_indices = set(), set()
    w._completed_store_events = {}
    w.load_stream, w.store_stream = _Stream("load"), _Stream("store")
    w._backend = backend = CB.DmaCopyBackend()
    backend._queue = queue.SimpleQueue()
    backend._store_params, backend._load_params = "store", "load"
    return w


class Offload:
    """One run's offload worker, host pool shadow and device timeline."""

    def __init__(self, scheduler, oracle, cfg):
        global _current
        _current = vllm035._offload = self
        self.s, self.oracle, self.cfg = scheduler, oracle, cfg
        self.controller = Controller(cfg.get("ctl", "random"), cfg.get("ctl_seed", 0), cfg.get("depth", 2))
        self.timeline = Timeline(self.controller)
        oracle.queued = lambda: self.timeline.seq
        self.worker = _worker()
        if "revert:46278" in vllm035._variant:
            self.worker.wait_for_save = _wait_for_save_46278.__get__(self.worker)
        self.cpu = {}  # host block -> [value | None] per slot
        self.computes = []  # (op, units the step reads or writes)

    @property
    def early_preemptions(self):
        """main calls `handle_preemptions` before the request updates (PR #59410); 0.35.0 in `pre_forward`."""
        return vllm035.MAIN and "revert:59409" not in vllm035._variant

    # --- what `ActiveKVConnector.handle_preemptions` / `pre_forward` / `post_forward` do ----
    def handle_preemptions(self, metadata):
        if not isinstance(metadata, SimpleCPUOffloadMetadata):
            raise vllm035.Unmodeled(f"connector_metadata:{type(metadata).__name__}")
        extra = set(vars(metadata)) - _METADATA
        if extra:
            raise vllm035.Unmodeled(f"offload_field:{sorted(extra)[0]}")
        self.yield_to_device()
        self.worker.handle_preemptions(metadata)

    def pre_forward(self, metadata):
        if not self.early_preemptions:
            self.handle_preemptions(metadata)
        self.worker.bind_connector_metadata(metadata)

    def launch_compute(self, run, units):
        def execute(op):
            self.oracle.compute_seq = op.seq
            try:
                return run()
            finally:
                self.oracle.compute_seq = None

        op = self.timeline.launch("compute", execute)
        self.computes = [(o, u) for o, u in self.computes if not o.done] + [(op, units)]
        self.yield_to_device()
        return op

    def post_forward(self, finished_req_ids):
        """Returns (finished_recving, worker metadata)."""
        w = self.worker
        w.start_load_kv()
        self.yield_to_device()
        w.wait_for_save()
        self.yield_to_device()
        _, recving = w.get_finished(finished_req_ids)
        meta = w.build_connector_worker_meta()
        w.clear_connector_metadata()
        return recving, meta

    def yield_to_device(self):
        self.controller.yield_to_device(self.timeline)

    def idle(self):
        """Nothing to schedule: time passes, so one queued op finishes."""
        if enabled := self.timeline.enabled():
            self.timeline.step(self.controller.rng.choice(enabled))

    # --- copies ----------------------------------------------------------------------------
    def copy(self, src, dst, direction):
        """`copy_blocks` called by vLLM's copy loop: queue the transfer on its stream (TS)."""
        if direction == "store":
            waited = self.timeline.waits["store"]
            self._store(src, dst, max((op.seq for op in waited), default=0))
        else:
            self._load(src, dst)

    def _store(self, src, dst, after_compute):
        oracle = self.oracle
        pool = self.s.kv_cache_manager.block_pool.blocks
        sources = []
        for unit in src:
            h = pool[unit].block_hash  # engine metadata: only picks which ledger entry applies
            key = None if h is None else bytes(vllm035.KU.get_block_hash(h))
            mamba = h is not None and vllm035.KU.get_group_id(h) == vllm035.MAMBA_GROUP
            sources.append((unit, key, mamba))
        job = oracle.begin_store(src, after_compute)

        def transfer(op):
            for (unit, key, mamba), host in zip(sources, dst):
                self.cpu[host] = oracle.store_read(job, unit, key, mamba)
            oracle.end_store(job, src)

        self.timeline.launch("store", transfer)

    def _load(self, src, dst):
        oracle = self.oracle
        refs = [oracle.ref(u) for u in dst]
        oracle.begin_load(dst, src)
        launched = self.timeline.seq
        # The requests being loaded, and the token count their local and loaded blocks cover.
        meta = self.worker._connector_metadata
        loaded = {r: self.s.requests[r].num_computed_tokens
                  for r in meta.load_event_to_reqs.get(meta.load_event, ()) if r in self.s.requests}

        def transfer(op):
            for host, ref in zip(src, refs):
                readers = [o for o, units in self.computes if not o.done and o.seq <= launched and ref[0] in units]
                oracle.load_write(ref, self.cpu.get(host) or [None] * oracle.bs, bool(readers))
            oracle.end_load(dst, src)
            for rid, upto in loaded.items():
                oracle.settle(rid, max(upto, oracle.computed.get(rid, 0)))

        self.timeline.launch("load", transfer)
