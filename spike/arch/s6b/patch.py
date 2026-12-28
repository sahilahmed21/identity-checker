"""Stage 6b variants and the differential detector. Loaded by eval.py's --patch; no locked file changes.

revert:31341     #31210. Undoes PR #31341 on 0.35.0: a store does not wait for the compute stream, and is
                 submitted right after the forward launch instead of at the next step.
stock-order:70633  #72696 / #70632. 0.35.0 runs the Mamba pre-copy (model_runner.py:1971) before the sync load
                 (:2177/:2201). The frozen harness runs it after (the order PR #70633 proposes), so this flag
                 restores stock. Written during 6b after reading the bug: not a blind result.
"""
import dataclasses

from idcheck import offloading as O
from idcheck import run as R
from idcheck.adapters import vllm035

FLAGS = ("revert:31341", "stock-order:70633")
vllm035.VARIANTS = vllm035.VARIANTS + FLAGS

_wait_stream = O._Stream.wait_stream
_prepare_store_kv = O.CW.OffloadingConnectorWorker.prepare_store_kv
_split_prepare = R._split_prepare


def wait_stream(self, other):
    if "revert:31341" in vllm035._variant and self.name.startswith("store"):
        return
    _wait_stream(self, other)


def prepare_store_kv(self, metadata):
    _prepare_store_kv(self, metadata)
    if "revert:31341" in vllm035._variant:
        for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
            assert self.worker.submit_store(job_id, O.CW.resolve_device_pointers(src_spec, self._kv_caches), dst_spec)
        self._unsubmitted_store_jobs.clear()


def split_prepare(off, plan, compute, faithful):
    compute = _split_prepare(off, plan, compute, faithful)
    if "stock-order:70633" not in vllm035._variant:
        return compute
    assert not faithful, "fast tier only"
    oracle, ledgers = off.oracle, compute.args[2]
    copies = []
    for rid, _, start, _, _ in plan.rows:
        m = plan.mamba.get(rid)
        if m and m.src is not None:
            states = ledgers[rid].states
            copies.append((m.src, m.dst, states[start] if start < len(states) else None, rid))
            plan.mamba[rid] = dataclasses.replace(m, src=None)

    def pre_copy(op):
        oracle.compute_seq = op.seq
        try:
            for c in copies:
                oracle.copy_state(*c)
        finally:
            oracle.compute_seq = None

    if copies:
        off.timeline.launch("compute", pre_copy)
    return compute


O._Stream.wait_stream = wait_stream
O.CW.OffloadingConnectorWorker.prepare_store_kv = prepare_store_kv
R._split_prepare = split_prepare


def fixed(variant):
    return ",".join(f for f in variant.split(",") if f not in FLAGS)


def differential(spec, res):
    """Flagged on the bug variant, and the same RunSpec is clean with the bug flag removed."""
    if res["status"] not in ("violation", "engine-exception"):
        return False
    return R.run(dict(spec, variant=fixed(spec["variant"])))["status"] == "clean"


DETECTORS = {"differential": differential}
