"""Which paths the clean runs actually execute on the target: counts over N seeds x (sync, async)."""
import collections
import sys

from idcheck import offloading as O
from idcheck import run as R
from idcheck.adapters import vllm035

C = collections.Counter()


def hook(owner, name, count):
    orig = getattr(owner, name)

    def wrapped(*a, **k):
        out = orig(*a, **k)
        count(a, k, out)
        return out

    setattr(owner, name, wrapped)


def scheduled(a, k, out):
    C["steps"] += 1
    C["ckpt_exports"] += sum(map(len, (out.mamba_prefill_checkpoints or {}).values()))
    C["cow_copies"] += len(out.kv_cache_block_copies or ())
    C["zeroed"] += len(out.new_block_ids_to_zero or ())
    C["preempted"] += len(out.preempted_req_ids or ())
    C["sync_load_steps"] += bool(out.has_sync_kv_loads)
    m = out.kv_connector_metadata
    if m is not None and hasattr(m, "load_jobs"):
        C["load_jobs"] += len(m.load_jobs)
        C["store_jobs"] += len(m.store_jobs)
        C["flushes"] += bool(m.jobs_to_flush)
    elif m is not None:
        C["load_blocks"] += len(m.load_gpu_blocks)
        C["store_blocks"] += len(m.store_gpu_blocks)


from vllm.v1.core.sched.async_scheduler import AsyncScheduler  # noqa: E402

hook(vllm035.Scheduler, "schedule", scheduled)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
for m in ["attn", "hybrid", "swa", "swa-full", "swa-hybrid", "offload", "offload-hybrid", "offloading",
          "offloading-hybrid", "offloading-sync", "offloading-hybrid-sync"]:
    C.clear()
    for seed in range(n):
        for asy in (False, True):
            R.run(R.spec_for_seed(seed, model=m, async_sched=asy))
    print(m, dict(C), flush=True)
