"""Count stalls over seeds without touching runs.jsonl. Usage: sweep.py MODEL POLICY ASYNC(0|1) VARIANT N [SEED0]
Each stall is classified by the queue pattern at the end of the run."""
import os, sys
from collections import Counter
sys.path.insert(0, ".")
from vllm.v1.core.sched.scheduler import Scheduler
from idcheck import run as R

model, policy, asy, variant, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
seed0 = int(sys.argv[6]) if len(sys.argv) > 6 else 500000
last = {}
orig = Scheduler.schedule
def schedule(self, *a, **k):
    last["s"] = self
    return orig(self, *a, **k)
Scheduler.schedule = schedule
pat, seeds = Counter(), []
spec_for = R.spec_for_seed
def with_mb(*a, **k):
    spec = spec_for(*a, **k)
    if os.environ.get("MB"):  # MB=16: mamba block == attention block, what `vllm serve` resolves
        spec["profile"]["mamba_block"] = int(os.environ["MB"])
    if os.environ.get("NOOFF"):
        spec["profile"].pop("offload")
    return spec
R.spec_for_seed = with_mb
for seed in range(seed0, seed0 + n):
    res = R.run(R.spec_for_seed(seed, model=model, policy=policy, async_sched=bool(asy), variant=variant))
    if res["counters"].get("step_cap"):
        s = last["s"]
        kv = s.kv_holding_waiting
        head = kv.peek_request() if kv else None
        held = [r for r in list(getattr(kv, "_heap", kv))]
        pat[(f"running={len(s.running)}", f"kv_holding={len(held)}",
             f"head_need>free={bool(head) and s._request_remaining_blocks(head) > s.kv_cache_manager.block_pool.get_num_free_blocks()}",
             f"others_load_done={all(r.request_id in s.finished_recving_kv_req_ids for r in held if r is not head)}")] += 1
        seeds.append(seed)
print(model, policy, "async" if asy else "sync", variant, "n=", n, "stalls=", len(seeds), "seeds=", seeds[:8], dict(pat))
