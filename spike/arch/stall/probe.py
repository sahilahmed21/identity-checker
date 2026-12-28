"""Replay harness seeds and dump scheduler queues at the stall. Usage: probe.py SEED... [--async] [--variant V] [--policy P] [--tier T]"""
import sys, argparse, random, json
sys.path.insert(0, ".")
from vllm.v1.core.sched.scheduler import Scheduler
from idcheck import run as R
from idcheck.adapters import vllm035

ap = argparse.ArgumentParser()
ap.add_argument("seeds", type=int, nargs="+")
ap.add_argument("--async", dest="a", action="store_true")
ap.add_argument("--variant", default="fix:73405")
ap.add_argument("--policy", default="priority")
ap.add_argument("--model", default="offload-hybrid")
ap.add_argument("--ctl", default="random")
ap.add_argument("--depth", type=int, default=2)
ap.add_argument("--tier", default="fast")
ap.add_argument("-v", action="store_true")
args = ap.parse_args()

last = {}
orig = Scheduler.schedule
def schedule(self, *a, **k):
    out = orig(self, *a, **k)
    last["s"] = self
    last["idle"] = 0 if out.num_scheduled_tokens else last.get("idle", 0) + 1
    return out
Scheduler.schedule = schedule

def q(s, queue):
    items = list(getattr(queue, "_queue", queue))
    heap = getattr(getattr(queue, "_queue", queue), "_heap", None)
    if heap is not None: items = sorted(heap)
    out = []
    for r in items:
        bl = s.kv_cache_manager.get_block_ids(r.request_id)
        out.append(f"{r.request_id}[{r.status.name} comp={r.num_computed_tokens} len={r.num_tokens} prio={r.priority} preempt={r.num_preemptions} attn={len(bl[0])} mamba={sorted(set(x for x in (bl[1] if len(bl)>1 else []) if x))}]")
    return out

for seed in args.seeds:
    last.clear()
    spec = R.spec_for_seed(seed, model=args.model, ctl=args.ctl, depth=args.depth, policy=args.policy, async_sched=args.a, variant=args.variant)
    res = R.run(spec, tier=args.tier)
    s = last["s"]
    p = s.kv_cache_manager.block_pool
    print(seed, "async" if args.a else "sync", args.variant, args.policy, args.model, "->", res["status"], "steps", res["counters"].get("steps"), "idle_tail", last["idle"], "free", p.get_num_free_blocks(), "/", spec["profile"]["blocks"], "running", len(s.running))
    if res["status"] == "step_cap" or args.v:
        print(" profile", json.dumps(spec["profile"]))
        print(" kv_holding", q(s, s.kv_holding_waiting))
        print(" waiting   ", q(s, s.waiting)[:4], "n=", len(s.waiting))
        print(" async_kv n=", len(s.async_kv_waiting), "deferred", len(s.deferred_loads), "recv_done", s.finished_recving_kv_req_ids)
        h = s.kv_holding_waiting.peek_request() if s.kv_holding_waiting else None
        if h: print(" head", h.request_id, "parked_reserved", s._parked_reserved_blocks, "need_full", s._request_remaining_blocks(h))
