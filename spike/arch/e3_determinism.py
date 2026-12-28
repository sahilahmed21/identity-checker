# E3: is a workload's full scheduler trace identical across runs and across PYTHONHASHSEED?
import hashlib, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import harness as H
TR = []
orig = H.Scheduler.schedule
def sched(self, *a, **k):
    o = orig(self, *a, **k)
    TR.append(repr(sorted(o.num_scheduled_tokens.items())) + repr(sorted(o.finished_req_ids))
              + repr(sorted(o.preempted_req_ids or [])) + repr([(r.req_id, r.block_ids, r.num_computed_tokens) for r in o.scheduled_new_reqs])
              + repr((o.scheduled_cached_reqs.req_ids, o.scheduled_cached_reqs.new_block_ids)))
    return o
H.Scheduler.schedule = sched
out = []
for seed in [695, 2736, 11, 12, 13]:
    TR.clear(); v, _ = H.run_workload(seed, "priority", async_sched=(seed == 2736))
    out.append(hashlib.sha256("".join(TR).encode()).hexdigest()[:12] + f":{len(v)}")
print("TRACE", " ".join(out))
