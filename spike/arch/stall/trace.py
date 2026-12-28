"""Log every admission-relevant scheduler event for one harness seed (args as probe.py)."""
import sys
sys.path.insert(0, ".")
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from idcheck import run as R
from idcheck.adapters import vllm035

cur = {}
oa = KVCacheManager.allocate_slots
def allocate_slots(self, request, num_new_tokens, *a, **k):
    free = self.block_pool.get_num_free_blocks()
    r = oa(self, request, num_new_tokens, *a, **k)
    s = cur["s"]
    if k.get("delay_cache_blocks") or request.request_id in cur.get("loaders", set()) or r is None:
        cur.setdefault("loaders", set()).add(request.request_id)
        line = (f"step {s.current_step} {request.request_id} prio={request.priority} new={num_new_tokens} ext={k.get('num_external_computed_tokens')} async={k.get('delay_cache_blocks')} "
                f"reserved={k.get('reserved_blocks')} free {free}->{self.block_pool.get_num_free_blocks()} ok={r is not None} preempts={request.num_preemptions} "
                f"remaining_after={s._request_remaining_blocks(request)} parked={s._parked_reserved_blocks} inflight={[x.request_id for x in s._inflight_prefills]}")
        if line.split(" ", 2)[2] != cur.get("prev"):
            print(line); cur["prev"] = line.split(" ", 2)[2]
    return r
KVCacheManager.allocate_slots = allocate_slots
os_ = Scheduler.schedule
def schedule(self, *a, **k):
    cur["s"] = self
    out = os_(self, *a, **k)
    if out.preempted_req_ids: print(f"step {self.current_step} preempted {out.preempted_req_ids}")
    return out
Scheduler.schedule = schedule
def split(s, r):
    ms = s.kv_cache_manager.coordinator.single_type_managers
    n = r.num_tokens
    return [(type(m).__name__, "held=%d" % len(m.req_to_blocks.get(r.request_id, ())),
             "need=%d" % m.get_num_blocks_to_allocate(r.request_id, n, [], r.num_computed_tokens, r.num_computed_tokens, n, apply_admission_cap=True, prefill_end=max(r.num_prompt_tokens, n - 1))) for m in ms]
ou = Scheduler._update_waiting_for_remote_kv
def upd(self, r):
    before = (self._request_remaining_blocks(r), split(self, r), r.num_computed_tokens)
    ou(self, r)
    print(f"step {self.current_step} promote {r.request_id} len={r.num_tokens} before={before} after={(self._request_remaining_blocks(r), split(self, r), r.num_computed_tokens)} free={self.kv_cache_manager.block_pool.get_num_free_blocks()}")
Scheduler._update_waiting_for_remote_kv = upd
seed = int(sys.argv[1])
res = R.run(R.spec_for_seed(seed, model="offload-hybrid", variant="fix:73405", async_sched="--async" in sys.argv))
print(res["status"])
