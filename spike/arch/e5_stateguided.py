# E5: state-guided search (coverage = pairs of abstract scheduler-state signatures) vs random.
import multiprocessing as mp, random, sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import harness as H
from guided import mutate, mon, TOOL
mon.set_events(TOOL, 0)  # no code coverage here
SIG, prev = set(), [None]
orig = H.Scheduler.schedule
def sched(self, *a, **k):
    o = orig(self, *a, **k)
    bp = self.kv_cache_manager.block_pool
    free = bp.get_num_free_blocks() / max(1, bp.num_gpu_blocks)
    sig = (min(len(o.num_scheduled_tokens), 3), bool(o.preempted_req_ids),
           any(r.num_computed_tokens > 0 for r in o.scheduled_new_reqs),
           0 if free == 0 else 1 if free < .1 else 2 if free < .3 else 3,
           any((self.requests[r].num_computed_tokens - n) % H.BS for r, n in o.num_scheduled_tokens.items()))
    SIG.add((prev[0], sig)); prev[0] = sig
    return o
H.Scheduler.schedule = sched
def search(arg):
    mode, seed, n = arg
    rng = random.Random(seed); corpus, cov, first, hits = [], set(), None, 0
    for i in range(n):
        spec = H.gen_workload(rng) if mode == "random" or not corpus or rng.random() < .2 else mutate(rng.choice(corpus), rng)
        SIG.clear(); prev[0] = None
        v, _ = H.run_workload(None, "priority", async_sched=True, spec=spec)
        if SIG - cov: corpus.append(spec); cov |= SIG
        if any(k.startswith("pub-") for k, _, _ in v):
            hits += 1; first = i if first is None else first
    return mode, seed, first, hits, len(cov), len(corpus)
if __name__ == "__main__":
    H.run_workload(0, "priority")
    jobs = [(m, s, 3000) for s in range(1, 6) for m in ("state", "random")]
    t = time.time()
    with mp.get_context("fork").Pool(6) as p:
        for r in p.imap_unordered(search, jobs): print("E5", r, flush=True)
    print("wall", round(time.time() - t))
