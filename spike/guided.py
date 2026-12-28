"""Coverage-guided search over workloads vs plain random, same budget.

Coverage = branch edges hit in vLLM's scheduler + KV cache manager code (sys.monitoring).
A mutated workload joins the corpus if it reaches a new edge. Not aimed at any known bug.
"""

import argparse, copy, random, sys, time

import harness as H

TARGET_FILES = ("sched/scheduler.py", "kv_cache_manager.py", "block_pool.py",
                "kv_cache_coordinator.py", "single_type_kv_cache_manager.py")
mon = sys.monitoring
TOOL = mon.PROFILER_ID
EDGES: set = set()
_cur: set = set()


def _branch(code, src, dst, _t=TARGET_FILES, _c=_cur, _d=mon.DISABLE):
    # defaults bound early: the hook still fires during interpreter shutdown
    if code.co_filename.endswith(_t):
        _c.add((code.co_filename, src, dst))
    else:
        return _d


mon.use_tool_id(TOOL, "idc")
mon.register_callback(TOOL, mon.events.BRANCH, _branch)
mon.set_events(TOOL, mon.events.BRANCH)


def mutate(spec, rng):
    s = copy.deepcopy(spec)
    reqs, cfg = s["reqs"], s["cfg"]
    op = rng.randrange(7)
    if op == 0 and reqs:  # change a priority
        i = rng.randrange(len(reqs)); a, p, _, m = reqs[i]; reqs[i] = (a, p, rng.randint(0, 3), m)
    elif op == 1 and reqs:  # move an arrival
        i = rng.randrange(len(reqs)); _, p, pr, m = reqs[i]; reqs[i] = (rng.randint(0, 30), p, pr, m)
    elif op == 2 and reqs:  # clone a request (shares the whole prefix)
        a, p, pr, m = rng.choice(reqs); reqs.append((rng.randint(0, 30), p[:rng.randint(1, len(p))], pr, m))
    elif op == 3 and reqs:  # resize prompt or output
        i = rng.randrange(len(reqs)); a, p, pr, m = reqs[i]
        reqs[i] = (a, p[:max(1, len(p) + rng.randint(-16, 16))] + [rng.randrange(1, 90)] * max(0, rng.randint(-8, 16)), pr, max(1, m + rng.randint(-8, 8)))
    elif op == 4:
        cfg["blocks"] = max(8, cfg["blocks"] + rng.randint(-6, 6))
    elif op == 5:
        cfg["budget"] = rng.choice([16, 32, 48, 64, 128]); cfg["seqs"] = rng.randint(2, 8)
    elif op == 6 and len(reqs) > 1:
        reqs.pop(rng.randrange(len(reqs)))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["guided", "random"], default="guided")
    ap.add_argument("-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy", default="priority")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    corpus, found, t0 = [], [], time.time()
    for i in range(a.n):
        if a.mode == "random" or len(corpus) < 20 or rng.random() < 0.1:
            spec = H.gen_workload(rng)
        else:
            spec = mutate(rng.choice(corpus), rng)
        _cur.clear()
        v, _ = H.run_workload(None, a.policy, spec=spec)
        new = _cur - EDGES
        EDGES.update(_cur)
        if new:
            corpus.append(spec)
        if v:
            found.append(i)
    print(f"mode={a.mode} seed={a.seed} runs={a.n} hits={len(found)} first_hit_run={found[0] if found else None} "
          f"edges={len(EDGES)} corpus={len(corpus)} secs={time.time()-t0:.0f}")
    mon.set_events(TOOL, 0)


if __name__ == "__main__":
    main()
