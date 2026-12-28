# E4: greedy shrink of a failing workload while the same violation kind persists.
import copy, random, sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import harness as H
def fails(spec, mode):
    v, _ = H.run_workload(None, "priority", async_sched=mode, spec=spec)
    return any(k.startswith("pub-") for k, _, _ in v)
def size(spec):
    return len(spec["reqs"]), sum(len(p) + m for _, p, _, m in spec["reqs"]), spec["cfg"]["blocks"]
def candidates(s):
    r = s["reqs"]
    for i in range(len(r)):                                   # drop a request
        c = copy.deepcopy(s); c["reqs"].pop(i); yield c
    for i, (a, p, pr, m) in enumerate(r):
        for cut in (len(p) // 2, len(p) - 16, len(p) - 1):    # shorten prompt
            if 0 < cut < len(p):
                c = copy.deepcopy(s); c["reqs"][i] = (a, p[:cut], pr, m); yield c
        if m > 1:
            c = copy.deepcopy(s); c["reqs"][i] = (a, p, pr, max(1, m // 2)); yield c
        if a > 0:
            c = copy.deepcopy(s); c["reqs"][i] = (a // 2, p, pr, m); yield c
    if s["cfg"]["blocks"] > 4:
        c = copy.deepcopy(s); c["cfg"]["blocks"] -= 1; yield c
for seed, mode in [(695, False), (2736, True)]:
    spec = H.gen_workload(random.Random(seed)); t0 = time.time(); runs = 0
    assert fails(spec, mode), seed
    before = size(spec); progress = True
    while progress:
        progress = False
        for c in candidates(spec):
            runs += 1
            if fails(c, mode):
                spec, progress = c, True; break
    print(f"SHRINK seed={seed} async={mode} before(reqs,tokens,blocks)={before} after={size(spec)} runs={runs} secs={time.time()-t0:.0f}")
    print("  final", [(a, len(p), pr, m) for a, p, pr, m in spec["reqs"]], spec["cfg"])
