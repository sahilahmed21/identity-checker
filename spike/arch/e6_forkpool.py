# E6: does forking after importing vLLM share memory (copy-on-write), so N workers cost << N x 1.2 GB?
import os, sys, time, multiprocessing as mp
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import harness as H
H.run_workload(0, "priority")  # warm: build ModelConfig once in the parent
def pss():
    t = 0
    for line in open("/proc/self/smaps_rollup"):
        if line.startswith(("Pss:", "Private_Dirty:")):
            t += 0
    d = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/self/smaps_rollup") if ":" in l and l.split()[1].isdigit()}
    return d["Pss"], d["Private_Dirty"], d["Rss"]
def job(seed):
    t = time.time(); n = 0
    for s in range(seed, seed + 300):
        v, _ = H.run_workload(s, "priority"); n += bool(v)
    return pss(), n, time.time() - t
if __name__ == "__main__":
    print("parent kB (pss, priv_dirty, rss)", pss())
    ctx = mp.get_context("fork")
    t = time.time()
    with ctx.Pool(6) as p:
        res = p.map(job, [i * 300 for i in range(6)])
    for r in res: print("child kB (pss, priv_dirty, rss)", r[0], "hits", r[1], "secs", round(r[2], 1))
    print("6 workers x 300 workloads wall secs", round(time.time() - t, 1))
