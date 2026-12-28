"""Classify every non-clean Stage 5b control run (campaigns.db, seed0 >= 900000, variant fix:73405).

A  admission bug: vLLM's `allocate_slots` raises "Cannot get N free blocks" (spike/arch/syncload/repro.py).
B  zero-before-flush: the violation goes away when the step's zeroing skips blocks whose deferred store is
   not submitted yet.
OTHER  anything else: needs a person.
Also saves one replay per class. Usage: PYTHONHASHSEED=0 TRITON_INTERPRET=1 PYTHONPATH=. python <this>
"""
import collections
import json
import sqlite3

from idcheck import offloading as O
from idcheck import run as R

db = sqlite3.connect("campaigns.db")
rows = []
for cid, params in db.execute("SELECT id, params FROM campaigns"):
    p = json.loads(params)
    if p.get("seed0", 0) < 900000 or p.get("variant") != "fix:73405":
        continue
    rows += [(p, seed, status, tier) for seed, status, tier in db.execute(
        "SELECT seed, status, tier FROM runs WHERE campaign = ? AND status != 'clean'", (cid,))]

split, pre = R._split_prepare, O.Offloading.pre_forward


def spare_unsubmitted(off, plan, compute, faithful):
    """Counterfactual with the same ops and the same random draws: a block that a store still has to read
    is not zeroed. Such a store is unsubmitted, or is one this step flushes (the flush wait comes after the
    zeroing, whether the store was submitted in this step or an earlier one)."""
    waiting = {u for _, units, _, _ in off.stores.values() for u in units}
    waiting |= {u for j in off.flushing for u in off.sources.get(j, ())}
    plan.zero = [u for u in plan.zero if u not in waiting]
    return split(off, plan, compute, faithful)


def split_after_metadata(off, plan, compute, faithful):
    off.plan = (plan, compute, faithful)
    return compute


def pre_forward(off, metadata, sync_loads=False):
    plan, compute, faithful = off.plan
    off.sources = getattr(off, "sources", {})
    off.sources |= {j: [int(u) for u in job.src_spec.block_ids] for j, job in metadata.store_jobs.items()}
    off.flushing = set(metadata.jobs_to_flush or ())
    spare_unsubmitted(off, plan, compute, faithful)
    pre(off, metadata, sync_loads)


classes, saved = collections.Counter(), {}
for p, seed, status, tier in rows:
    spec = R.spec_for_seed(seed, model=p["model"], variant=p["variant"], async_sched=p["async_sched"])
    res = R.run(spec)
    if res["status"] == "engine-exception" and "free blocks" in res["exception"]["message"] \
            and any("allocate_slots" in f for f in res["exception"]["frames"]):
        kind = "A"
    elif res["status"] == "violation":
        R._split_prepare, O.Offloading.pre_forward = split_after_metadata, pre_forward
        try:
            kind = "B" if R.run(spec)["status"] == "clean" else "OTHER"
        finally:
            R._split_prepare, O.Offloading.pre_forward = split, pre
    else:
        kind = "OTHER"
    classes[(p["model"], p["async_sched"], tier, status, kind)] += 1
    if kind not in saved:
        saved[kind] = (p["model"], p["async_sched"], seed, str(R.save_replay(spec, res).name))
    if kind == "OTHER":
        print("OTHER", p["model"], p["async_sched"], seed, status, tier, res["status"], R.check_names(res))
for k, n in sorted(classes.items()):
    print(n, *k)
print("replays:", saved)
