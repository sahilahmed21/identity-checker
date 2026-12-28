"""Strategy evaluation (architecture v2 §5): every strategy x bug cell gets the same wall-clock budget.

    bash spike/arch/w.sh python spike/arch/s6/eval.py --seeds 10 --jobs 4 --json out.json

One cell is one campaign with one worker; `--jobs` cells run at once, in shuffled order. Time to first
detection counts from the campaign's start (after warm-up) and is censored at the budget.

`--bugs FILE` replaces the dev set with a JSON list like BUGS. `--patch MODULE.py` is imported before anything
runs; it may register variants (`vllm035.VARIANTS`, with their hooks) and add to DETECTORS, so a held-out bug
needs no change to a locked file.
"""
import argparse
import importlib.util
import itertools
import json
import multiprocessing as mp
import os
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from idcheck import offloading as O
from idcheck import run as R
from idcheck import store
from idcheck.campaign import campaign
from idcheck.strategies import STRATEGIES

BUGS = [
    dict(name="73405", model="attn", variant="stock", async_sched=False, detect="violation", budget=90),
    dict(name="70066", model="hybrid", variant="fix:73405,revert:70068", async_sched=True, detect="violation",
         budget=30),
    dict(name="keycollide", model="attn", variant="inject:keycollide", async_sched=False,
         detect="violation", budget=5),
    dict(name="fence", model="offload", variant="fix:73405,inject:fence", async_sched=True,
         detect="violation", budget=20),
    dict(name="45704", model="offload", variant="fix:73405,revert:46278", async_sched=True,
         detect="violation", budget=20),
    dict(name="A-70742", model="offloading-hybrid-sync", variant="fix:73405", async_sched=False,
         detect="free-blocks", budget=20),
    dict(name="B-59409", model="offloading-hybrid", variant="fix:73405", async_sched=False,
         detect="zero-before-flush", budget=40),
]


def free_blocks(spec, res):
    """Candidate A, as s5b_triage.py classifies it."""
    e = res["exception"]
    return bool(res["status"] == "engine-exception" and "free blocks" in e["message"]
                and any("allocate_slots" in f for f in e["frames"]))


def zero_before_flush(spec, res):
    """Candidate B, as s5b_triage.py classifies it: the violation goes away when the step's zeroing skips the
    blocks a store still has to read. Same ops and random draws otherwise."""
    if res["status"] != "violation":
        return False
    split, pre = R._split_prepare, O.Offloading.pre_forward

    def split_after_metadata(off, plan, compute, faithful):
        off.plan = (plan, compute, faithful)
        return compute

    def pre_forward(off, metadata, sync_loads=False):
        plan, compute, faithful = off.plan
        off.sources = getattr(off, "sources", {})
        off.sources |= {j: [int(u) for u in job.src_spec.block_ids] for j, job in metadata.store_jobs.items()}
        waiting = {u for _, units, _, _ in off.stores.values() for u in units}
        waiting |= {u for j in metadata.jobs_to_flush or () for u in off.sources.get(j, ())}
        plan.zero = [u for u in plan.zero if u not in waiting]
        split(off, plan, compute, faithful)
        pre(off, metadata, sync_loads)

    R._split_prepare, O.Offloading.pre_forward = split_after_metadata, pre_forward
    try:
        return R.run(spec)["status"] == "clean"
    finally:
        R._split_prepare, O.Offloading.pre_forward = split, pre


DETECTORS = {
    "violation": lambda spec, res: res["status"] == "violation",
    "free-blocks": free_blocks,
    "zero-before-flush": zero_before_flush,
}


def cell(bug, strategy, k, budget, out):
    cid = f"{bug['name']}-{strategy}-k{k}"
    path = Path(out) / cid
    path.mkdir(parents=True)
    hits = []  # non-clean runs in arrival order; classified after the budget, so detection costs no search time

    def on_result(spec, res, at):
        if res["status"] not in ("clean", "step_cap") and len(hits) < 500:
            hits.append((spec, res, at))

    got = campaign(10**9, "priority", bug["async_sched"], bug["variant"], seed0=1_000_000 + 1_000_000 * k,
                   model=bug["model"], seconds=budget, strategy=strategy, out_dir=path, cid=cid,
                   on_result=on_result)
    first = next((at for spec, res, at in hits if DETECTORS[bug["detect"]](spec, res)), None)
    db = store.connect(path / "campaigns.db")
    signatures = sorted(sig for sig, in db.execute("SELECT DISTINCT signature FROM findings WHERE campaign = ?",
                                                   (cid,)) if len(json.loads(sig)) > 1)
    runs = db.execute("SELECT count(*) FROM runs WHERE campaign = ?", (cid,)).fetchone()[0]
    detect_runs = first and db.execute("SELECT count(*) FROM runs WHERE campaign = ? AND at <= ?",
                                       (cid, first)).fetchone()[0]
    db.close()
    return dict(bug=bug["name"], strategy=strategy, k=k,
                secs=None if first is None else round(first - got["started"], 3), runs_to_detect=detect_runs,
                runs=runs, signatures=signatures, corpus=got["corpus"],
                harness_failures={s: n for s, n in got["statuses"].items() if s.startswith("harness")},
                engine_exceptions=got["statuses"].get("engine-exception", 0),
                step_cap=got["statuses"].get("step_cap", 0))


def p_faster(a, b):
    """Exact one-sided rank-sum: the chance that times `a` rank this low if both came from one distribution."""
    pooled = sorted(a + b)
    rank = {v: statistics.mean(i for i, x in enumerate(pooled, 1) if x == v) for v in set(pooled)}
    ranks, observed = [rank[v] for v in a + b], sum(rank[v] for v in a)
    sums = [sum(c) for c in itertools.combinations(ranks, len(a))]
    return sum(s <= observed + 1e-9 for s in sums) / len(sums)


def table(cells, budgets):
    """One row per bug x strategy. Censored times count as the budget; `beats_random` is p < 0.05 for a lower
    time to detection, or for fewer runs, or for more distinct signatures (uncorrected for the many cells)."""
    rows = []
    by = {}
    for c in cells:
        by.setdefault((c["bug"], c["strategy"]), []).append(c)
    for (bug, strategy), group in by.items():
        budget = budgets[bug]
        times = [budget if c["secs"] is None else c["secs"] for c in group]
        runs = [10**9 if c["runs_to_detect"] is None else c["runs_to_detect"] for c in group]
        sigs = [len(c["signatures"]) for c in group]
        row = dict(bug=bug, budget=budget, strategy=strategy, detected=f"{sum(c['secs'] is not None for c in group)}/{len(group)}",
                   median_secs=round(statistics.median(times), 2), median_runs_to_detect=statistics.median(runs),
                   mean_signatures=round(statistics.mean(sigs), 1),
                   distinct_signatures=len({s for c in group for s in c["signatures"]}),
                   median_runs=statistics.median(c["runs"] for c in group))
        base = by.get((bug, "random"))
        if base and strategy != "random":
            row["p_secs"] = round(p_faster(times, [budget if c["secs"] is None else c["secs"] for c in base]), 3)
            row["p_runs"] = round(p_faster(runs, [10**9 if c["runs_to_detect"] is None else c["runs_to_detect"]
                                                  for c in base]), 3)
            row["p_signatures"] = round(p_faster([-x for x in sigs], [-len(c["signatures"]) for c in base]), 3)
        rows.append(row)
    return sorted(rows, key=lambda r: (r["bug"], list(STRATEGIES).index(r["strategy"])))


def show(rows):
    cols = ["bug", "budget", "strategy", "detected", "median_secs", "p_secs", "median_runs_to_detect", "p_runs",
            "mean_signatures", "distinct_signatures", "p_signatures", "median_runs"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join("—" if r.get(c) is None else "none" if r.get(c) == 10**9 else str(r[c])
                                 for c in cols) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies every bug's budget (seconds per cell)")
    ap.add_argument("--seeds", type=int, default=10, help="cells per strategy x bug")
    ap.add_argument("--jobs", type=int, default=4, help="cells at once")
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--only", help="bug names, comma-separated")
    ap.add_argument("--bugs", help="JSON list replacing the dev set")
    ap.add_argument("--patch", help="module imported first: variants and detectors for --bugs")
    ap.add_argument("--out", default=os.path.expanduser("~/idc/s6eval"), help="scratch dir for databases, replays")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    if a.patch:
        spec = importlib.util.spec_from_file_location("s6patch", a.patch)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        DETECTORS.update(getattr(module, "DETECTORS", {}))
    bugs = json.loads(Path(a.bugs).read_text()) if a.bugs else BUGS
    if a.only:
        bugs = [b for b in bugs if b["name"] in a.only.split(",")]
    out = Path(a.out) / Path(a.json).stem
    if out.exists() or Path(a.json).exists():
        raise SystemExit(f"{out} or {a.json} exists; pick another --json name")
    todo = list(itertools.product(bugs, a.strategies.split(","), range(a.seeds)))
    random.Random(0).shuffle(todo)  # machine load falls on all strategies alike
    cells = []
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("fork")) as pool:
        futures = [pool.submit(cell, bug, s, k, bug["budget"] * a.scale, out) for bug, s, k in todo]
        for f in as_completed(futures):
            cells.append(f.result())
            print(f"{len(cells)}/{len(todo)} {cells[-1]['bug']} {cells[-1]['strategy']} k{cells[-1]['k']} "
                  f"{cells[-1]['secs']}", file=sys.stderr, flush=True)
    cells.sort(key=lambda c: (c["bug"], c["strategy"], c["k"]))
    rows = table(cells, {b["name"]: b["budget"] * a.scale for b in bugs})
    Path(a.json).write_text(json.dumps(dict(scale=a.scale, seeds=a.seeds, jobs=a.jobs, bugs=bugs,
                                            table=rows, cells=cells), indent=1))
    show(rows)


if __name__ == "__main__":
    main()
