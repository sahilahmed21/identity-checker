"""Stage 5c: the #72696 differential, and a class for every non-clean run of the Stage 5c campaigns.

Classes: A admission (#70742) | B compute-stream write before the flush (#59409) | P72696 sync load after the pre-copy.
Each violation is attributed by a counterfactual on the same RunSpec that changes only that one thing.
OTHER needs a person; a replay is saved for it.
Usage (WSL): bash spike/arch/w.sh python spike/arch/s5c/triage.py 72696|fast|paired
"""
import collections
import dataclasses
import json
import multiprocessing as mp
import sqlite3
import sys

from idcheck import offloading as O
from idcheck import run as R

SPLIT, PRE = R._split_prepare, O.Offloading.pre_forward


def counterfactual(spec, drain_first=False, load_first=False):
    """`drain_first`: `handle_preemptions` before the step's request updates and pre-copy, as PR #59410 does.
    `load_first`: the Mamba pre-copy after the step's sync load, as PR #70633 proposes. Fast tier."""

    def split(off, plan, compute, faithful):
        off.held = (plan, compute, faithful)
        return compute

    def pre_forward(off, metadata, sync_loads=False):
        plan, compute, faithful = off.held
        if drain_first:
            for job_id, job in metadata.store_jobs.items():
                off._promise(job_id, job)
            off._flush(metadata)
            off._promise = off._flush = lambda *a: None  # done for this step
        copies = []
        if load_first and sync_loads:
            oracle, ledgers = off.oracle, compute.args[-1]
            for rid, _, start, _, _ in plan.rows:
                m = plan.mamba.get(rid)
                if m and m.src is not None:
                    states = ledgers[rid].states
                    copies.append((m.src, m.dst, states[start] if start < len(states) else None, rid))
                    plan.mamba[rid] = dataclasses.replace(m, src=None)
        SPLIT(off, plan, compute, faithful)
        PRE(off, metadata, sync_loads)
        if drain_first:
            del off._promise, off._flush
        if copies:
            def pre_copy(op):
                off.oracle.compute_seq = op.seq
                try:
                    for c in copies:
                        off.oracle.copy_state(*c)
                finally:
                    off.oracle.compute_seq = None

            off.timeline.launch("compute", pre_copy)

    R._split_prepare, O.Offloading.pre_forward = split, pre_forward
    try:
        return R.run(spec, tier="fast")
    finally:
        R._split_prepare, O.Offloading.pre_forward = SPLIT, PRE


def is_a(res):
    e = res["exception"]
    return bool(res["status"] == "engine-exception" and "free blocks" in e["message"]
                and any("allocate_slots" in f for f in e["frames"]))


def classify(row):
    params, seed, tier = row
    spec = R.spec_for_seed(seed, model=params["model"], variant=params["variant"], async_sched=params["async_sched"])
    res = R.run(spec, tier="fast")
    kind = "OTHER"
    if is_a(res):
        kind = "A"
    elif res["status"] == "step_cap":
        kind = "step_cap"
    elif res["status"] == "violation" and params["model"].startswith("offloading"):
        for name, how in (("P72696", dict(load_first=True)), ("B", dict(drain_first=True)),
                          ("P72696+B", dict(load_first=True, drain_first=True))):
            other = counterfactual(spec, **how)
            # The violations are gone. A changed history can then run on into bug A.
            if other["status"] == "clean" or (is_a(other) and not other["violations"]):
                kind = name
                break
    if kind == "OTHER":
        kind = f"OTHER replay {R.save_replay(spec, res).name} {res['status']} {R.check_names(res)[:4]}"
    return params["model"], params["async_sched"], params["variant"], seed, tier, res["status"], kind


def main(part):
    db = sqlite3.connect("campaigns.db")
    summaries = [json.loads(line) for line in open(f"spike/arch/s5c/{part}.jsonl")]
    rows, per = [], collections.defaultdict(dict)
    for s in summaries:
        cid = s["campaign"]
        params = json.loads(db.execute("SELECT params FROM campaigns WHERE id = ?", (cid,)).fetchone()[0])
        statuses = collections.Counter()
        for seed, status, tier, checks, why in db.execute(
                "SELECT seed, status, tier, checks, why FROM runs WHERE campaign = ?", (cid,)):
            statuses[status] += 1
            per[(params["model"], params["async_sched"], params["variant"])][seed] = (status, checks)
            if status != "clean":
                rows.append((params, seed, tier))
        print(cid, params["variant"], "async" if params["async_sched"] else "sync", params["tier"], dict(statuses),
              "divergences", s["divergences"])
    if part == "72696":
        for (model, asy, variant), seeds in sorted(per.items()):
            if variant == "fix:73405,fix:72696":
                continue
            fixed = per[(model, asy, "fix:73405,fix:72696")]
            flagged = [s for s, (st, _) in seeds.items() if st != "clean"]
            differential = [s for s in flagged if fixed[s][0] == "clean"]
            labels = collections.Counter(n for s in flagged for n in seeds[s][1].split(",") if n)
            print(f"{variant} {'async' if asy else 'sync'}: flagged {len(flagged)}/{len(seeds)}, of them clean with "
                  f"fix:72696 {len(differential)}; first {sorted(differential)[:5]}\n  labels {dict(labels)}")
        # classify what is left with the fix applied, and the fix:73405 runs that the fix makes clean
        clean_fixed = lambda p, seed: per[(p["model"], p["async_sched"], "fix:73405,fix:72696")][seed][0] == "clean"
        rows = [r for r in rows if "fix:72696" in r[0]["variant"]
                or (r[0]["variant"] == "fix:73405" and clean_fixed(r[0], r[1]))]
    with mp.get_context("fork").Pool(6) as pool:
        results = pool.map(classify, rows, chunksize=4)
    for key, n in sorted(collections.Counter((m, a, v, t, st, k) for m, a, v, _, t, st, k in results).items()):
        print(n, *key)


if __name__ == "__main__":
    main(sys.argv[1])
