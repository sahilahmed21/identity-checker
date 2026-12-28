"""Stage 7 regression: known bugs stock on the target, and with the fix reverted / fault injected.

Usage (WSL, either venv): bash spike/arch/w_main.sh python spike/arch/g4/regress.py [N] [name...]
Counts runs that are not clean over N seeds x (sync, async). `differential`: flagged with the flag, clean
without it on the same RunSpec.
"""
import collections
import json
import multiprocessing as mp
import sys

import sys as _s; _s.path.insert(0, ".")
from idcheck import run as R
from idcheck.adapters import vllm035

BASE = "" if vllm035.MAIN else "fix:73405,"
# name, profile, the flag that brings the bug back (None on a target where the plain run is the bug), tier
MAIN_CASES = [
    ("73405", "attn", "revert:73405"), ("73405", "hybrid", "revert:73405"),
    ("70066", "hybrid", None),
    ("45704/47282", "offload", "revert:46278"), ("45704/47282", "offload-hybrid", "revert:46278"),
    ("70742 (A)", "offloading-hybrid-sync", "revert:72696"),
    ("59409 (B)", "offloading-hybrid", "revert:59409"), ("59409 (B)", "offloading-hybrid-sync", "revert:59409"),
    ("72696", "offloading-hybrid-sync", "revert:72696"),
    ("31210", "offloading", "revert:31341"),
    ("inject:keycollide", "attn", "inject:keycollide"), ("inject:fence", "offload", "inject:fence"),
    ("inject:swa-free", "swa", "inject:swa-free"), ("inject:swa-free", "swa-full", "inject:swa-free"),
    ("inject:swa-free", "swa-hybrid", "inject:swa-free"),
    ("inject:noflush", "offloading", "inject:noflush"), ("inject:earlysync", "offloading-sync", "inject:earlysync"),
]


def one(job):
    model, seed, asy, flag = job
    res = R.run(R.spec_for_seed(seed, model=model, variant=(BASE + "stock"), async_sched=asy))
    bug = None
    if flag:
        bug = R.run(R.spec_for_seed(seed, model=model, variant=(BASE + flag if BASE else flag), async_sched=asy))
    pack = lambda r: r and (r["status"], tuple(R.check_names(r)))
    return pack(res), pack(bug)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    with mp.get_context("fork").Pool(6) as pool:
        for name, model, flag in MAIN_CASES:
            if sys.argv[2:] and name not in sys.argv[2:]:
                continue
            jobs = [(model, s, a, flag) for s in range(5_000_000, 5_000_000 + n) for a in (False, True)]
            out = pool.map(one, jobs, chunksize=4)
            stock = collections.Counter(o[0][0] for o in out if o[0][0] != "clean")
            row = dict(bug=name, model=model, flag=flag, runs=len(out), stock_nonclean=dict(stock),
                       stock_checks=dict(collections.Counter(c for o in out if o[0][0] != "clean" for c in o[0][1])))
            if flag:
                hit = [o for o in out if o[1][0] not in ("clean", "step_cap")]
                row.update(flag_nonclean=len(hit), differential=sum(o[0][0] == "clean" for o in hit),
                           flag_checks=dict(collections.Counter(c for o in hit for c in o[1][1]).most_common(4)),
                           flag_status=dict(collections.Counter(o[1][0] for o in hit)))
            print(json.dumps(row), flush=True)


main()
