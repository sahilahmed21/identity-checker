"""Pool results against runs.jsonl (imported as `legacy:` campaigns) for the same seeds and flags.

Usage, from the repo root: PYTHONPATH=. python spike/arch/s5/compare.py NAME
"""
import json
import sqlite3
import sys

from idcheck.campaign import campaign

CASES = {  # name: (campaign args, legacy campaign id)
    "attn": (dict(seed0=0), "legacy:attn/stock/priority/False/False"),
    "hybrid": (dict(seed0=0, model="hybrid", variant="fix:73405,revert:70068", async_sched=True),
               "legacy:hybrid/fix:73405,revert:70068/priority/True/False"),
    "offload": (dict(seed0=600000, model="offload", variant="fix:73405,inject:fence", async_sched=True),
                "legacy:offload/fix:73405,inject:fence/priority/True/False/random/2"),
}
args, legacy = CASES[sys.argv[1]]
out = campaign(1000, workers=6, **args)
db = sqlite3.connect("campaigns.db")
rows = lambda cid: db.execute("SELECT seed, status, checks FROM runs WHERE campaign = ? AND why = '' "
                              "AND model != 'faithful' AND tier = 'fast'", (cid,)).fetchall()
new = {seed: (status, checks) for seed, status, checks in rows(out["campaign"])}
old = [(seed, (status, checks)) for seed, status, checks in rows(legacy) if seed in new]
differ = sorted({seed for seed, result in old if new[seed] != result})
print(json.dumps(dict(case=sys.argv[1], pool_campaign=out["campaign"], pool_seeds=len(new),
                      seeds_in_runs_jsonl=len({s for s, _ in old}), legacy_rows_compared=len(old),
                      seeds_that_differ=len(differ), first=[(s, new[s]) for s in differ[:5]],
                      statuses=out["statuses"], checks=out["workloads_by_check"],
                      runs_per_sec=out["runs_per_sec"])))
