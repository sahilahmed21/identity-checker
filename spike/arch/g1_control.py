"""G1 control: rerun every seed the treatment flagged, on fix:73405 alone.

The address check (needs TRITON_INTERPRET=1, ~40x slower) runs only on the first ADDR seeds of each arm.

Usage (WSL): python spike/arch/g1_control.py {sync|async} OUT.jsonl
Each output line: seed, arm, status, checks, addr/index counters. Expected: every control run clean.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from idcheck.run import check_names, run, spec_for_seed  # noqa: E402

mode, out = sys.argv[1], sys.argv[2]
async_sched = mode == "async"
root = Path(__file__).resolve().parents[2]
seeds = sorted({r["seed"] for r in map(json.loads, open(root / "runs.jsonl"))
                if r.get("model") == "hybrid" and r["variant"] == "fix:73405,revert:70068"
                and r["async"] == async_sched and r["status"] != "clean"})
# Treatment rerun on a sample with the address check, to show addresses also match when the bug fires.
ADDR = 150
arms = [("fix:73405", seeds), ("fix:73405,revert:70068", seeds[:ADDR])]
with open(out, "w") as f:
    for variant, ss in arms:
        for i, seed in enumerate(ss):
            res = run(spec_for_seed(seed, model="hybrid", policy="priority", async_sched=async_sched,
                                    variant=variant), check_addr=i < ADDR)
            c = res["counters"]
            f.write(json.dumps(dict(seed=seed, variant=variant, status=res["status"], checks=check_names(res),
                                    o0=res["o0"], addr_checked=c.get("addr_checked", 0),
                                    addr_mismatch=c.get("addr_mismatch", 0),
                                    index_checked=c.get("index_checked", 0),
                                    index_mismatch=c.get("index_mismatch", 0))) + "\n")
            f.flush()
