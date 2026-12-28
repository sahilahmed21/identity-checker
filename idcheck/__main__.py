import argparse
import json
import os
import sys

# vLLM iterates sets of request ids and block hashes, so OffloadingConnector schedules differ between
# processes; a replay needs the seed pinned.
if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "idcheck", *sys.argv[1:]], dict(os.environ, PYTHONHASHSEED="0"))

from . import store
from .campaign import campaign
from .run import GENERATORS, ROOT, check_names, load_replay, run, save_replay
from .shrink import shrink, size
from .strategies import STRATEGIES


def main():
    ap = argparse.ArgumentParser(prog="idcheck")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("campaign")
    c.add_argument("--n", type=int, help="seeds to run (not with --resume)")
    c.add_argument("--model", choices=list(GENERATORS), default="attn",
                   help="hybrid = attention + Mamba; faithful = the faithful tier's own profile; "
                        "offload[-hybrid] = CPU offload on")
    c.add_argument("--ctl", choices=["random", "pct"], default="random",
                   help="offload: how the choice controller orders device work")
    c.add_argument("--depth", type=int, default=2, help="offload pct: bug depth d")
    c.add_argument("--tier", choices=["fast", "faithful", "paired"], default="fast",
                   help="faithful and paired (both, compared) need TRITON_INTERPRET=1")
    c.add_argument("--faithful-share", type=float, nargs="?", const=0.2, default=0.0,
                   help="route fast findings and 1%% of clean runs to both tiers, and give the faithful "
                        "profile this share of wall-clock (default 0.2), reruns on top")
    c.add_argument("--seconds", type=int, default=0, help="stop after this much wall-clock time")
    c.add_argument("--budget", type=int, help="search for this many seconds, any number of seeds (instead of --n)")
    c.add_argument("--strategy", choices=list(STRATEGIES), default="random")
    c.add_argument("--policy", choices=["priority", "fcfs"], default="priority")
    c.add_argument("--async", dest="async_sched", action="store_true")
    c.add_argument("--variant", default="stock")
    c.add_argument("--seed0", type=int, default=0)
    c.add_argument("--check-addr", action="store_true", help="compare rebuilt addresses with the manager view")
    c.add_argument("--selftest", action="store_true", help="corrupt one slot per run; runs must be flagged")
    c.add_argument("--workers", type=int, default=1, help="forked worker processes; at most 6 in 5 GB")
    c.add_argument("--timeout", type=float, default=120, help="seconds per run before harness-timeout")
    c.add_argument("--resume", metavar="ID", help="finish a campaign; its stored flags apply")
    p = sub.add_parser("report", help="counts by status and check, per campaign")
    p.add_argument("campaign", nargs="?")
    i = sub.add_parser("import-runs", help="one-off: runs.jsonl into campaigns.db")
    i.add_argument("file", nargs="?", default=str(ROOT / "runs.jsonl"))
    r = sub.add_parser("replay")
    r.add_argument("file")
    r.add_argument("--tier", choices=["fast", "faithful", "paired"], help="default: the replay's own")
    sub.add_parser("shrink").add_argument("file")
    a = ap.parse_args()

    if a.cmd == "campaign":
        if sum(x is not None for x in (a.n, a.budget, a.resume)) != 1:
            ap.error("campaign needs exactly one of --n, --budget and --resume")
        if a.budget:
            a.n, a.seconds = 10**9, a.budget
        print(json.dumps(campaign(a.n, a.policy, a.async_sched, a.variant, a.seed0,
                                  a.check_addr, a.selftest, model=a.model, seconds=a.seconds,
                                  tier=a.tier, faithful_share=a.faithful_share, ctl=a.ctl, depth=a.depth,
                                  workers=a.workers, timeout=a.timeout, resume=a.resume, strategy=a.strategy,
                                  on_start=lambda cid: print(f"campaign {cid}", file=sys.stderr, flush=True))))
        return
    if a.cmd == "report":
        for row in store.report(ROOT / "campaigns.db", a.campaign):
            print(json.dumps(row))
        return
    if a.cmd == "import-runs":
        print(json.dumps(store.import_runs(ROOT / "campaigns.db", a.file)))
        return
    data = load_replay(a.file)
    spec = data["spec"]
    if a.cmd == "replay":
        res = run(spec, tier=a.tier)
        same = res["violations"] == data["result"]["violations"] and res["status"] == data["result"]["status"]
        print(json.dumps(dict(status=res["status"], identical=same, checks=check_names(res),
                              violations=res["violations"][:5], divergence=res.get("divergence"))))
        raise SystemExit(0 if same else 1)
    if not data["signatures"]:
        raise SystemExit("replay has no violation to shrink")
    target = data["signatures"][0]
    before = size(spec)
    small, runs = shrink(spec, target)
    path = save_replay(small, run(small))
    print(json.dumps(dict(target=target, before_reqs_tokens_blocks=before,
                          after_reqs_tokens_blocks=size(small), runs=runs, replay=str(path))))


main()
