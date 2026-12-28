"""G2 follow-ups: the injected fault over many seeds, paired runs on buggy variants, path coverage.

Usage (WSL, TRITON_INTERPRET=1, from the repo root): python spike/arch/g2_accept.py inject|buggy|coverage
Each prints one JSON line per configuration.
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from idcheck import run as R  # noqa: E402


def inject():
    for model, n in [("attn", 100), ("hybrid", 30), ("faithful", 100)]:
        c = collections.Counter()
        for seed in range(n):
            spec = R.spec_for_seed(seed, model=model, variant="fix:73405,inject:slotmap")
            c["fast_" + R.run(spec)["status"]] += 1
            c["faithful_" + R.run(spec, tier="faithful")["status"]] += 1
        print(json.dumps(dict(model=model, seeds=n, **c)), flush=True)


def flagged_revert_seeds(async_sched, limit):
    rows = map(json.loads, open(ROOT / "runs.jsonl"))
    return sorted({r["seed"] for r in rows if r.get("model") == "hybrid" and r["variant"] == "fix:73405,revert:70068"
                   and r["async"] == async_sched and r["status"] == "violation"})[:limit]


def buggy():
    configs = [("attn", "stock", False, range(250)), ("attn", "stock", True, range(250)),
               ("faithful", "stock", False, range(150)), ("attn", "inject:keycollide", False, range(100)),
               ("hybrid", "fix:73405,revert:70068", False, flagged_revert_seeds(False, 25)),
               ("hybrid", "fix:73405,revert:70068", True, flagged_revert_seeds(True, 25)),
               ("hybrid", "stock", False, range(40))]
    for model, variant, async_sched, seeds in configs:
        c, first = collections.Counter(), []
        for seed in seeds:
            spec = R.spec_for_seed(seed, model=model, variant=variant, async_sched=async_sched)
            spec = dict(spec, tier="paired")
            res = R.run(spec)
            c[res["status"]] += 1
            if res["status"] == "tier-divergence":
                first.append(dict(seed=seed, replay=R.save_replay(spec, res).name))
        print(json.dumps(dict(model=model, variant=variant, async_=async_sched, seeds=len(seeds),
                              statuses=c, divergences=first[:10])), flush=True)


def coverage():
    """How often each worker-side path did something, so a clean campaign says what it exercised."""
    from idcheck import faithful as F

    c = collections.Counter()

    def counting(owner, name, key, amount):
        orig = getattr(owner, name)

        def wrapper(*a, **k):
            c[key] += amount(*a)
            return orig(*a, **k)

        setattr(owner, name, wrapper)

    counting(F.MR, "copy_kv_cache_blocks_inplace", "cow_blocks_copied", lambda kv, n, copies: len(copies))
    counting(F.WU.KVBlockZeroer, "zero_block_ids", "blocks_zeroed", lambda self, ids: len(ids))
    pre = F.MambaHybridModelState.preprocess_state

    def preprocess(self, batch, *a):
        pre(self, batch, *a)
        for req in batch.idx_mapping.tolist():
            src, new = int(self._mamba_src_col_gpu[req]), int(self._mamba_state_idx_gpu[req])
            c["mamba_precopies"] += 0 <= src != new

    F.MambaHybridModelState.preprocess_state = preprocess
    execute = F.worker.execute

    def counted_execute(plan, *a, **k):
        c["worker_steps"] += 1
        c["mamba_checkpoints"] += sum(m.ckpt is not None for m in plan.mamba.values())
        return execute(plan, *a, **k)

    F.worker.execute = counted_execute
    for model, n in [("attn", 100), ("hybrid", 30), ("faithful", 100)]:
        c.clear()
        for seed in range(n):
            R.run(R.spec_for_seed(seed, model=model, variant="fix:73405", async_sched=bool(seed % 2)), tier="faithful")
        print(json.dumps(dict(model=model, seeds=n, **c)), flush=True)


dict(inject=inject, buggy=buggy, coverage=coverage)[sys.argv[1]]()
