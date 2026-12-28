"""Directed scenarios from the bug reports, on the bug and fixed variants, and the probes behind the
evaluability table. Run: bash spike/arch/w.sh python spike/arch/s6b/reach.py"""
import importlib.util
from collections import Counter
from pathlib import Path

from idcheck import run as R

_s = importlib.util.spec_from_file_location("s6patch", Path(__file__).with_name("patch.py"))
P = importlib.util.module_from_spec(_s)
_s.loader.exec_module(P)

tok = lambda base, n: [1 + (base + i) % 89 for i in range(n)]
# A is stored, B and C push it out of the small GPU pool, then A's prompt comes back (and is extended),
# so it is loaded from the CPU tier.
REQS = [(0, tok(0, 64), 0, 8), (20, tok(20, 64), 0, 8), (40, tok(40, 64), 0, 8),
        (60, tok(0, 64) + tok(60, 8), 0, 8), (61, tok(20, 64) + tok(70, 8), 0, 8)]
BASE = dict(block_size=16, connector="OffloadingConnector", seqs=4, budget=64, lpt=0, blocks=12, cpu_blocks=48)
SCENARIOS = {
    "31210": (dict(BASE), "fix:73405,revert:31341"),
    "72696-order-restored": (dict(BASE, mamba_block=16, ckpt_blocks=1, sync_bytes=1 << 30, blocks=14),
                             "fix:73405,stock-order:70633"),
    "72696-frozen-harness": (dict(BASE, mamba_block=16, ckpt_blocks=1, sync_bytes=1 << 30, blocks=14),
                             "fix:73405"),
    # pool of 14 makes candidate A raise on every async run, on both variants; a few more blocks avoid it
    "72696-order-restored-pool18": (dict(BASE, mamba_block=16, ckpt_blocks=1, sync_bytes=1 << 30, blocks=18),
                                    "fix:73405,stock-order:70633"),
    "72696-frozen-harness-pool18": (dict(BASE, mamba_block=16, ckpt_blocks=1, sync_bytes=1 << 30, blocks=18),
                                    "fix:73405"),
}


def spec_of(cfg, variant, seed, async_sched):
    spec = R.make_spec(dict(cfg=cfg, reqs=REQS), async_sched=async_sched, variant=variant)
    spec["profile"]["offload"].update(ctl="random", ctl_seed=seed, depth=2)
    return spec


for name, (cfg, variant) in SCENARIOS.items():
    for async_sched in (False, True):
        bug, fix, labels, o0, diff, example = Counter(), Counter(), Counter(), 0, 0, None
        for seed in range(200):
            spec = spec_of(cfg, variant, seed, async_sched)
            res = R.run(spec)
            clean = R.run(dict(spec, variant=P.fixed(variant)))
            bug[res["status"]] += 1
            fix[clean["status"]] += 1
            labels.update({R.check_name(v) for v in res["violations"]})
            if res["exception"]:
                labels[f"{res['exception']['type']}: {res['exception']['message'][:80]}"] += 1
            if P.differential(spec, res):
                diff += 1
                o0 += res["o0"]
        print(f"{name} async={async_sched} bug={dict(bug)} fixed={dict(fix)} differential={diff}/200 "
              f"o0_of_those={o0}\n    labels={dict(labels)}")

# #63653 needs chunks of several GPU blocks plus a sliding window. Does the frozen harness take that?
from vllm.config.kv_transfer import KVTransferConfig

from idcheck.adapters import vllm035

_init = vllm035.KVTransferConfig
for per_chunk in (2,):
    def transfer(**kw):
        kw["kv_connector_extra_config"]["block_size"] = 16 * per_chunk
        return _init(**kw)

    vllm035.KVTransferConfig = transfer
    seen = Counter()
    for seed in range(50):
        spec = R.spec_for_seed(seed, model="offloading", variant="fix:73405")
        if "sliding_window" not in spec["profile"]:
            continue
        res = R.run(spec)
        seen[res["status"] + (f" {res['exception']['message'][:60]}" if res["exception"] else "")] += 1
    print(f"63653 probe: offload chunk = {per_chunk} GPU blocks, sliding window: {dict(seen)}")
    vllm035.KVTransferConfig = _init
