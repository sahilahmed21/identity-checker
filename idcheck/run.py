"""RunSpec -> RunResult, workload generator and replay files."""
import functools
import hashlib
import json
import os
import random
import time
import traceback
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from vllm.v1.outputs import KVConnectorOutput

from . import worker
from .adapters import vllm035
from .keyfn import block_key
from .model import build_ledger, reference
from .oracle import Oracle

SCHEMA = 1
HARNESS = "0.1"
BLOCK_SIZE = 16
STEP_CAP = 400
ROOT = Path(__file__).resolve().parent.parent


def gen_workload(rng):
    """Same draws as spike/harness.py, so a seed means the same workload there and here."""
    cfg = dict(blocks=rng.randint(12, 40), seqs=rng.randint(2, 8),
               budget=rng.choice([32, 48, 64, 128]), lpt=rng.choice([0, 8, 15, 31]))
    prefixes = [[rng.randrange(1, 90) for _ in range(rng.randint(8, 80))] for _ in range(3)]
    reqs = []  # (arrival_step, prompt, priority, max_tokens)
    for _ in range(rng.randint(4, 14)):
        p = rng.choice(prefixes) + [rng.randrange(1, 90) for _ in range(rng.randint(0, 40))]
        reqs.append((rng.randint(0, 30), p, rng.randint(0, 3), rng.randint(1, 24)))
    return dict(cfg=cfg, reqs=reqs)


def gen_hybrid(rng):
    """Attention + Mamba models. Sharing-aware: requests reuse prefixes, repeat each other, or continue
    an earlier conversation (its prompt, what the reference says it generated, then more)."""
    mamba = rng.choice([32, 64])
    cfg = dict(seqs=rng.randint(2, 8), budget=rng.choice([64, 128, 256, 512]),
               lpt=rng.choice([0, 0, 0, 32, 64, 96]), mamba_block=mamba,
               ckpt_blocks=rng.choice([1, 1, 1, 0]))
    fresh = lambda lo, hi: [rng.randrange(1, 90) for _ in range(rng.randint(lo, hi))]
    prefixes = [fresh(8, 80) for _ in range(3)]
    reqs = []
    for _ in range(rng.randint(3, 10)):
        kind = rng.random()
        if reqs and kind < 0.15:
            prompt = list(rng.choice(reqs)[1])
        elif reqs and kind < 0.30:
            _, p, _, m = rng.choice(reqs)
            prompt = reference(p, m).tokens + fresh(1, 16)
        else:
            prompt = rng.choice(prefixes) + fresh(0, 40)
        reqs.append((rng.randint(0, 30), prompt[:192], rng.randint(0, 3), rng.randint(1, 96)))
    # Room for the largest request alone (attention blocks, 3 Mamba blocks, the null block), plus pressure.
    need = max((len(p) + m + 15) // 16 for _, p, _, m in reqs) + 4
    cfg["blocks"] = need + rng.randint(1, 24)
    return dict(cfg=cfg, reqs=reqs)


def make_spec(workload, policy="priority", async_sched=False, variant="stock"):
    cfg = workload["cfg"]
    return dict(
        schema=SCHEMA, engine=vllm035.ENGINE, adapter=vllm035.VERSION, harness=HARNESS, tier="fast",
        variant=variant,
        profile=dict(blocks=cfg["blocks"], block_size=cfg.get("block_size", BLOCK_SIZE), max_num_seqs=cfg["seqs"],
                     max_batched_tokens=cfg["budget"], long_prefill_threshold=cfg["lpt"],
                     policy=policy, **{"async": async_sched},
                     **{k: cfg[k] for k in ("mamba_block", "ckpt_blocks", "sliding_window", "full") if k in cfg},
                     **({"offload": {k: cfg[k] for k in ("cpu_blocks", "connector", "sync_bytes") if k in cfg}}
                        if "cpu_blocks" in cfg else {})),
        requests=[dict(id=f"r{i}", arrival_step=a, prompt=list(p), priority=pr, max_tokens=m)
                  for i, (a, p, pr, m) in enumerate(workload["reqs"])])


def gen_faithful(rng):
    """The faithful tier's own profile: few requests, mostly hybrid, unusual block sizes, small steps."""
    bs = rng.choice([3, 5, 7, 9, 12, 16])
    cfg = dict(block_size=bs, seqs=rng.randint(2, 4), budget=rng.choice([8, 12, 16, 24, 32]),
               lpt=rng.choice([0, 0, 4, 9]))
    if rng.random() < 0.8:
        cfg.update(mamba_block=bs * rng.choice([2, 3, 4]), ckpt_blocks=rng.choice([1, 1, 0]))
    fresh = lambda lo, hi: [rng.randrange(1, 90) for _ in range(rng.randint(lo, hi))]
    prefixes = [fresh(bs, 5 * bs) for _ in range(2)]
    reqs = []
    for _ in range(rng.randint(2, 5)):
        kind = rng.random()
        if reqs and kind < 0.2:
            prompt = list(rng.choice(reqs)[1])
        elif reqs and kind < 0.4:
            _, p, _, m = rng.choice(reqs)
            prompt = reference(p, m).tokens + fresh(1, bs)
        else:
            prompt = rng.choice(prefixes) + fresh(0, 2 * bs)
        reqs.append((rng.randint(0, 20), prompt[:96], rng.randint(0, 3), rng.randint(1, 24)))
    need = max((len(p) + m + bs - 1) // bs for _, p, _, m in reqs) + 6
    cfg["blocks"] = need + rng.randint(1, 16)
    return dict(cfg=cfg, reqs=reqs)


def gen_offload(rng, hybrid=False):
    """Offload on: a GPU pool that barely fits the largest request, a small host pool, and requests that
    come back to evicted prefixes, so blocks are stored, evicted, reused and loaded again. Priorities
    preempt while stores are in flight."""
    bs = BLOCK_SIZE
    cfg = dict(seqs=rng.randint(2, 6), budget=rng.choice([32, 48, 64, 128]), lpt=rng.choice([0, 0, 8, 15, 31]))
    if hybrid:
        cfg.update(mamba_block=32, ckpt_blocks=rng.choice([1, 1, 0]))
    fresh = lambda lo, hi: [rng.randrange(1, 90) for _ in range(rng.randint(lo, hi))]
    prefixes = [fresh(bs, 5 * bs) for _ in range(3)]
    reqs = []
    for _ in range(rng.randint(4, 14)):
        kind = rng.random()
        if reqs and kind < 0.25:
            prompt = list(rng.choice(reqs)[1])
        elif reqs and kind < 0.40:
            _, p, _, m = rng.choice(reqs)
            prompt = reference(p, m).tokens + fresh(1, bs)
        else:
            prompt = rng.choice(prefixes) + fresh(0, 2 * bs)
        reqs.append((rng.randint(0, 80), prompt[:128], rng.randint(0, 3), rng.randint(1, 24)))
    need = max((len(p) + m + bs - 1) // bs for _, p, _, m in reqs) + (6 if hybrid else 2)
    cfg["blocks"] = need + rng.randint(1, 12)
    cfg["cpu_blocks"] = rng.randint(4, 32)
    return dict(cfg=cfg, reqs=reqs)


def gen_offloading(rng, hybrid=False, sync=False):
    """OffloadingConnector: the `gen_offload` pressure, also with a sliding window, and with synchronous
    loads off (`sync_load_budget_bytes` 0), rationed or unlimited."""
    bs = rng.choice([4, 8, 16])
    window = 0 if hybrid or rng.random() < 0.7 else rng.choice([bs // 2 + 1, bs + 1, 3 * bs])
    cfg = dict(block_size=bs, connector="OffloadingConnector", seqs=rng.randint(2, 6),
               budget=rng.choice([32, 48, 64, 128]), lpt=rng.choice([0, 0, bs // 2, 2 * bs - 1]))
    if hybrid:  # `vllm serve` overwrites the Mamba block size with the attention one (platforms/interface.py:1204)
        cfg.update(mamba_block=bs, ckpt_blocks=rng.choice([1, 1, 0]))
    if window:
        cfg.update(sliding_window=window, full=rng.random() < 0.7)
    if sync:  # bytes per token is 4 per group here
        cfg["sync_bytes"] = rng.choice([1 << 30, 1 << 30, 8 * bs, 32 * bs])
    layers = dict(window=window, full=cfg.get("full", True), mamba=hybrid) if window else {}
    fresh = lambda lo, hi: [rng.randrange(1, 90) for _ in range(rng.randint(lo, hi))]
    prefixes = [fresh(bs, 5 * bs) for _ in range(3)]
    reqs = []
    for _ in range(rng.randint(4, 14)):
        kind = rng.random()
        if reqs and kind < 0.25:
            prompt = list(rng.choice(reqs)[1])
        elif reqs and kind < 0.40:
            _, p, _, m = rng.choice(reqs)
            prompt = reference(p, m, **layers).tokens + fresh(1, bs)
        else:
            prompt = rng.choice(prefixes) + fresh(0, 2 * bs)
        reqs.append((rng.randint(0, 80), prompt[:96], rng.randint(0, 3), rng.randint(1, 24)))
    need = max((len(p) + m + bs - 1) // bs for _, p, _, m in reqs) + (6 if hybrid else 2)
    if window and cfg["full"]:
        need += (window + 2 * cfg["budget"]) // bs + 2
    cfg["blocks"] = need + rng.randint(1, 12)
    cfg["cpu_blocks"] = rng.randint(4, 48)
    return dict(cfg=cfg, reqs=reqs)


OFFLOADING = {f"offloading{h}{y}": (lambda rng, h=h, y=y: gen_offloading(rng, bool(h), bool(y)))
              for h in ("", "-hybrid") for y in ("", "-sync")}


def gen_sliding(rng, mode):
    """A sliding-window group, alone (`swa`) or with full attention (`swa-full`) or Mamba (`swa-hybrid`).
    Varies window, block and pool size, step budget and preemption; requests share and continue prompts."""
    bs = rng.choice([4, 8, 16])
    window = rng.choice([2, bs // 2 + 1, bs, bs + 1, 2 * bs, 3 * bs + 1])
    cfg = dict(block_size=bs, sliding_window=max(2, window), full=mode == "swa-full", seqs=rng.randint(2, 6),
               budget=rng.choice([16, 32, 48, 64]), lpt=rng.choice([0, 0, bs // 2 + 1, 2 * bs - 1]))
    if mode == "swa-hybrid":
        cfg.update(mamba_block=bs * rng.choice([1, 2, 4]), ckpt_blocks=rng.choice([1, 1, 0]))
    layers = dict(window=cfg["sliding_window"], full=cfg["full"], mamba=mode == "swa-hybrid")
    fresh = lambda lo, hi: [rng.randrange(1, 90) for _ in range(rng.randint(lo, hi))]
    prefixes = [fresh(bs, 5 * bs) for _ in range(3)]
    reqs = []
    for _ in range(rng.randint(3, 10)):
        kind = rng.random()
        if reqs and kind < 0.2:
            prompt = list(rng.choice(reqs)[1])
        elif reqs and kind < 0.4:
            _, p, _, m = rng.choice(reqs)
            prompt = reference(p, m, **layers).tokens + fresh(1, bs)
        else:
            prompt = rng.choice(prefixes) + fresh(0, 2 * bs)
        reqs.append((rng.randint(0, 40), prompt[:96], rng.randint(0, 3), rng.randint(1, 48)))
    longest = max((len(p) + m + bs - 1) // bs for _, p, _, m in reqs)
    # vLLM reserves this much for one request (`SlidingWindowManager.max_admission_blocks`, two steps in
    # flight with async scheduling); it would not start with a smaller pool.
    windowed_blocks = min(longest, (cfg["sliding_window"] - 1 + 2 * cfg["budget"] + bs - 1) // bs + 1)
    need = windowed_blocks + (longest if cfg["full"] else 0) + 2 + (4 if mode == "swa-hybrid" else 0)
    cfg["blocks"] = need + rng.randint(1, 14)
    return dict(cfg=cfg, reqs=reqs)


GENERATORS = dict(swa=lambda rng: gen_sliding(rng, "swa"), attn=gen_workload,
                  **{m: (lambda rng, m=m: gen_sliding(rng, m)) for m in ("swa-full", "swa-hybrid")}, hybrid=gen_hybrid, faithful=gen_faithful, offload=gen_offload,
                  **{"offload-hybrid": lambda rng: gen_offload(rng, hybrid=True)}, **OFFLOADING)


def spec_for_seed(seed, model="attn", ctl="random", depth=2, **kw):
    spec = make_spec(GENERATORS[model](random.Random(seed)), **kw)
    if "offload" in spec["profile"]:  # the choice controller is part of the run
        spec["profile"]["offload"].update(ctl=ctl, ctl_seed=seed, depth=depth)
    return spec


def signature(v, variant):
    return [v["claim_type"], v["label"], v["check"], v["publisher_site"], variant]


def run(spec, check_addr=False, selftest=False, tier=None, trace=False, life=False):
    """Returns the RunResult dict; `violation` status means the engine disagreed with the reference.

    `tier` defaults to the spec's: fast, faithful, or paired (both, compared event by event)."""
    tier = tier or spec.get("tier", "fast")
    if tier == "paired":
        return run_paired(spec, check_addr)
    bs = spec["profile"]["block_size"]
    state_keys = {}
    prof = spec["profile"]
    layers = dict(window=prof["sliding_window"], full=prof["full"], mamba="mamba_block" in prof
                  ) if "sliding_window" in prof else {}
    ledgers, keys = build_ledger(
        [(r["id"], r["prompt"], r["max_tokens"]) for r in spec["requests"]], bs, block_key, state_keys, **layers)
    oracle = Oracle(keys, bs, state_keys)
    if trace:
        oracle.trace = []
    if life:
        oracle.life = []
    counters = Counter()
    status, exception = None, None
    try:
        _drive(spec, oracle, ledgers, counters, check_addr, selftest, tier)
    except vllm035.Unmodeled as e:
        status = f"unmodeled({e})"
    except Exception as e:
        frames = traceback.extract_tb(e.__traceback__)
        # The deepest frame in vLLM or in this package decides; a library called from one of them is not a side.
        origin = next((side for f in reversed(frames) for side, part in (("engine", "vllm"), ("harness", "idcheck"))
                       if f"{os.sep}{part}{os.sep}" in f.filename), "harness")
        status = f"{origin}-exception"
        exception = dict(type=type(e).__name__, message=str(e)[:200], origin=origin,
                         frames=[f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in frames[-6:]])
    violations = [v.to_dict() for v in oracle.violations]
    # O0: would a structural checker (uninit / stale-ref / ownership) have flagged this workload?
    o0 = any(v["level"] == "O0" for v in violations)
    if status is None:
        status = "violation" if violations else "step_cap" if counters["step_cap"] else "clean"
    result = dict(status=status, violations=violations, o0=o0, counters=dict(counters), exception=exception)
    if life:
        result["life"] = lifecycle(oracle.life, tier)
    if trace:
        result["trace"] = json.loads(json.dumps(oracle.trace))
    return result


def lifecycle(life, tier):
    """Strategy feedback from one run: the claim-lifecycle tuples (claim type, transition, generation distance,
    Pending-window length, tier), and the windows that were open: [producer, num_tokens, from step, to step],
    producer None for a store in flight."""
    features, windows, open_ = set(), [], {}
    for what, claim, step, gens, unit in life:
        if claim is None:
            if what == "store-begin":
                open_[unit] = [None, 0, step, step]
            elif what == "store-end" and unit in open_:
                windows.append([*open_.pop(unit)[:3], step])
            features.add(("copy" if unit is not None else "host", what, 0, _bucket(0), tier))
            continue
        if what == "publish":
            open_[claim] = [claim.producer, claim.num_tokens, step, step]
        elif what in ("ready", "orphan", "retract") and claim in open_:
            windows.append([*open_.pop(claim)[:3], step])
        features.add((claim.kind, what, min(gens, 3), _bucket(step - claim.step), tier))
    windows += [w[:3] + [STEP_CAP] for w in open_.values()]
    windows.sort(key=lambda w: w[2] - w[3])  # longest first
    return dict(features=sorted(features), windows=windows[:32])


def _bucket(steps):
    return steps if steps < 3 else 3 if steps < 5 else 4 if steps < 9 else 5


def divergence(fast, faithful):
    """The first event (write, read, claim, violation, sample, output) at which the tiers differ."""
    a, b = fast["trace"], faithful["trace"]
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    if i == len(a) == len(b) and fast["status"] == faithful["status"]:
        return None
    return dict(index=i, fast=a[i] if i < len(a) else None, faithful=b[i] if i < len(b) else None,
                before=a[max(0, i - 4):i], fast_status=fast["status"], faithful_status=faithful["status"],
                faithful_exception=faithful["exception"], faithful_violations=faithful["violations"][:5])


def run_paired(spec, check_addr=False):
    """Both tiers on one RunSpec. The result is the fast tier's unless their traces differ."""
    fast = run(spec, check_addr, tier="fast", trace=True)
    t0 = time.time()
    faithful = run(spec, tier="faithful", trace=True)
    secs = time.time() - t0
    diff = divergence(fast, faithful)
    result = {k: v for k, v in fast.items() if k != "trace"}
    if diff:
        result.update(status="tier-divergence", divergence=diff)
    result["faithful_secs"] = secs  # not saved in replays
    return result


def _drive(spec, oracle, ledgers, counters, check_addr, selftest, tier="fast"):
    prof = spec["profile"]
    faithful = None
    if tier == "faithful":
        from . import faithful as F  # patches vLLM's GPU worker; needs TRITON_INTERPRET=1
        oracle.__class__ = F.FaithfulOracle
        check_addr = selftest = False  # both test the fast tier's own address rebuild and storage
    s = vllm035.build(prof, spec["variant"], oracle)
    s._idcheck_profile = prof
    if tier == "faithful":
        faithful = F.FaithfulWorker(s, oracle, prof)
    hybrid_check = check_addr and "mamba_block" in prof
    if hybrid_check and os.environ.get("TRITON_INTERPRET") != "1":
        raise SystemExit("--check-addr on a hybrid model needs TRITON_INTERPRET=1")
    planner = vllm035.Planner(s, oracle, prof, check_index=hybrid_check)
    off = None
    if "offload" in prof:
        from . import offload  # fake streams under vLLM's offload worker
        if prof["offload"].get("connector") == "OffloadingConnector":
            from .offloading import Offloading
            off = Offloading(s, oracle, prof["offload"])
        else:
            off = offload.Offload(s, oracle, prof["offload"])
    requests = [(r["arrival_step"], vllm035.make_request(
        r["id"], r["prompt"], r["priority"], r["max_tokens"], i, prof["block_size"]))
        for i, r in enumerate(spec["requests"])]
    last_arrival = max((a for a, _ in requests), default=0)
    in_flight = None  # async: step k+1 is scheduled before step k's output reaches the scheduler

    def check_orphans(claims):
        for c in claims:
            if c.state != "pending":
                continue
            if planner.still_published(c):
                oracle.orphan(c)
            else:
                oracle.retract(c)

    for step in range(STEP_CAP * (3 if {"mamba_block", "offload", "sliding_window"} & set(prof) else 1)):
        oracle.step = step
        for arrival, r in requests:
            if arrival == step:
                s.add_request(r)
        if step > last_arrival and not s.has_requests() and not (off and s.connector.has_pending_push_work()):
            break
        out = s.schedule()
        plan = faithful.plan(out) if faithful else planner.plan(out)
        check_orphans(planner.take_cancelled())
        if check_addr:
            counters["addr_checked"] += len(plan.rows)
            counters["addr_mismatch"] += planner.address_mismatches(plan)
        planner.audit_claims()
        if in_flight:
            s.update_from_output(in_flight[0], in_flight[1]())
        compute = functools.partial(
            faithful.execute if faithful else worker.execute, plan,
            *(() if faithful else (oracle,)), ledgers,
            **({} if faithful else dict(corrupt=selftest and not counters["corrupted"])))
        if off:
            result = _offload_step(s, off, out, plan, compute, faithful, planner)
        else:
            if faithful:
                faithful.prepare(plan, ledgers)
            else:
                worker.prepare(plan, oracle, ledgers)
            sampled = compute()
            if out.total_num_scheduled_tokens:
                (faithful or worker).postprocess()
            result = (out, lambda sampled=sampled: vllm035.runner_output(sampled))
        if selftest and any(start for _, _, start, _, _ in plan.rows):
            counters["corrupted"] = 1
        if prof["async"]:
            in_flight = result
        else:
            s.update_from_output(result[0], result[1]())
        planner.audit_claims()
        counters["steps"] += 1
        counters["index_checked"], counters["index_mismatch"] = planner.index_checked, planner.index_mismatch
    else:
        counters["step_cap"] = 1
    if in_flight:
        s.update_from_output(in_flight[0], in_flight[1]())
    if off:
        off.timeline.drain()
        oracle.check_moved()
    planner.audit_claims()
    # Every scheduled step has executed, so a claim still pending and published can never be met.
    check_orphans(oracle.pending())
    for _, r in requests:
        oracle.check_output(r.request_id, list(r.output_token_ids),
                            ledgers[r.request_id].outputs, r.is_finished())


def _offload_step(s, off, out, plan, compute, faithful, planner):
    """One step with offload on, in `execute_model`'s order. The device work is queued; the returned function
    waits for the forward and builds the step's output, as the scheduler receives it."""
    # Zeroing, copy-on-write and the Mamba pre-copy are on the compute stream ahead of `pre_forward`, so a
    # sync load (which waits for that stream) lands after them, and a flush cannot protect their targets.
    if off.early_preemptions:  # main: ahead of the request updates and the pre-copy
        off.handle_preemptions(out.kv_connector_metadata)
    compute = _split_prepare(off, plan, compute, faithful)
    if out.has_sync_kv_loads:
        off.pre_forward(out.kv_connector_metadata, sync_loads=True)
    else:
        off.pre_forward(out.kv_connector_metadata)
    # A step with no tokens still updates worker state (finished requests, zeroing, copies).
    if faithful:
        compute = _with_tables(faithful, compute)
    else:
        # The token ids as the worker has them now, not when the forward happens to run.
        plan.rows = [(rid, SimpleNamespace(all_token_ids=list(req.all_token_ids)), *rest)
                     for rid, req, *rest in plan.rows]
    # Blocks this forward may touch, for the load-over-live-block check.
    # shortcut: attention blocks only (both tiers know these at launch); add Mamba state blocks if a
    # path ever frees a running state while its forward is queued.
    tables = faithful.tables if faithful else planner.tables
    units = {u for rid in out.num_scheduled_tokens for u, _ in tables[rid][0]}
    if "sliding_window" in off.s._idcheck_profile:
        # Blocks below the window stay in the table after the window freed them; nothing touches those.
        windowed = off.s._idcheck_profile
        computed = {rid: off.s.requests[rid].num_computed_tokens for rid in out.num_scheduled_tokens
                    if rid in off.s.requests}
        units = set()
        for rid, upto in computed.items():
            for g, table in enumerate(tables[rid][:1 + windowed["full"]]):
                first = 0 if windowed["full"] and g == 0 else max(0, upto - windowed["sliding_window"])
                units.update(u for u, _ in table[first // windowed["block_size"]:])
    op = off.launch_compute(compute, units)
    recving, meta = off.post_forward(out.finished_req_ids)
    if out.total_num_scheduled_tokens:  # a step with nothing to run returns before `sample_tokens`
        postprocess = (faithful or worker).postprocess
        off.timeline.launch("compute", lambda op: postprocess())
    else:
        off.idle()

    def output():
        off.timeline.force(op)
        result = vllm035.runner_output(op.result)
        result.kv_connector_output = KVConnectorOutput(finished_recving=recving, kv_connector_worker_meta=meta)
        return result

    return out, output


def _with_tables(faithful, run):
    """Deferred, so keep this step's view of the tables the next plan() will change."""
    held = dict(faithful.tables)

    def wrapped():
        latest, faithful.tables = faithful.tables, held
        try:
            return run()
        finally:
            faithful.tables = latest

    return wrapped


def _split_prepare(off, plan, compute, faithful):
    """Queue the step's pre-`pre_forward` compute work; return what is left for the forward."""
    oracle, ledgers = off.oracle, compute.args[-1]
    if faithful:
        run = _with_tables(faithful, functools.partial(faithful.prepare, plan, ledgers))
    else:
        run = functools.partial(worker.prepare, plan, oracle, ledgers)

    def prepare(op):
        oracle.compute_seq = op.seq
        try:
            run()
        finally:
            oracle.compute_seq = None

    off.timeline.launch("compute", prepare)
    return compute


def check_name(v):
    name = f"{v['check']}:{v['label']}" if v["label"] else v["check"]
    return f"mamba/{name}" if v["claim_type"] == "mamba_state" else name


def check_names(result):
    return sorted({check_name(v) for v in result["violations"]})


def spec_sha(spec):
    blob = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def save_replay(spec, result, out_dir=ROOT):
    path = Path(out_dir) / "replays" / f"{spec_sha(spec)}.json"
    path.parent.mkdir(exist_ok=True)
    signatures = [signature(v, spec["variant"]) for v in result["violations"]]
    result = {k: v for k, v in result.items() if k != "faithful_secs"}
    tmp = path.with_suffix(".tmp")  # a kill must not leave a row pointing at half a file
    tmp.write_text(json.dumps(dict(schema=SCHEMA, spec=spec, signatures=signatures, result=result),
                              sort_keys=True, indent=1))
    tmp.replace(path)
    return path


def load_replay(path):
    data = json.loads(Path(path).read_text())
    if data.get("schema") != SCHEMA or data["spec"].get("adapter") != vllm035.VERSION:
        raise SystemExit(f"{path}: replay schema or adapter version mismatch")
    return data
