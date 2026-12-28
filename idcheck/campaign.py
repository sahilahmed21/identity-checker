"""Coordinator: a fork-after-import worker pool (E6), results in campaigns.db, resumable."""
import ctypes
import gc
import json
import multiprocessing as mp
import os
import random
import signal
import time
from collections import Counter, deque
from multiprocessing.connection import wait

import torch

from . import store, strategies
from .adapters import vllm035
from .run import HARNESS, ROOT, check_names, run, save_replay, signature, spec_for_seed, spec_sha

MIN_AVAILABLE_MB = 700
BENIGN = ("clean", "step_cap")


def _failed(status, kind, message):
    origin = "harness"
    return dict(status=status, violations=[], o0=False, counters={},
                exception=dict(type=kind, message=message[:200], origin=origin, frames=[]))


def _work(conn, check_addr, selftest, life):
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: no orphans after `kill -9`
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    while True:
        try:
            spec = conn.recv()
        except EOFError:
            return
        t = time.time()
        try:
            res = run(spec, check_addr, selftest, life=life)
        except Exception as e:  # outside the run's own try: the reference side or the oracle
            res = _failed("harness-exception", type(e).__name__, str(e))
        conn.send((res, time.time() - t))


class Worker:
    def __init__(self, args):
        self.conn, child = mp.Pipe()
        self.proc = mp.get_context("fork").Process(target=_work, args=(child, *args), daemon=True)
        self.proc.start()
        child.close()
        self.task = self.since = None

    def send(self, task):
        self.task, self.since = task, time.time()
        try:
            self.conn.send(task["spec"])
        except OSError:
            pass  # it is dead; the next wait() reports that

    def kill(self):
        self.proc.kill()
        self.proc.join()
        self.conn.close()


def _proc_kb(path, key):
    with open(path) as f:
        return next(int(line.split()[1]) for line in f if line.startswith(key))


def memory_mb(workers):
    pss = lambda pid: _proc_kb(f"/proc/{pid}/smaps_rollup", "Pss:") // 1024
    return dict(parent_pss=pss(os.getpid()), worker_pss=[pss(w.proc.pid) for w in workers],
                available=_proc_kb("/proc/meminfo", "MemAvailable:") // 1024)


def campaign(n=0, policy="priority", async_sched=False, variant="stock", seed0=0,
             check_addr=False, selftest=False, out_dir=ROOT, model="attn", seconds=0,
             tier="fast", faithful_share=0.0, sample=0.01, ctl="random", depth=2,
             workers=1, timeout=120, resume=None, cid=None, strategy="random", on_start=None, on_result=None):
    """`n` seeds of `model` in `tier`. With `faithful_share`, the tier router also sends every fast
    finding and a `sample` of clean fast runs to both tiers, and spends that share of the wall clock
    on the faithful tier's own generator profile. The reruns are on top of the share: the faithful tier
    is far slower, and counting them would leave its own profile almost nothing.

    `resume` takes a campaign id: its stored parameters are used and only unrecorded seeds run.
    `strategy` is a name in `strategies.STRATEGIES`. `on_result(spec, result, at)` sees every recorded run."""
    db = store.connect(os.path.join(out_dir, "campaigns.db"))
    params = dict(n=n, policy=policy, async_sched=async_sched, variant=variant, seed0=seed0,
                  check_addr=check_addr, selftest=selftest, model=model, tier=tier,
                  faithful_share=faithful_share, sample=sample, ctl=ctl, depth=depth, strategy=strategy)
    if resume:
        row = db.execute("SELECT params, adapter, harness FROM campaigns WHERE id = ?", (resume,)).fetchone()
        if not row or row[1:] != (vllm035.VERSION, HARNESS):
            raise SystemExit(f"{resume}: no such campaign, or it was run by another adapter or harness version")
        cid, params = resume, json.loads(row[0])
    p = params
    n, seed0, model, tier, variant = p["n"], p["seed0"], p["model"], p["tier"], p["variant"]
    share, selftest = p["faithful_share"], p["selftest"]
    if p["check_addr"] and tier != "faithful" and "hybrid" in model and os.environ.get("TRITON_INTERPRET") != "1":
        raise SystemExit("--check-addr on a hybrid model needs TRITON_INTERPRET=1")
    strategy = strategies.STRATEGIES[p.get("strategy", "random")](
        model, policy=p["policy"], async_sched=p["async_sched"], variant=variant, ctl=p["ctl"], depth=p["depth"])
    if share and strategy.feedback:
        raise SystemExit("--faithful-share reruns a seed, which only a strategy without feedback can rebuild")
    if not resume:
        cid = cid or f"{model}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        with db:
            db.execute("INSERT INTO campaigns VALUES(?,?,?,?,?,?,?)",
                       (cid, time.time(), vllm035.ENGINE, vllm035.VERSION, HARNESS, json.dumps(p), "running"))
    if on_start:
        on_start(cid)

    done = {s for s, in db.execute("SELECT seed FROM runs WHERE campaign = ? AND why = ''", (cid,))}
    primary = (s for s in range(seed0, seed0 + n) if s not in done)
    seen = set(db.execute("SELECT tier, signature FROM findings WHERE campaign = ?", (cid,)))
    own = db.execute("SELECT coalesce(max(seed) + 1, ?) FROM runs WHERE campaign = ? AND why = 'own-profile'",
                     (seed0, cid)).fetchone()[0]

    def follow_up(seed, status):
        """The router's extra paired run of a fast seed, if it gets one."""
        why = "finding" if status not in BENIGN else (
            "sample" if random.Random(f"sample-{seed}").random() < p["sample"] else None)
        return why and dict(seed=seed, model=model, tier="paired", why=why)

    corpus = {slot: dict(json.loads(spec_features), slot=slot) for slot, spec_features in db.execute(
        "SELECT slot, entry FROM corpus WHERE campaign = ? ORDER BY slot", (cid,))}
    seen_features = {tuple(f) for e in corpus.values() for f in e["features"]}

    queue = deque()  # router reruns and retries; they go before new seeds
    if share:  # reruns a killed campaign still owed
        owed = db.execute("SELECT seed, status FROM runs WHERE campaign = ? AND why = '' AND seed NOT IN "
                          "(SELECT seed FROM runs WHERE campaign = ? AND why IN ('finding', 'sample'))", (cid, cid))
        queue.extend(filter(None, (follow_up(*row) for row in owed)))

    t0, own_secs, last_commit, last_check = time.time(), 0.0, time.time(), 0.0
    recorded, deaths, pool, memory, stopped = 0, 0, [], {}, False
    runs_rows, finding_rows, corpus_rows = [], [], []

    def commit():
        nonlocal last_commit
        with db:  # one transaction: a kill loses whole batches, which resume runs again
            db.executemany(store.RUN_SQL, runs_rows)
            db.executemany(store.FINDING_SQL, finding_rows)
            db.executemany(store.CORPUS_SQL, corpus_rows)
        corpus_rows.clear()
        runs_rows.clear()
        finding_rows.clear()
        last_commit = time.time()

    def next_task():
        nonlocal own, stopped
        stopped = stopped or bool(seconds and time.time() - t0 >= seconds)
        if queue:
            task = queue.popleft()
        elif stopped:
            return None
        else:
            busy_own = sum(1 for w in pool if w.task and w.task["why"] == "own-profile")
            own_due = share and own_secs < share * (time.time() - t0) * workers and busy_own < max(1, share * workers)
            seed = None if own_due else next(primary, None)
            if seed is not None:
                task = dict(seed=seed, model=model, tier=tier, why="")
            elif share and own_secs < share * (time.time() - t0) * workers:
                task, own = dict(seed=own, model="faithful", tier="paired", why="own-profile"), own + 1
            else:
                return None
        if "spec" not in task:
            if task["why"] == "own-profile":
                spec = spec_for_seed(task["seed"], model="faithful", policy=p["policy"],
                                     async_sched=p["async_sched"], variant=variant)
            else:
                spec = strategy.next(task["seed"], corpus=list(corpus.values()), feedback=seen_features)
            task["spec"] = dict(spec, tier=task["tier"])
        return task

    def record(task, res, secs):
        nonlocal recorded, own_secs
        spec, seed, run_tier = task["spec"], task["seed"], task["tier"]
        faithful_secs = res.pop("faithful_secs", secs if run_tier == "faithful" else 0.0)
        names, status, replay = check_names(res), res["status"], None
        life = res.pop("life", None)
        if strategy.feedback and life is not None:
            features = {tuple(f) for f in life["features"]} | {("check", n) for n in names}
            entry = dict(seed=seed, spec=spec, features=sorted(features, key=repr), windows=life["windows"])
            slot = strategy.keep(entry, corpus, seen_features)
            seen_features.update(features)
            if slot is not None:
                corpus[slot] = dict(entry, slot=slot)
                corpus_rows.append((cid, slot, json.dumps(entry)))
        if on_result:
            on_result(spec, res, time.time())
        sigs = [signature(v, variant) for v in res["violations"]] or [[status]]
        keys = {(run_tier, store.signature_key(s)) for s in sigs}
        if status == "tier-divergence":  # never deduplicated or dropped
            replay = save_replay(spec, res, out_dir).name
        elif status not in BENIGN and not selftest and keys - seen:
            replay = save_replay(spec, res, out_dir).name
        if status not in BENIGN and not selftest:
            seen.update(keys)
            finding_rows.extend((cid, run_tier, key, seed, replay) for _, key in sorted(keys))
        extra = {k: v for k, v in res["counters"].items() if k.startswith(("index_", "addr_")) and v}
        extra.update({k: res[k] for k in ("o0", "exception") if res.get(k)})
        if faithful_secs:
            extra["faithful_secs"] = round(faithful_secs, 2)
        if status == "tier-divergence":
            extra["divergence"] = {k: res["divergence"][k] for k in (
                "index", "fast", "faithful", "fast_status", "faithful_status")}
        runs_rows.append((cid, seed, task["model"], task["why"], 0, spec_sha(spec), run_tier, status,
                          ",".join(names), replay, round(secs, 4), time.time(), json.dumps(extra)))
        recorded += 1
        if task["why"] == "own-profile":
            own_secs += secs
        elif share and not task["why"] and (extra_task := follow_up(seed, status)):
            queue.append(extra_task)

    torch.set_num_threads(1)  # no thread pool to fork over, and one core per worker
    # Build what every run needs before forking, so workers share the pages (E6).
    run(dict(spec_for_seed(0), tier="fast"))
    if tier != "fast" or share:
        from . import faithful  # noqa: F401
    if "offload" in model:
        from . import offload, offloading  # noqa: F401
    gc.freeze()
    args = (p["check_addr"], selftest, strategy.feedback)
    try:
        pool.extend(Worker(args) for _ in range(workers))
        while True:
            for w in pool:
                if w.task is None and (task := next_task()):
                    w.send(task)
            busy = [w for w in pool if w.task]
            if not busy:
                break
            ready = wait([w.conn for w in busy], timeout=0.2)
            now = time.time()
            for i, w in enumerate(pool):
                if not w.task:
                    continue
                if w.conn in ready:
                    task = w.task
                    try:
                        res, secs = w.conn.recv()
                    except (EOFError, OSError):  # died mid-run: retry once, then it is a failure
                        deaths += 1
                        w.kill()
                        task["deaths"] = task.get("deaths", 0) + 1
                        if task["deaths"] < 2:
                            queue.appendleft(task)
                        else:
                            record(task, _failed("harness-exception", "WorkerDied", f"exit {w.proc.exitcode}"),
                                   now - w.since)
                        pool[i] = Worker(args)
                        continue
                    w.task = None
                    record(task, res, secs)
                elif now - w.since > timeout:
                    w.kill()
                    record(w.task, _failed("harness-timeout", "Timeout", f"over {timeout} s"), now - w.since)
                    pool[i] = Worker(args)
            if len(runs_rows) >= 500 or now - last_commit >= 0.5:
                commit()
            if now - last_check >= 2:
                last_check, memory = now, memory_mb(pool)
                if memory["available"] < MIN_AVAILABLE_MB:
                    raise SystemExit(f"{cid}: under {MIN_AVAILABLE_MB} MB free; resume with fewer --workers")
        elapsed = time.time() - t0
        memory = memory_mb(pool)
    finally:
        commit()
        for w in pool:
            w.kill()
        gc.unfreeze()
    recorded_primary = db.execute("SELECT count(*) FROM runs WHERE campaign = ? AND why = ''", (cid,)).fetchone()[0]
    if recorded_primary >= n:
        with db:
            db.execute("UPDATE campaigns SET status = 'done' WHERE id = ?", (cid,))
    out = dict(campaign=cid, **summary(db, cid, p), workers=workers, ran=recorded, worker_deaths=deaths,
               secs=round(elapsed), runs_per_sec=round(recorded / elapsed, 1), memory_mb=memory,
               own_profile_secs=round(own_secs, 1), strategy=p.get("strategy", "random"), corpus=len(corpus),
               started=t0)
    db.close()
    return out


def summary(db, cid, p):
    """Over every recorded run of the campaign, so a resumed campaign reports the whole of it."""
    by_check, statuses, routed, counters, mamba, first, divergences = (
        Counter(), Counter(), Counter(), Counter(), Counter(), {}, [])
    created = db.execute("SELECT created_at FROM campaigns WHERE id = ?", (cid,)).fetchone()[0]
    faithful_secs = 0.0
    for seed, model, why, tier, status, names, replay, at, extra in db.execute(
            "SELECT seed, model, why, tier, status, checks, replay, at, extra FROM runs "
            "WHERE campaign = ? ORDER BY at", (cid,)):
        extra, names = json.loads(extra), [x for x in names.split(",") if x]
        routed[why or tier] += 1
        statuses[status] += 1
        by_check.update(names)
        counters.update({k: v for k, v in extra.items() if k.startswith(("index_", "addr_"))})
        faithful_secs += extra.get("faithful_secs", 0.0)
        for name in names:
            first.setdefault(name, dict(seed=seed, index=seed - p["seed0"], secs=round(at - created, 1)))
        if any(x.startswith("mamba/") and x.endswith("wrong-history") for x in names):
            mamba["wrong_history"] += 1
            mamba["o0_silent"] += not extra.get("o0")
            mamba["with_o1"] += "output-mismatch" in names
        if status == "tier-divergence":
            divergences.append(dict(seed=seed, model=model, replay=replay, **extra["divergence"]))
    return dict(model=p["model"], variant=p["variant"], policy=p["policy"], **{"async": p["async_sched"]},
                seed0=p["seed0"], **(dict(ctl=p["ctl"], depth=p["depth"]) if p["model"].startswith("offload") else {}),
                tier=p["tier"], workloads=routed[p["tier"]], routed=dict(routed),
                faithful_secs=round(faithful_secs, 1), divergences=len(divergences),
                first_divergences=divergences[:5], workloads_by_check=dict(by_check), statuses=dict(statuses),
                first=first, mamba_wrong_history=dict(mamba), index_checked=counters["index_checked"],
                index_mismatch=counters["index_mismatch"], addr_checked=counters["addr_checked"],
                addr_mismatch=counters["addr_mismatch"])
