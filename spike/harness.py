"""Spike: history-identity checker driving the real vLLM v1 scheduler on CPU.

Every KV slot holds a hash of the token history it represents instead of a tensor.
Before each step we check every slot a request will read (positions < num_computed)
holds exactly hash(request tokens[:pos+1]). Two checks are compared:
  identity : slot == expected history hash            (this project)
  init     : slot was written since block allocation  (KVGuard-style baseline)
"""

import argparse, os, random, sys, time
from collections import Counter

import torch
from vllm.config import CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import get_block_hash, get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
sys.path.insert(0, os.path.expanduser('~/idc/vllm-src'))
from tests.v1.core.utils import new_kv_cache_group  # vLLM's own test helper
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

BS = 16
EOS = 50256
init_none_hash(sha256)

# --- shadow memory: block_id -> list of BS slots (history hash or None) ---------
SHADOW: dict[int, list] = {}
_orig_get_new = BlockPool.get_new_blocks


def _get_new_blocks(self, n):
    blocks = _orig_get_new(self, n)
    for b in blocks:  # fresh allocation: contents are undefined (init check resets here)
        SHADOW[b.block_id] = [None] * BS
    return blocks


BlockPool.get_new_blocks = _get_new_blocks

if os.environ.get("IDC_FIX") == "1":
    # Equivalent of upstream PR #73405 (merged 2026-12-16, after 0.35.0): on preemption,
    # drop prefix-cache hashes for blocks past what was actually computed.
    _orig_preempt = Scheduler._preempt_request

    def _fixed_preempt(self, request, *a, **k):
        for m in self.kv_cache_manager.coordinator.single_type_managers:
            ids = {b.block_id for b in m.req_to_blocks.get(request.request_id, ())
                   if b.block_hash is not None
                   and (b.block_hash_num_tokens or 0) > request.num_computed_tokens}
            m.block_pool.evict_blocks(ids)
        return _orig_preempt(self, request, *a, **k)

    Scheduler._preempt_request = _fixed_preempt

if os.environ.get("IDC_INJECT") == "keycollide":
    # Injected cache-key bug: block hash ignores its parent, so equal blocks after
    # different prefixes collide (the class of LMCache #4086 / provenance-blind reuse).
    import vllm.v1.core.kv_cache_utils as KU
    _orig_hbt = KU.hash_block_tokens
    KU.hash_block_tokens = lambda fn, parent, toks, extra=None: _orig_hbt(fn, None, toks, extra)

CORRUPT = os.environ.get("IDC_SELFTEST") == "1"  # flip one written slot: checker must fire


_MC = None


def build(cfg, policy, async_sched):
    global _MC  # built once: each ModelConfig hits the HF Hub (rate-limited)
    mc = _MC = _MC or ModelConfig(model="facebook/opt-125m", dtype="float16", seed=0,
                                  skip_tokenizer_init=True, max_model_len=2048)
    sc = SchedulerConfig(max_num_seqs=cfg["seqs"], max_num_batched_tokens=cfg["budget"],
                         max_model_len=2048, long_prefill_token_threshold=cfg["lpt"],
                         enable_chunked_prefill=True, is_encoder_decoder=False,
                         policy=policy, watermark=0.0, async_scheduling=async_sched)
    cc = CacheConfig(block_size=BS, gpu_memory_utilization=0.9, cache_dtype="auto",
                     enable_prefix_caching=True)
    vc = VllmConfig(scheduler_config=sc, model_config=mc, cache_config=cc,
                    parallel_config=ParallelConfig())
    spec = AttentionSpec(block_size=BS, num_kv_heads=1, head_size=1, dtype=torch.float32)
    kc = KVCacheConfig(num_blocks=cfg["blocks"], kv_cache_tensors=[],
                       kv_cache_groups=[new_kv_cache_group(["layer"], spec)])
    cc.num_gpu_blocks = cfg["blocks"]
    cls = Scheduler
    if async_sched:
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler as cls
    return cls(vllm_config=vc, kv_cache_config=kc, block_size=BS, collect_stats=False,
               structured_output_manager=StructuredOutputManager(vc))


def hist(tokens):
    h, out = 0, []
    for t in tokens:
        h = hash((h, t))
        out.append(h)
    return out


def gen_workload(rng):
    cfg = dict(blocks=rng.randint(12, 40), seqs=rng.randint(2, 8),
               budget=rng.choice([32, 48, 64, 128]), lpt=rng.choice([0, 8, 15, 31]))
    prefixes = [[rng.randrange(1, 90) for _ in range(rng.randint(8, 80))] for _ in range(3)]
    reqs = []  # (arrival_step, prompt, priority, max_tokens)
    for i in range(rng.randint(4, 14)):
        p = rng.choice(prefixes) + [rng.randrange(1, 90) for _ in range(rng.randint(0, 40))]
        reqs.append((rng.randint(0, 30), p, rng.randint(0, 3), rng.randint(1, 24)))
    return dict(cfg=cfg, reqs=reqs)


def run_workload(seed, policy="priority", async_sched=False, steps=400, spec=None):
    spec = spec or gen_workload(random.Random(seed))
    SHADOW.clear()
    cfg = spec["cfg"]
    s = build(cfg, policy, async_sched)
    pending = []
    for i, (arr, p, prio, mt) in enumerate(spec["reqs"]):
        sp = SamplingParams(ignore_eos=True, max_tokens=mt)
        sp.update_from_generation_config({}, EOS)
        r = Request(request_id=f"r{i}", prompt_token_ids=list(p), sampling_params=sp,
                    pooling_params=None, priority=prio,
                    arrival_time=float(i), block_hasher=get_request_block_hasher(BS, sha256))
        pending.append((arr, r))
    viol = []  # (kind, req, pos)

    def capture(out):  # what the worker receives at schedule time
        # shortcut: block table read from the manager, not rebuilt from SchedulerOutput
        return out, [(rid, s.requests[rid], s.requests[rid].num_computed_tokens - n, n,
                      list(s.kv_cache_manager.get_block_ids(rid)[0]))
                     for rid, n in out.num_scheduled_tokens.items()]

    def execute(cap, step):
        out, batch = cap
        rows = []
        for rid, req, start, n, blocks in batch:
            known = len(req.all_token_ids)
            toks = list(req.all_token_ids[:start + n])
            toks += [-1] * (start + n - len(toks))  # token not known yet (async discard case)
            rows.append((rid, start, n, hist(toks), blocks, known))
        # Each layer writes the whole batch's new KV before attention reads it, so a
        # request may read a block another request fills in the same step: writes first.
        for rid, start, n, Hh, blocks, _ in rows:
            for pos in range(start, start + n):
                SHADOW.setdefault(blocks[pos // BS], [None] * BS)[pos % BS] = Hh[pos]
            if CORRUPT and step == 5 and start + n > 1:
                SHADOW[blocks[0]][0] = 12345
        sampled = {}
        for rid, start, n, Hh, blocks, known in rows:
            for pos in range(start):
                slot = SHADOW.get(blocks[pos // BS], [None] * BS)[pos % BS]
                if slot != Hh[pos]:
                    viol.append(("uninit" if slot is None else "wrong-history", rid, pos))
                    break
            sampled[rid] = [1 + (Hh[-1] % 89)] if start + n >= known else []
        ids = [b[0] for b in batch]
        return ModelRunnerOutput(req_ids=ids, sampled_token_ids=[sampled[i] for i in ids],
                                 logprobs=None, prompt_logprobs_dict={}, pooler_output=[])

    expect = {}  # vLLM block hash -> the history hashes its slots must hold

    def publish_check():
        # Publish-time check: every block the prefix cache advertises must already hold
        # the history its hash claims, whether or not anyone reads it later.
        for req in s.requests.values():
            Hh = hist(req.all_token_ids)
            for i, bh in enumerate(req.block_hashes):
                if (i + 1) * BS <= len(Hh):
                    expect[bh] = Hh[i * BS:(i + 1) * BS]
        for b in s.kv_cache_manager.block_pool.blocks:
            if b.block_hash is None or b.is_null:
                continue
            exp = expect.get(get_block_hash(b.block_hash))
            got = SHADOW.get(b.block_id, [None] * BS)
            if exp is not None and got != exp:
                viol.append(("pub-uninit" if None in got else "pub-wrong-history", b.block_id, 0))

    prev = None  # async: step k+1 is scheduled before step k's output reaches the scheduler
    for step in range(steps):
        for t, r in [x for x in pending if x[0] == step]:
            s.add_request(r)
        if step > 30 and not s.has_requests() and prev is None:
            break
        cap = capture(s.schedule())
        if async_sched:
            if prev is not None:
                s.update_from_output(prev[0][0], prev[1])
            prev = (cap, execute(cap, step))
        else:
            s.update_from_output(cap[0], execute(cap, step))
        publish_check()
    if prev is not None:
        s.update_from_output(prev[0][0], prev[1])
    return viol, cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=1000)
    ap.add_argument("--policy", default="priority")
    ap.add_argument("--async", dest="async_sched", action="store_true")
    ap.add_argument("--seed0", type=int, default=0)
    a = ap.parse_args()
    t0, bad, kinds, first = time.time(), 0, Counter(), None
    bad_read = bad_pub = 0
    for seed in range(a.seed0, a.seed0 + a.n):
        v, cfg = run_workload(seed, a.policy, a.async_sched)
        bad_read += any(not k.startswith("pub-") for k, _, _ in v)
        bad_pub += any(k.startswith("pub-") for k, _, _ in v)
        if v:
            bad += 1
            kinds.update(k for k, _, _ in v)
            first = first or (seed, v[0], cfg)
    print(f"fix={os.environ.get('IDC_FIX','0')} policy={a.policy} async={a.async_sched} "
          f"workloads={a.n} with_violation={bad} at_read={bad_read} at_publish={bad_pub} kinds={dict(kinds)} "
          f"first={first} secs={time.time()-t0:.0f}")
