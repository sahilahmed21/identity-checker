"""E9: independent oracle. The shadow worker computes every slot value from what it actually
read (like a real model), samples tokens from it, and a reference model computes the correct
outputs and slot values from the prompt alone. Checks:
  O1 end-to-end : engine-delivered output tokens == reference outputs (shares only the prompt)
  O2 read       : each read slot == reference ledger value for (request, position)
  O2 publish    : each advertised block == ledger values, keyed by a hash recomputed from
                  REFERENCE tokens with the original (un-injected) vLLM hash function
Usage: python e9_oracle.py N [--async] [--policy fcfs]   (env IDC_FIX / IDC_INJECT as harness)
"""
import os, random, sys, time
from collections import Counter
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import vllm.v1.core.kv_cache_utils as KU
ORIG_HBT = KU.hash_block_tokens  # captured before harness applies any injection
import harness as H
from vllm.utils.hashing import sha256
from vllm.v1.outputs import ModelRunnerOutput
from vllm.sampling_params import SamplingParams
from vllm.v1.request import Request
from vllm.v1.core.kv_cache_utils import get_block_hash, get_request_block_hasher

BS = H.BS
G = lambda tok, d: hash((d, tok))          # value written at a position
F = lambda d, v: hash((d, v, 1))           # attention digest over values read so far
SAMPLE = lambda d: 1 + d % 89


def reference(prompt, max_tokens):
    vals, d, toks = [], 0, list(prompt)
    for t in prompt:
        v = G(t, d); vals.append(v); d = F(d, v)
    outs = []
    while len(outs) < max_tokens:
        t = SAMPLE(d); outs.append(t)
        if len(outs) == max_tokens:
            break
        v = G(t, d); vals.append(v); d = F(d, v); toks.append(t)
    return outs, vals, toks


def ref_block_hashes(toks):
    out, parent = [], None
    for i in range(len(toks) // BS):
        parent = ORIG_HBT(sha256, parent, toks[i * BS:(i + 1) * BS], None)
        out.append(parent)
    return out


def run(seed, policy, async_sched, steps=400):
    spec = H.gen_workload(random.Random(seed))
    H.SHADOW.clear()
    s = H.build(spec["cfg"], policy, async_sched)
    reqs, refs, ledger_by_hash = [], {}, {}
    for i, (arr, p, prio, mt) in enumerate(spec["reqs"]):
        sp = SamplingParams(ignore_eos=True, max_tokens=mt); sp.update_from_generation_config({}, H.EOS)
        r = Request(request_id=f"r{i}", prompt_token_ids=list(p), sampling_params=sp, pooling_params=None,
                    priority=prio, arrival_time=float(i), block_hasher=get_request_block_hasher(BS, sha256))
        reqs.append((arr, r))
        outs, vals, toks = reference(p, mt)
        refs[r.request_id] = (outs, vals)
        for i_b, bh in enumerate(ref_block_hashes(toks)):
            ledger_by_hash[bh] = vals[i_b * BS:(i_b + 1) * BS]
    viol = Counter()

    def capture(out):
        return out, [(rid, s.requests[rid], s.requests[rid].num_computed_tokens - n, n,
                      list(s.kv_cache_manager.get_block_ids(rid)[0]))
                     for rid, n in out.num_scheduled_tokens.items()]

    def slot(b, pos):
        return H.SHADOW.get(b[pos // BS], [None] * BS)[pos % BS]

    def execute(cap):
        out, batch = cap
        todo = {(b[p // BS], p % BS) for _, _, st, n, b in batch for p in range(st, st + n)}
        pending, sampled = list(batch), {}
        for _ in range(len(batch) + 1):  # same-step producers before their readers
            nxt = []
            for row in pending:
                rid, req, st, n, b = row
                if any((b[p // BS], p % BS) in todo for p in range(st)) and len(nxt) < len(pending):
                    nxt.append(row); continue
                _, vals = refs[rid]; d, bad = 0, False
                for p in range(st):
                    v = slot(b, p)
                    if not bad and (p >= len(vals) or v != vals[p]):
                        viol["O2-read-" + ("uninit" if v is None else "wrong-history")] += 1; bad = True
                    d = F(d, v)
                known = len(req.all_token_ids)
                toks = list(req.all_token_ids[:st + n]) + [-1] * max(0, st + n - known)
                for p in range(st, st + n):
                    v = G(toks[p], d); H.SHADOW.setdefault(b[p // BS], [None] * BS)[p % BS] = v
                    todo.discard((b[p // BS], p % BS)); d = F(d, v)
                sampled[rid] = [SAMPLE(d)] if st + n >= known else []
            pending = nxt
            if not pending:
                break
        ids = [x[0] for x in batch]
        return ModelRunnerOutput(req_ids=ids, sampled_token_ids=[sampled[i] for i in ids],
                                 logprobs=None, prompt_logprobs_dict={}, pooler_output=[])

    def publish_check():
        for blk in s.kv_cache_manager.block_pool.blocks:
            if blk.block_hash is None or blk.is_null:
                continue
            exp = ledger_by_hash.get(get_block_hash(blk.block_hash))
            got = H.SHADOW.get(blk.block_id, [None] * BS)
            if exp is None:
                viol["O2-publish-unknown-key"] += 1  # key no reference history maps to
            elif got != exp:
                viol["O2-publish-" + ("uninit" if None in got else "wrong-history")] += 1

    prev = None
    for step in range(steps):
        for t, r in [x for x in reqs if x[0] == step]:
            s.add_request(r)
        if step > 30 and not s.has_requests() and prev is None:
            break
        cap = capture(s.schedule())
        if async_sched:
            if prev is not None:
                s.update_from_output(prev[0][0], prev[1])
            prev = (cap, execute(cap))
        else:
            s.update_from_output(cap[0], execute(cap))
        publish_check()
    if prev is not None:
        s.update_from_output(prev[0][0], prev[1])
    for _, r in reqs:
        got, exp = list(r.output_token_ids), refs[r.request_id][0]
        if got != exp[:len(got)] or (r.is_finished() and got != exp):
            viol["O1-output-mismatch"] += 1
    return viol


if __name__ == "__main__":
    n = int(sys.argv[1]); asy = "--async" in sys.argv
    pol = sys.argv[sys.argv.index("--policy") + 1] if "--policy" in sys.argv else "priority"
    seed0 = int(os.environ.get("SEED0", 0))
    t0, w = time.time(), Counter()
    for seed in range(seed0, seed0 + n):
        for k in run(seed, pol, asy):
            w[k] += 1
    print(f"E9 fix={os.environ.get('IDC_FIX','0')} inject={os.environ.get('IDC_INJECT','-')} policy={pol} "
          f"async={asy} workloads={n} workloads_by_check={dict(w)} secs={time.time()-t0:.0f}")
