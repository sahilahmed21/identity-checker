"""Greedy shrinker (from spike E4) that keeps the same violation signature."""
import copy

from .run import run, signature


def size(spec):
    reqs = spec["requests"]
    return len(reqs), sum(len(r["prompt"]) + r["max_tokens"] for r in reqs), spec["profile"]["blocks"]


def candidates(spec):
    reqs = spec["requests"]

    def edit(i, **kw):
        c = copy.deepcopy(spec)
        c["requests"][i].update(kw)
        return c

    for i in range(len(reqs)):
        c = copy.deepcopy(spec)
        c["requests"].pop(i)
        yield c
    for i, r in enumerate(reqs):
        p = r["prompt"]
        for cut in (len(p) // 2, len(p) - 16, len(p) - 1):
            if 0 < cut < len(p):
                yield edit(i, prompt=p[:cut])
        if r["max_tokens"] > 1:
            yield edit(i, max_tokens=max(1, r["max_tokens"] // 2))
        if r["arrival_step"] > 0:
            yield edit(i, arrival_step=r["arrival_step"] // 2)
    if spec["profile"]["blocks"] > 4:
        c = copy.deepcopy(spec)
        c["profile"]["blocks"] -= 1
        yield c


def has_signature(spec, target):
    return any(signature(v, spec["variant"]) == target for v in run(spec)["violations"])


def shrink(spec, target):
    if not has_signature(spec, target):
        raise SystemExit(f"signature does not reproduce: {target}")
    runs, progress = 0, True
    while progress:
        progress = False
        for c in candidates(spec):
            runs += 1
            if has_signature(c, target):
                spec, progress = c, True
                break
    return spec, runs
