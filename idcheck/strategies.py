"""Search strategies (architecture v2 §5). Each is `next(seed, corpus, feedback) -> RunSpec`.

A strategy only chooses RunSpecs; the oracle judges them as it judges any other. `corpus` is the kept runs
(spec, lifecycle features, open windows), `feedback` the set of features seen so far. Nothing else carries
over, so resume rebuilds a strategy from the stored corpus. The seed fixes every draw.
"""
import random
from collections import Counter

from .model import reference
from .run import GENERATORS, make_spec, spec_for_seed

MAX_REQUESTS = 16
MAX_PROMPT = 192


class Random:
    """The required baseline: the profile generator, unchanged."""
    feedback = False  # wants lifecycle feedback and a corpus

    def __init__(self, model="attn", **spec_args):
        self.model, self.spec_args = model, spec_args

    def fresh(self, seed, **kw):
        return spec_for_seed(seed, model=self.model, **dict(self.spec_args, **kw))

    def next(self, seed, corpus=(), feedback=frozenset()):
        return self.fresh(seed)


class PCT(Random):
    """Orders over the HB graph. P4 (offload): the PCT controller, depth 1-3. P2 (no offload): the only choice
    vLLM leaves is whether the scheduler runs a step ahead, so that is drawn too."""

    def next(self, seed, corpus=(), feedback=frozenset()):
        rng = random.Random(f"pct-{seed}")
        if self.model.startswith("offload"):
            return self.fresh(seed, ctl="pct", depth=rng.randint(1, 3))
        return self.fresh(seed, async_sched=rng.random() < 0.5)


# --- RunSpec edits -------------------------------------------------------------------------
def _need(requests, bs):
    return max((len(r["prompt"]) + r["max_tokens"] + bs - 1) // bs for r in requests)


def refit(base, requests, seed):
    """`base` with other requests. The pool keeps `base`'s room beyond its largest request, so it stays a
    configuration its generator could have made."""
    prof = dict(base["profile"])
    bs = prof["block_size"]
    requests = [dict(r, id=f"r{i}", prompt=r["prompt"][:MAX_PROMPT]) for i, r in enumerate(requests)]
    delta = _need(requests, bs) - _need(base["requests"], bs)
    # A sliding-window pool also depends on the step budget, so it never shrinks here.
    prof["blocks"] += max(0, delta) if "sliding_window" in prof else delta
    if "offload" in prof:
        prof["offload"] = dict(prof["offload"], ctl_seed=seed)
    return dict(base, profile=prof, requests=requests)


def _tokens(rng, lo, hi):
    return [rng.randrange(1, 90) for _ in range(rng.randint(lo, hi))]


def mutate(rng, spec, donor, seed):
    """1-3 small edits of the request list, one of them possibly taken from `donor`."""
    bs = spec["profile"]["block_size"]
    reqs = [dict(r) for r in spec["requests"]]
    for _ in range(rng.randint(1, 3)):
        r = rng.choice(reqs)
        op = rng.choice(("arrive", "priority", "length", "clone", "drop", "splice", "cut", "grow"))
        if op == "arrive":
            r["arrival_step"] = max(0, r["arrival_step"] + rng.randint(-8, 8))
        elif op == "priority":
            r["priority"] = rng.randint(0, 3)
        elif op == "length":
            r["max_tokens"] = rng.randint(1, 48)
        elif op == "clone" and len(reqs) < MAX_REQUESTS:
            reqs.append(dict(r, arrival_step=r["arrival_step"] + rng.randint(0, 20), priority=rng.randint(0, 3)))
        elif op == "drop" and len(reqs) > 2:
            reqs.remove(r)
        elif op == "splice" and len(reqs) < MAX_REQUESTS:
            reqs.append(dict(rng.choice(donor["requests"])))
        elif op == "cut":
            r["prompt"] = r["prompt"][:rng.randint(1, len(r["prompt"]))]
        elif op == "grow":
            r["prompt"] = r["prompt"] + _tokens(rng, 1, 2 * bs)
    return refit(spec, reqs, seed)


class Novelty(Random):
    """Keep runs that show a new claim-lifecycle tuple; mutate them, rare tuples first."""
    feedback = True

    def keep(self, entry, corpus, seen):
        return len(corpus) if set(map(tuple, entry["features"])) - seen else None

    def next(self, seed, corpus=(), feedback=frozenset()):
        rng = random.Random(f"novelty-{seed}")
        if not corpus or rng.random() < 0.5:
            return self.fresh(seed)
        count = Counter(tuple(f) for e in corpus for f in e["features"])
        parent = rng.choices(corpus, [sum(1 / count[tuple(f)] for f in e["features"]) for e in corpus])[0]
        return mutate(rng, parent["spec"], rng.choice(corpus)["spec"], seed)


class _Windows(Random):
    """Mutates recent runs that had a claim Pending or a copy in flight (the last 64 of them). Larger specs are
    not kept as parents: each edit appends requests, so mutants of mutants only grow."""
    feedback = True
    claims_only = False

    def keep(self, entry, corpus, seen):
        small = len(entry["spec"]["requests"]) <= 12
        return entry["seed"] % 64 if small and self._windows(entry) else None

    def _windows(self, entry):
        return [w for w in entry["windows"] if w[0] is not None or not self.claims_only]

    def next(self, seed, corpus=(), feedback=frozenset()):
        rng = random.Random(f"{type(self).__name__}-{seed}")
        if not corpus or rng.random() < 0.5:
            return self.fresh(seed)
        entry = rng.choice(corpus)
        windows = self._windows(entry)
        window = rng.choices(windows, [1 + w[3] - w[2] for w in windows])[0]
        return refit(entry["spec"], self.edit(rng, entry["spec"], window), seed)


class Dependency(_Windows):
    """New requests that share the prefix a Pending or Ready claim covers, arriving around its window."""
    claims_only = True

    def edit(self, rng, spec, window):
        producer, num_tokens, start, end = window
        bs = spec["profile"]["block_size"]
        reqs = [dict(r) for r in spec["requests"]]
        source = next(r for r in reqs if r["id"] == producer)
        history = reference(source["prompt"], source["max_tokens"]).tokens[:num_tokens]
        for _ in range(rng.randint(1, 3)):
            if len(reqs) >= MAX_REQUESTS:
                reqs.remove(rng.choice([r for r in reqs if r["id"] != producer]))
            reqs.append(dict(id="new", prompt=history + _tokens(rng, 0, 2 * bs), priority=rng.randint(0, 3),
                             arrival_step=rng.randint(start, min(end, start + 30) + 2),
                             max_tokens=rng.randint(1, 24)))
        return reqs


class Conflict(_Windows):
    """A large higher-priority request arrives while a claim is Pending, to preempt its producer, or while a
    copy is in flight, to reuse its block. (The driver has no aborts.)"""

    def edit(self, rng, spec, window):
        producer, _, start, end = window
        reqs = [dict(r) for r in spec["requests"]]
        for r in reqs:
            if r["id"] == producer:
                r["priority"] = 3
        longest = max(reqs, key=lambda r: len(r["prompt"]) + r["max_tokens"])
        if len(reqs) >= MAX_REQUESTS:
            reqs.remove(rng.choice([r for r in reqs if r["id"] not in (producer, longest["id"])]))
        bs = spec["profile"]["block_size"]
        size = len(longest["prompt"])
        reqs.append(dict(id="new", prompt=_tokens(rng, max(1, size - bs), size), priority=0,
                         arrival_step=rng.randint(start, min(end, start + 30) + 1),
                         max_tokens=rng.randint(1, longest["max_tokens"])))
        return reqs


class Targeted(Random):
    """Grammar productions for general shapes: forks, repeated tool output, a chunk at a new offset, a
    continued conversation. The profile and its arrival range come from the generator."""

    def next(self, seed, corpus=(), feedback=frozenset()):
        rng = random.Random(f"targeted-{seed}")
        base = self.fresh(seed)
        bs = base["profile"]["block_size"]
        span = max(1, max(r["arrival_step"] for r in base["requests"]))
        longest = max(len(r["prompt"]) for r in base["requests"])
        tool = _tokens(rng, bs, 3 * bs)  # the repeated tool output
        reqs = []

        def add(prompt, at=None):
            reqs.append(dict(prompt=prompt[:max(longest, 3 * bs)], priority=rng.randint(0, 3),
                             arrival_step=rng.randint(0, span) if at is None else at,
                             max_tokens=rng.choice([r["max_tokens"] for r in base["requests"]])))

        add(rng.choice(base["requests"])["prompt"])
        want = rng.randint(4, 12)
        while len(reqs) < want:
            kind, old = rng.choice(("fork", "tool", "offset", "continue", "plain")), rng.choice(reqs)
            if kind == "fork":
                stem, at = old["prompt"][:rng.randint(1, len(old["prompt"]))], rng.randint(0, span)
                for _ in range(rng.randint(2, 3)):
                    add(stem + _tokens(rng, 1, bs), at + rng.randint(0, 2))
            elif kind == "tool":
                add(old["prompt"][:rng.randint(0, 2 * bs)] + tool + _tokens(rng, 0, bs) + tool)
            elif kind == "offset":
                cut = rng.randrange(len(old["prompt"]))
                add(_tokens(rng, 1, 2 * bs) + old["prompt"][cut:cut + 3 * bs])
            elif kind == "continue":
                add(reference(old["prompt"], old["max_tokens"]).tokens + _tokens(rng, 1, bs))
            else:
                add(_tokens(rng, 1, 3 * bs))
        return refit(base, reqs[:MAX_REQUESTS], seed)


STRATEGIES = dict(random=Random, novelty=Novelty, dependency=Dependency, conflict=Conflict, pct=PCT,
                  targeted=Targeted)
