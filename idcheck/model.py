"""Reference model M = (d0, G, F, S) and the expected-history ledger (architecture v2 §2.1-2.2).

Must not import the engine: everything here follows from the workload alone.
"""
import hashlib
from functools import lru_cache
from dataclasses import dataclass


def H(*parts) -> int:
    # 63 bits so every value also fits a signed int64 tensor in later tiers.
    d = hashlib.blake2b(repr(parts).encode(), digest_size=8).digest()
    return int.from_bytes(d, "big") >> 1


def d0(extras=()) -> int:
    return H("d0", extras)


# Every step re-derives each request's prefix, so most G and F calls repeat.
@lru_cache(maxsize=1 << 16)
def G(tok: int, d: int) -> int:
    return H("G", d, tok)


@lru_cache(maxsize=1 << 16)
def F(d: int, v) -> int:
    return H("F", d, v)


def S(d: int) -> int:
    return 1 + d % 89


@dataclass
class Ledger:
    tokens: list  # prompt ++ outputs
    values: list  # V[p]
    outputs: list
    states: list  # states[n] = d_n, the recurrent state after n tokens (R_r(n))


def windowed(values, full=None, state=None) -> int:
    """The digest a token sees in a model with a sliding-window layer: a fold over the window's values only,
    with the full-attention and recurrent digests (when the model has those layers)."""
    d = d0()
    for v in values:
        d = F(d, v)
    return H("W", d, full, state)


def reference(prompt, max_tokens, extras=(), window=None, full=True, mamba=False) -> Ledger:
    """`window`: a sliding-window layer of that many tokens (a token sees itself and the window-1 before it).
    `full` / `mamba` then say which other layers the model has. Without a window, one digest does for all."""
    d, toks, vals, outs = d0(extras), list(prompt), [], []
    states = [d]

    def seen():
        if not window:
            return d
        n = len(vals)
        return windowed(vals[max(0, n - window + 1):], d if full else None, states[-1] if mamba else None)

    def push(t):
        nonlocal d
        v = G(t, seen())
        vals.append(v)
        d = F(d, v)
        states.append(d)

    for t in prompt:
        push(t)
    while len(outs) < max_tokens:
        t = S(seen())
        outs.append(t)
        if len(outs) == max_tokens:
            break
        push(t)
        toks.append(t)
    return Ledger(toks, vals, outs, states)


def build_ledger(requests, block_size, key_fn, state_keys=None, **layers):
    """requests: iterable of (rid, prompt, max_tokens). key_fn(parent, block_tokens) -> bytes.

    Returns ({rid: Ledger}, {block key: expected block values}). If `state_keys` is given it is
    filled with {block key: [expected recurrent state at the end of that block]}.
    """
    ledgers, keys = {}, {}
    for rid, prompt, max_tokens in requests:
        led = ledgers[rid] = reference(prompt, max_tokens, **layers)
        parent = None
        for i in range(len(led.tokens) // block_size):
            a, b = i * block_size, (i + 1) * block_size
            parent = key_fn(parent, led.tokens[a:b])
            keys[parent] = led.values[a:b]
            if state_keys is not None:
                state_keys[parent] = [led.states[b]]
    return ledgers, keys
