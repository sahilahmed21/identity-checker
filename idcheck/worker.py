"""Fast-tier shadow worker: runs one planned step the way a model would.

Values are computed from what is actually read through the engine's addresses, and tokens are
sampled from that digest. Reads are compared with the ledger by the oracle.

Hybrid models keep two summaries of the history: the digest of the attention KV reads and the
Mamba state. The reference has both equal to d_n, so a disagreement is folded into the digest and
changes everything computed after it.
"""
from .model import F, G, H, S, d0, windowed

MAMBA = "mamba_state"


def _at(seq, i):
    return seq[i] if i < len(seq) else None


def prepare(plan, oracle, ledgers):
    """What `execute_model` queues on the compute stream before the connector's `pre_forward`: zeroing,
    copy-on-write, then the Mamba pre-copy (model_runner.py:1401, 1406, 1971; the connector is :2201)."""
    for unit in plan.zero:
        oracle.zero(unit)
    for src, dst in plan.copies:
        oracle.copy(src, dst)
    oracle.check_moved()
    for rid, unit in plan.nulls:
        oracle.report_null_block(rid, unit)
    # Mamba pre-copies run for the whole batch before any forward.
    for rid, _, start, _, _ in plan.rows:
        m = plan.mamba.get(rid)
        if m and m.src is not None:
            oracle.copy_state(m.src, m.dst, _at(ledgers[rid].states, start), rid)


def postprocess():
    """`model_state.postprocess_state`, after the connector's `post_forward` (model_runner.py:2392, 1851).
    Without speculation it moves no saved state, so the fast tier has nothing to run."""


def execute(plan, oracle, ledgers, corrupt=False):
    """The forward and sampling. plan.rows: (rid, engine request, start, n, block refs).
    Returns {rid: [token] | []}.

    Reads go through the block refs. Writes do too, unless `plan.writes` gives each position's address
    (the faithful tier takes those from vLLM's slot mapping)."""
    bs = oracle.bs

    def target(rid, refs, start, p):
        return plan.writes[rid][p - start] if rid in plan.writes else (refs[p // bs], p % bs)

    def window_target(rid, start, p):
        """The same position in the sliding-window group, when it has blocks of its own."""
        if rid in plan.writes2:
            return plan.writes2[rid][p - start]
        return plan.window[rid][p // bs], p % bs

    w = plan.w  # sliding window in tokens, or None
    own = bool(w) and plan.full  # full-attention and sliding-window layers: two tables
    first = (lambda start: max(0, start - w + 1)) if w else (lambda start: 0)
    todo = set()
    for rid, _, start, n, refs in plan.rows:
        for p in range(start, start + n):
            ref, off = target(rid, refs, start, p)
            todo.add((ref[0], off))
            if own:
                ref, off = window_target(rid, start, p)
                todo.add((ref[0], off))
    pending, sampled = list(plan.rows), {}
    while pending:
        # A producer runs before anyone reading its slots in the same step (per-layer write-then-attend).
        ready = next((row for row in pending if not any(
            (row[4][p // bs][0], p % bs) in todo for p in range(0 if own else first(row[2]), row[2]))
            and not (own and any((plan.window[row[0]][p // bs][0], p % bs) in todo
                                 for p in range(first(row[2]), row[2])))), pending[0])
        pending.remove(ready)
        rid, req, start, n, refs = ready
        expected = ledgers[rid].values
        if corrupt and start:
            unit = refs[0][0]
            block = oracle.slots.get(unit, [None])
            if block[0] is not None:
                block[0].value ^= 1
                corrupt = False
        d = d0()
        for p in range(start if not w or own else 0):
            ref = refs[p // bs]
            oracle.consume(ref[0], rid)
            d = F(d, oracle.read(ref, p % bs, _at(expected, p), rid))
        seen = {}  # position -> value read through the sliding window
        if w:
            table = plan.window[rid] if own else refs
            for p in range(first(start), start):
                ref = table[p // bs]
                oracle.consume(ref[0], rid)
                seen[p] = oracle.read(ref, p % bs, _at(expected, p), rid)
        m = plan.mamba.get(rid)
        state = d
        if m and start:
            oracle.consume(m.dst[0], rid)
            state = oracle.read(m.dst, 0, _at(ledgers[rid].states, start), rid, MAMBA)
        known = len(req.all_token_ids)
        # A token not delivered yet can only belong to a step whose output is discarded.
        tokens = list(req.all_token_ids[:start + n]) + [-1] * max(0, start + n - known)
        def digest(p):
            """What the model at position p computes from, given what it read."""
            if not w:
                return d if state == d else H(d, state)
            return windowed([seen[q] for q in range(first(p), p)], d if own else None, state if m else None)

        for p in range(start, start + n):
            value = G(tokens[p], digest(p))
            ref, off = target(rid, refs, start, p)
            oracle.write(ref, off, value, (rid, p))
            todo.discard((ref[0], off))
            if own:
                ref, off = window_target(rid, start, p)
                oracle.write(ref, off, value, (rid, p))
                todo.discard((ref[0], off))
            if w:
                seen[p] = value
            d, state = F(d, value), F(state, value)
            if m and m.ckpt and p + 1 == m.ckpt_end:
                oracle.write(m.ckpt, 0, state, (rid, p), MAMBA)
        if m:
            oracle.write(m.dst, 0, state, (rid, start + n - 1), MAMBA)
        oracle.settle(rid, start + n)
        sampled[rid] = [S(digest(start + n))] if start + n >= known else []
        oracle.log("sample", rid, sampled[rid])
    return sampled
