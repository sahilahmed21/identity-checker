"""Storage units, generations, slot records, labels and the claim lifecycle (architecture v2 §2.5-3.2).

Must not import the engine. Addresses and claims are handed in by the adapter; expected values
come only from the ledger.
"""
from dataclasses import asdict, dataclass

PENDING, READY, CONSUMED, ORPHANED, RETRACTED = "pending", "ready", "consumed", "orphaned", "retracted"
ZERO = 0
MAX_VIOLATIONS = 64


@dataclass
class Slot:
    value: int
    gen_written: int
    writer: tuple  # (request, position)
    step: int
    tentative: bool = False  # nothing sets this until speculative decoding is modelled


@dataclass(eq=False)
class Claim:
    unit: int
    gen: int
    key: bytes
    num_tokens: int  # absolute position the claim ends at, for the producer
    producer: str
    site: str
    step: int
    kind: str = "prefix_block"  # or "mamba_state": one recurrent state in slot 0
    state: str = PENDING
    after: int = 0  # queued forwards: the content is checked by a compute step launched later than this


@dataclass
class Violation:
    check: str  # read | write | ready-mismatch | unsatisfied-consume | orphaned-claim | unknown-key | null-block | output-mismatch
    label: str | None  # uninit | stale-ref | wrong-history
    level: str  # O0 (a structural checker would see it) | O1 | O2
    request: str
    step: int
    unit: int | None = None
    publisher_site: str | None = None
    claim_type: str | None = None

    def to_dict(self):
        return asdict(self)


class Oracle:
    def __init__(self, keys, block_size, state_keys=None):
        self.keys = keys  # block key -> expected values, from the ledger
        self.state_keys = state_keys or {}  # block key -> [expected state after that prefix]
        self.bs = block_size
        self.gen = {}
        self.slots = {}  # unit -> [Slot | None]
        self.claims = []  # claims not yet retracted
        self.by_unit = {}  # unit -> {key: claim}
        self.moved = []  # claims re-homed to a copy destination, checked once the copy has run
        self.computed = {}  # request -> positions whose writes have executed
        self.violations = []
        self.step = 0
        self._seen = set()
        self.trace = None  # a list when two tiers are compared
        self.life = None  # a list when a search strategy wants claim-lifecycle feedback; never read by a check
        # P4 copies on another stream (architecture v2 §3.3)
        self.compute_seq = None  # sequence number of the compute step that is executing
        # Set when forwards are queued (offload): returns the latest launched op. A claim published in
        # `schedule()` can then precede the copies of its own step.
        self.queued = None
        self.stores = {}  # source unit -> [(job, last compute step the copy waits for)]
        self.loading = {}  # destination unit -> loads not finished
        self.host_busy = {}  # host block -> transfers not finished that use it
        self.cpu_claims = []
        self.flush_fenced = False  # the connector orders block reuse by waiting in the worker, after scheduling
        self._jobs = 0

    def log(self, *event):
        if self.trace is not None:
            self.trace.append((self.step, *event))

    def _life(self, what, claim=None, unit=None):
        if self.life is not None:
            self.life.append((what, claim, self.step, 0 if claim is None else self.gen.get(claim.unit, 0) - claim.gen,
                              unit))

    # --- storage ---------------------------------------------------------------
    def allocate(self, unit):
        self.gen[unit] = self.gen.get(unit, 0) + 1
        if unit in self.stores or unit in self.loading:
            self._life("reuse-store" if unit in self.stores else "reuse-load", unit=unit)
        for claim in list(self.by_unit.get(unit, {}).values()):
            self.retract(claim)
        if unit in self.stores and not self.flush_fenced:  # handed out while a store has not read it yet
            self._report("war-race", None, "store", unit, once=self.stores[unit][0][0])

    def check_write(self, unit, writer):
        """A forward writes `unit`: no queued store may read it without an edge ordering the two."""
        if self.compute_seq is not None:
            for job, after in self.stores.get(unit, ()):
                if self.compute_seq > after:
                    self._report("war-race", None, writer, unit, once=job)

    def ref(self, unit):
        return unit, self.gen.get(unit, 0)

    def _block(self, unit):
        block = self.slots.get(unit)
        if block is None:
            block = self.slots[unit] = [None] * self.bs
        return block

    def write(self, ref, off, value, writer, kind=None, log=True):
        unit, ref_gen = ref
        if ref_gen < self.gen.get(unit, 0) and ("write", writer[0], self.step) not in self._seen:
            self._seen.add(("write", writer[0], self.step))  # ownership: the block was handed to someone else
            self._report("write", "stale-ref", writer[0], unit, kind=kind)
        self._block(unit)[off] = Slot(value, self.gen.get(unit, 0), writer, self.step)
        self.check_write(unit, writer[0])
        if log:
            self.log("write", writer[0], unit, off, value, kind)

    def zero(self, unit):
        g = self.gen.get(unit, 0)
        self.slots[unit] = [Slot(ZERO, g, None, self.step) for _ in range(self.bs)]

    def copy(self, src, dst):
        # No generation bump: the destination was just allocated, and requests already hold refs to it.
        g = self.gen.get(dst, 0)
        # A copy of a stale slot carries the bytes, as the real kernel does, still marked as not written.
        self.slots[dst] = [
            s and Slot(s.value, g if s.gen_written == self.gen.get(src, 0) else g - 1, s.writer, s.step, s.tentative)
            for s in self._block(src)
        ]

    def _content(self, unit, off, gen):
        s = self._block(unit)[off]
        return None if s is None or s.gen_written < gen else s.value

    def _label(self, unit, off, expected):
        v = self._content(unit, off, self.gen.get(unit, 0))
        if v is None:
            return "uninit"
        return None if v == expected else "wrong-history"

    def copy_state(self, src, dst, expected, request):
        """Mamba pre-copy: the running state moves to a new block before the forward."""
        value = self.read(src, 0, expected, request, "mamba_state")
        self.consume(src[0], request)
        if value is None:
            self._block(dst[0])[0] = None
        else:
            self.write(dst, 0, value, (request, -1), "mamba_state", log=False)
            # A stale source carries its bytes, still marked as not written, as in `copy`.
            if self._block(src[0])[0].gen_written < self.gen.get(src[0], 0):
                self._block(dst[0])[0].gen_written = self.gen.get(dst[0], 0) - 1

    def read(self, ref, off, expected, request, kind=None):
        """Return the observed value; record the first bad read of each (request, step)."""
        unit, ref_gen = ref
        if unit in self.loading:
            self._report("unsatisfied-consume", None, request, unit, once=("load", unit, self.step))
        s, gen = self._block(unit)[off], self.gen.get(unit, 0)
        value = None if s is None else s.value
        # `_label`, inlined: this is the hottest path of a run.
        label = ("stale-ref" if ref_gen < gen else "uninit" if s is None or s.gen_written < gen
                 else None if value == expected else "wrong-history")
        if label and (request, self.step, kind) not in self._seen:
            self._seen.add((request, self.step, kind))
            self._report("read", label, request, unit, kind=kind)
        self.log("read", request, unit, off, value, kind)
        return value

    # --- copies on another stream ----------------------------------------------
    def begin_store(self, units, after_compute):
        self._jobs += 1
        self._life("store-begin", unit=self._jobs)
        for unit in units:
            self.stores.setdefault(unit, []).append((self._jobs, after_compute))
        return self._jobs

    def arm_store(self, job, units, after_compute):
        """A promised store was submitted: now it is known which compute steps it waits for."""
        for unit in units:
            self.stores[unit] = [(j, after_compute if j == job else a) for j, a in self.stores[unit]]

    def store_read(self, job, unit, key, mamba):
        """TR: what the transfer reads now, checked against the history its source block was hashed as."""
        # Flush-fenced: a block may be reallocated before the flush reads it; its bytes count until written.
        # A job created and flushed in the step that reallocates its source is scheduled after the realloc.
        gen = 0 if self.flush_fenced else self.gen.get(unit, 0)
        values = [None if s is None or s.gen_written < gen else s.value for s in self._block(unit)]
        expected = (self.state_keys if mamba else self.keys).get(key)
        if expected:
            if self.flush_fenced:  # only the payload: what a Mamba block holds past its state is leftovers
                values = values[:len(expected)] + [None] * (self.bs - len(expected))
            got = values[:len(expected)]
            if got != expected:
                label = "uninit" if None in got else "wrong-history"
                self._report("stale-store", label, "store", unit, once=job, kind="mamba_state" if mamba else None)
        self.log("store", unit, values)
        return values

    def end_store(self, job, units):
        self._life("store-end", unit=job)
        for unit in units:
            left = [j for j in self.stores.get(unit, ()) if j[0] != job]
            if left:
                self.stores[unit] = left
            else:
                self.stores.pop(unit, None)

    def begin_load(self, units, hosts):
        for unit in units:
            self.loading[unit] = self.loading.get(unit, 0) + 1
        for host in hosts:
            self.host_busy[host] = self.host_busy.get(host, 0) + 1

    def load_write(self, ref, values, readers_pending):
        unit = ref[0]
        if readers_pending:  # a compute step launched earlier still uses the block the load overwrites
            self._report("war-race", None, "load", unit)
        for off, value in enumerate(values):
            if value is not None:
                self.write(ref, off, value, ("load", off))

    def end_load(self, units, hosts):
        for table, ids in ((self.loading, units), (self.host_busy, hosts)):
            for i in ids:
                table[i] -= 1
                if not table[i]:
                    del table[i]

    def host_reused(self, host):
        """The host pool handed out `host`: no load may still be reading it."""
        if host in self.host_busy:
            self._report("war-race", None, "load", host, once=("host", host, self.step))

    def publish_host(self, host, key, values, mamba):
        """A host block became a prefix-cache entry for `key`: its content must be that history."""
        kind = "cpu_state" if mamba else "cpu_block"
        expected = (self.state_keys if mamba else self.keys).get(key)
        self.log("host-claim", host, key.hex(), kind)
        self._life(f"publish-{kind}")
        if expected is None:
            self._report("unknown-key", None, "store", host, kind=kind)
            return
        got = (values or [None] * self.bs)[:len(expected)]
        if got != expected:
            label = "uninit" if None in got else "wrong-history"
            self._report("ready-mismatch", label, "store", host, once=(host, key), kind=kind)

    # --- claims ----------------------------------------------------------------
    def _expected(self, claim):
        return (self.state_keys if claim.kind == "mamba_state" else self.keys).get(claim.key)

    def publish(self, unit, key, num_tokens, producer, site, kind="prefix_block"):
        claim = Claim(unit, self.gen.get(unit, 0), key, num_tokens, producer, site, self.step, kind)
        self.claims.append(claim)
        self.log("claim", producer, unit, key.hex(), num_tokens, kind)
        self.by_unit.setdefault(unit, {})[key] = claim
        self._life("publish", claim)
        if self._expected(claim) is None:
            self._report("unknown-key", None, producer, unit, claim)
        # A claim over already-executed positions (published on output delivery) is Ready at once.
        if self.queued:
            claim.after = self.queued()
            if num_tokens <= self.computed.get(producer, 0):
                claim.state = READY
            self.moved.append(claim)
        elif num_tokens <= self.computed.get(producer, 0):
            self._ready(claim)
        return claim

    def published(self, unit, key):
        return key in self.by_unit.get(unit, ())

    def move(self, src, dst):
        """The engine re-homed `src`'s cache entries to `dst`, a copy destination."""
        for claim in list(self.by_unit.pop(src, {}).values()):
            claim.unit, claim.gen = dst, self.gen.get(dst, 0)
            claim.after = self.queued() if self.queued else 0  # the copy runs in the next step launched
            self.by_unit.setdefault(dst, {})[claim.key] = claim
            self.moved.append(claim)

    def check_moved(self):
        later = []
        for claim in self.moved:
            if not self._in_time(claim):
                later.append(claim)
            elif claim.state in (READY, CONSUMED) or (
                    self.queued and claim.state == PENDING
                    and claim.num_tokens <= self.computed.get(claim.producer, 0)):
                self._ready(claim)
        self.moved = later

    def _in_time(self, claim):
        """Has the step that runs this claim's copies started? (Always, when forwards are not queued.)"""
        return self.compute_seq is None or self.compute_seq > claim.after

    def settle(self, request, computed_upto):
        """Producer writes up to `computed_upto` are complete: its covered claims become Ready."""
        self.computed[request] = computed_upto
        for c in self.claims:
            if (c.state == PENDING and c.producer == request and c.num_tokens <= computed_upto
                    and self._in_time(c)):
                self._ready(c)

    def _ready(self, claim):
        claim.state = READY
        self._life("ready", claim)
        expected = self._expected(claim)
        label = expected and self._claim_label(claim, expected)
        if label:
            self._report("ready-mismatch", label, claim.producer, claim.unit, claim)

    def _claim_label(self, claim, expected):
        labels = {self._label(claim.unit, i, v) for i, v in enumerate(expected)}
        return "uninit" if "uninit" in labels else "wrong-history" if "wrong-history" in labels else None

    def consume(self, unit, reader):
        """`reader` reads `unit` through a prefix-cache hit."""
        claims = self.by_unit.get(unit)
        for c in list(claims.values()) if claims else ():
            if c.gen != self.gen.get(unit, 0) or c.state == RETRACTED:
                continue
            if c.producer == reader and c.state != ORPHANED:
                continue
            self._life(f"consume-{c.state}", c)
            if c.state in (PENDING, ORPHANED):
                expected = self._expected(c)
                label = expected and self._claim_label(c, expected)
                self._report("unsatisfied-consume", label, reader, unit, c, once=c)
            else:
                c.state = CONSUMED

    def cancel(self, producer):
        """The producer is preempted or aborted. Returns its claims that never became Ready."""
        self.computed.pop(producer, None)
        return [c for c in self.claims if c.producer == producer and c.state == PENDING]

    def orphan(self, claim):
        """`claim` is still published although its producer was cancelled before completing it."""
        claim.state = ORPHANED
        self._life("orphan", claim)
        expected = self._expected(claim)
        label = expected and self._claim_label(claim, expected)
        self._report("orphaned-claim", label, claim.producer, claim.unit, claim)

    def retract(self, claim):
        claim.state = RETRACTED
        self._life("retract", claim)
        if self.by_unit.get(claim.unit, {}).get(claim.key) is claim:
            del self.by_unit[claim.unit][claim.key]
        if claim in self.claims:
            self.claims.remove(claim)

    def retract_at(self, unit, key):
        claim = self.by_unit.get(unit, {}).get(key)
        if claim:
            self.retract(claim)

    def pending(self):
        return [c for c in self.claims if c.state == PENDING]

    # --- reporting ---------------------------------------------------------------
    def _report(self, check, label, request, unit=None, claim=None, once=None, kind=None):
        if once is not None:
            # Claims are identified by object; keys and job numbers by value (a temporary tuple's id is reused).
            key = (check, once if isinstance(once, (tuple, int)) else id(once), request)
            if key in self._seen:
                return
            self._seen.add(key)
        self.log("violation", check, label, request, unit)
        structural = check == "null-block" or (label in ("uninit", "stale-ref") and check in ("read", "write"))
        if len(self.violations) < MAX_VIOLATIONS:
            self.violations.append(Violation(
                check, label, "O0" if structural else "O2", request, self.step, unit,
                claim and claim.site, claim.kind if claim else kind))

    def report_null_block(self, request, unit):
        self._report("null-block", None, request, unit)

    def check_output(self, request, got, expected, finished):
        """O1: delivered tokens must be the reference's."""
        self.log("output", request, list(got), finished)
        if got != expected[:len(got)] or (finished and got != expected):
            if len(self.violations) < MAX_VIOLATIONS:
                self.violations.append(Violation("output-mismatch", None, "O1", request, self.step))
