"""Model, labels and claim lifecycle on hand-built event sequences. No engine."""
from idcheck.model import F, G, S, build_ledger, d0, reference
from idcheck.oracle import Oracle

BS = 2
VALS = [11, 22]


def oracle(keys=None):
    return Oracle({b"k": VALS} if keys is None else keys, BS)


def fill(o, unit, vals=VALS):
    o.allocate(unit)
    for i, v in enumerate(vals):
        o.write(o.ref(unit), i, v, ("a", i))


def found(o):
    return [(v.check, v.label) for v in o.violations]


def test_reference_is_chained_and_deterministic():
    led = reference([5, 6], 3)
    d1 = F(d0(), G(5, d0()))
    assert led.values[1] == G(6, d1)
    d2 = F(d1, led.values[1])
    assert led.outputs[0] == S(d2) and led.tokens[2] == led.outputs[0]
    assert len(led.values) == len(led.tokens) == 4
    assert 0 <= led.values[0] < 2**63
    assert reference([5, 6], 3) == led


def test_ledger_keys_follow_history():
    key = lambda parent, toks: repr((parent, toks)).encode()
    _, keys = build_ledger([("a", [1, 2, 3, 4], 1), ("b", [9, 9, 3, 4], 1)], 2, key)
    assert len(keys) == 4  # same second block after different prefixes: different keys


def test_read_labels():
    o = oracle()
    o.allocate(1)
    o.read(o.ref(1), 0, 11, "uninit")
    fill(o, 2, [11, 99])
    o.read(o.ref(2), 1, 22, "wrong")
    fill(o, 3)
    old = o.ref(3)
    fill(o, 3)
    o.read(old, 0, 11, "stale")
    assert found(o) == [("read", "uninit"), ("read", "wrong-history"), ("read", "stale-ref")]
    assert [v.level for v in o.violations] == ["O0", "O2", "O0"]


def test_reallocation_makes_old_content_uninit():
    o = oracle()
    fill(o, 1)
    o.allocate(1)
    o.read(o.ref(1), 0, 11, "a")
    assert found(o) == [("read", "uninit")]


def test_zero_and_copy():
    o = oracle()
    o.allocate(1)
    o.zero(1)
    assert o.read(o.ref(1), 0, 0, "a") == 0
    fill(o, 2)
    o.copy(2, 3)
    assert o.read(o.ref(3), 1, 22, "a") == 22 and not o.violations


def test_claim_ready_then_consumed_is_clean():
    o = oracle()
    o.allocate(1)
    c = o.publish(1, b"k", 2, "a", "site")
    assert c.state == "pending"
    fill_ref = o.ref(1)
    for i, v in enumerate(VALS):
        o.write(fill_ref, i, v, ("a", i))
    o.settle("a", 2)
    o.consume(1, "b")
    assert c.state == "consumed" and not o.violations


def test_ready_mismatch():
    o = oracle()
    fill(o, 1, [11, 99])
    o.publish(1, b"k", 2, "a", "site")
    o.settle("a", 2)
    assert found(o) == [("ready-mismatch", "wrong-history")]


def test_unsatisfied_consume_of_pending_claim():
    o = oracle()
    o.allocate(1)
    o.publish(1, b"k", 2, "a", "site")
    o.consume(1, "b")
    assert found(o) == [("unsatisfied-consume", "uninit")]


def test_orphaned_claim():
    o = oracle()
    o.allocate(1)
    c = o.publish(1, b"k", 2, "a", "site")
    assert o.cancel("a") == [c]
    o.orphan(c)
    o.consume(1, "a")  # the producer re-admitted and hitting its own orphan is a consume too
    assert found(o) == [("orphaned-claim", "uninit"), ("unsatisfied-consume", "uninit")]


def test_claim_over_executed_positions_is_ready_until_preemption():
    o = oracle()
    fill(o, 1)
    o.settle("a", 2)
    assert o.publish(1, b"k", 2, "a", "site").state == "ready"
    o.cancel("a")
    assert o.publish(1, b"k", 2, "a", "site").state == "pending"


def test_unknown_key_and_retract():
    o = oracle()
    o.allocate(1)
    c = o.publish(1, b"other", 2, "a", "site")
    o.allocate(1)
    assert c.state == "retracted" and not o.pending()
    assert found(o) == [("unknown-key", None)]


def test_output_check():
    o = oracle()
    o.check_output("a", [1, 2], [1, 2, 3], finished=False)
    assert not o.violations
    o.check_output("a", [1, 2], [1, 2, 3], finished=True)
    assert found(o) == [("output-mismatch", None)]


def test_mamba_claim_is_checked_against_the_state_and_is_invisible_to_o0():
    o = Oracle({}, BS, state_keys={b"s": [7]})
    o.allocate(1)
    o.write(o.ref(1), 0, 8, ("a", 1), "mamba_state")  # written, but not the state the key names
    o.settle("a", 2)
    o.publish(1, b"s", 2, "a", "site", "mamba_state")
    assert [(v.check, v.label, v.level, v.claim_type) for v in o.violations] == [
        ("ready-mismatch", "wrong-history", "O2", "mamba_state")]


def test_moved_claim_is_checked_after_the_copy_and_stale_write_is_ownership():
    o = oracle()
    fill(o, 1)
    o.settle("a", 2)
    c = o.publish(1, b"k", 2, "a", "site")
    o.allocate(2)
    held = o.ref(2)
    o.move(1, 2)
    o.copy(1, 2)
    o.check_moved()
    assert c.unit == 2 and o.published(2, b"k") and not o.published(1, b"k") and not o.violations
    assert o.read(held, 1, 22, "b") == 22  # a ref taken before the copy stays valid
    o.allocate(2)
    o.write(held, 0, 1, ("b", 0))
    assert [(v.check, v.label, v.level) for v in o.violations] == [("write", "stale-ref", "O0")]
