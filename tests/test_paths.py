"""Stage 5b paths: sliding window, OffloadingConnector, synchronous loads."""
import pytest

from idcheck import run as R
from idcheck.adapters import vllm035
from idcheck.model import reference
from idcheck.oracle import Oracle


def test_a_window_reference_depends_on_the_window_only_through_the_chain():
    a, b = reference([1, 2, 3, 4], 1, window=2, full=False), reference([9, 2, 3, 4], 1, window=2, full=False)
    assert a.values[0] != b.values[0]
    assert a.values[1] != b.values[1]  # position 1 sees position 0
    full = reference([1, 2], 1, window=2), reference([1, 2], 1)
    assert full[0].values != full[1].values  # a window layer is another model


def test_reports_with_temporary_keys_are_not_merged():
    o = Oracle({}, 2)
    for unit in range(50):
        o._report("unsatisfied-consume", None, "r", unit, once=("load", unit, 0))
    assert len(o.violations) == 50


def test_a_store_promised_after_its_source_was_reallocated_reads_the_bytes_still_there():
    """Harness bug, offloading-hybrid seed 901972: created and flushed in the step of the reallocation."""
    o = Oracle({"k": [5, 6]}, 2)
    o.flush_fenced = True
    o.allocate(0)
    for off, value in enumerate([5, 6]):
        o.write(o.ref(0), off, value, ("r1", off))
    o.allocate(0)
    job = o.begin_store([0], float("inf"))
    assert o.store_read(job, 0, "k", False) == [5, 6] and not o.violations


@pytest.mark.parametrize("model,fault,seed,check", [
    ("swa", "inject:swa-free", 1, "read:stale-ref"),
    ("swa-full", "inject:swa-free", 1, "read:stale-ref"),
    ("swa-hybrid", "inject:swa-free", 0, "read:stale-ref"),
    ("offloading", "inject:noflush", 175 if vllm035.MAIN else 14, "war-race"),
    ("offloading-sync", "inject:earlysync", 8, "unsatisfied-consume"),
])
def test_injected_fault_is_found_in_both_tiers_and_the_control_is_clean(model, fault, seed, check):
    res = R.run(R.spec_for_seed(seed, model=model, variant=f"fix:73405,{fault}"), tier="paired")
    assert res["status"] == "violation" and check in R.check_names(res), res
    control = R.run(R.spec_for_seed(seed, model=model, variant="fix:73405"), tier="paired")
    assert control["status"] == "clean", control


def test_null_block_is_reported_at_the_same_point_in_both_tiers_with_async_scheduling():
    """Harness bug: the fast tier reported it at schedule time (tier-divergence, seed 920037)."""
    res = R.run(R.spec_for_seed(920037, model="swa-hybrid", variant="fix:73405,inject:swa-free", async_sched=True),
                tier="paired")
    assert res["status"] == "violation" and "null-block" in R.check_names(res), res
