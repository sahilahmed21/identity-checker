"""P4: offload checks on hand-built events, then the real connector on a few workloads."""
from idcheck import run as R
from idcheck.oracle import Oracle

BS = 2


def oracle():
    o = Oracle({b"k": [11, 22]}, BS)
    o.allocate(1)
    for i, v in enumerate((11, 22)):
        o.write(o.ref(1), i, v, ("a", i))
    return o


def found(o):
    return [(v.check, v.label) for v in o.violations]


def test_store_reading_the_ledger_value_is_clean():
    o = oracle()
    job = o.begin_store([1], after_compute=0)
    values = o.store_read(job, 1, b"k", False)
    o.end_store(job, [1])
    o.publish_host(0, b"k", values, False)
    o.allocate(1)
    assert not o.violations and not o.stores


def test_stale_store_and_the_host_claim_it_leads_to():
    o = oracle()
    o.allocate(2)
    job = o.begin_store([2], 0)  # the source is not written yet
    o.publish_host(0, b"k", o.store_read(job, 2, b"k", False), False)
    assert found(o) == [("stale-store", "uninit"), ("ready-mismatch", "uninit")]


def test_war_race_on_reallocation_and_on_an_unordered_write():
    o = oracle()
    o.begin_store([1], after_compute=5)
    o.compute_seq = 4  # a step the copy waits for
    o.write(o.ref(1), 0, 11, ("a", 0))
    assert not o.violations
    o.compute_seq = 6
    o.write(o.ref(1), 0, 11, ("a", 0))
    assert found(o) == [("war-race", None)]
    o = oracle()
    o.begin_store([1], 0)
    o.allocate(1)
    assert found(o) == [("war-race", None)]


def test_unsatisfied_consume_of_a_load_destination_and_load_over_a_live_reader():
    o = oracle()
    o.begin_load([1], [0])
    o.read(o.ref(1), 0, 11, "b")
    assert found(o) == [("unsatisfied-consume", None)]
    o.load_write(o.ref(1), [11, 22], readers_pending=True)
    o.end_load([1], [0])
    assert found(o)[1:] == [("war-race", None)]
    o.read(o.ref(1), 0, 11, "b")
    assert len(found(o)) == 2 and not o.loading


def test_host_block_reused_under_a_load():
    o = oracle()
    o.begin_load([1], [7])
    o.host_reused(7)
    assert found(o) == [("war-race", None)]


def spec(seed, variant, model="offload", **kw):
    return R.spec_for_seed(seed, model=model, variant=f"fix:73405,{variant}" if variant else "fix:73405", **kw)


def test_offload_control_is_clean_in_both_tiers():
    for model, seed, kw in [("offload", 0, {}), ("offload", 7, dict(async_sched=True)),
                            ("offload-hybrid", 1, dict(async_sched=True))]:
        res = R.run(dict(spec(seed, "", model, **kw), tier="paired"))
        assert res["status"] == "clean", (model, seed, res)


def test_injected_fence_removal_is_found_and_control_is_clean():
    res = R.run(spec(70, "inject:fence"))
    assert "war-race" in R.check_names(res), res
    assert R.run(spec(70, ""))["status"] == "clean"


def test_reverted_46278_is_found_and_control_is_clean():
    res = R.run(spec(253, "revert:46278"))
    assert "stale-store:uninit" in R.check_names(res), res
    assert R.run(spec(253, ""))["status"] == "clean"


def test_unknown_connector_and_unmodeled_offload_field_fail_closed(monkeypatch):
    s = spec(0, "")
    s["profile"]["offload"]["connector"] = "LMCacheConnector"
    assert R.run(s)["status"] == "unmodeled(connector:LMCacheConnector)"

    from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler as M
    real = M.build_connector_meta

    def build(self, out):
        meta = real(self, out)
        meta.new_field = 1
        return meta

    monkeypatch.setattr(M, "build_connector_meta", build)
    assert R.run(spec(0, ""))["status"] == "unmodeled(offload_field:new_field)"
