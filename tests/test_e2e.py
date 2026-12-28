"""Real vLLM scheduler (0.35.0 or main), a few workloads per variant."""
import json

import pytest

from idcheck import run as R
from idcheck import store
from idcheck.adapters import vllm035
from idcheck.campaign import campaign
from idcheck.shrink import shrink, size

# Parent-ignoring hash: prompt 2 = tail + p2 hits prompt 1's tail blocks (port of spike/inject_keycollide.py).
# #73405 is in 0.35.0 and fixed on main, where the flag brings it back.
BUG = "revert:73405" if vllm035.MAIN else "stock"
# Parent-ignoring hash: prompt 2 = tail + p2 hits prompt 1's tail blocks (port of spike/inject_keycollide.py).
TAIL, P1, P2 = [7] * 32, list(range(1, 33)), list(range(40, 72))
DIRECTED = dict(cfg=dict(blocks=40, seqs=4, budget=128, lpt=0),
                reqs=[(0, P1 + TAIL, 0, 2), (4, TAIL + P2, 0, 2)])


def checks(res):
    return {v["check"] for v in res["violations"]}


def test_stock_bug_is_found_and_fix_is_clean():
    res = R.run(R.spec_for_seed(695, variant=BUG), check_addr=True)
    assert {"orphaned-claim", "output-mismatch"} <= checks(res)
    assert res["counters"]["addr_checked"] > 0 and res["counters"]["addr_mismatch"] == 0
    assert R.run(R.spec_for_seed(695, variant="fix:73405"))["status"] == "clean"


def test_controls_are_clean():
    for kw in (dict(), dict(async_sched=True), dict(policy="fcfs", async_sched=True)):
        for seed in range(3):
            res = R.run(R.spec_for_seed(seed, variant="fix:73405", **kw))
            assert res["status"] == "clean", (seed, kw, res)


def test_selftest_is_flagged():
    res = R.run(R.spec_for_seed(0), selftest=True)
    assert ("read", "wrong-history") in {(v["check"], v["label"]) for v in res["violations"]}


def test_keycollide_directed():
    clean = R.run(R.make_spec(DIRECTED, policy="fcfs"))
    assert clean["status"] == "clean", clean
    res = R.run(R.make_spec(DIRECTED, policy="fcfs", variant="inject:keycollide"))
    assert {"ready-mismatch", "unknown-key", "read"} <= checks(res)


def test_unmodeled_field_fails_closed(monkeypatch):
    real = vllm035.Scheduler.schedule

    def schedule(self, *a, **k):
        out = real(self, *a, **k)
        out.has_sync_kv_loads = True
        return out

    monkeypatch.setattr(vllm035.Scheduler, "schedule", schedule)
    assert R.run(R.spec_for_seed(0))["status"] == "unmodeled(has_sync_kv_loads)"


def test_shrink_keeps_signature_and_replay_is_identical(tmp_path):
    spec = R.spec_for_seed(695, variant=BUG)
    target = next(R.signature(v, BUG) for v in R.run(spec)["violations"] if v["check"] == "orphaned-claim")
    small, _ = shrink(spec, target)
    assert size(small)[0] <= 6
    path = R.save_replay(small, R.run(small), tmp_path)
    data = R.load_replay(path)
    a, b = R.run(data["spec"]), R.run(data["spec"])
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True) == json.dumps(
        data["result"], sort_keys=True)
    assert target in data["signatures"]


def test_campaign_logs_and_saves_replay(tmp_path):
    out = campaign(3, seed0=694, out_dir=tmp_path, variant=BUG)
    assert out["workloads_by_check"]["orphaned-claim:uninit"] == 1
    db = store.connect(tmp_path / "campaigns.db")
    assert db.execute("SELECT count(*) FROM runs").fetchone() == (3,)
    assert db.execute("SELECT status FROM campaigns").fetchone() == ("done",)
    assert list((tmp_path / "replays").glob("*.json"))


@pytest.mark.skipif(vllm035.MAIN, reason="main rewrote the code revert:70068 undoes")
def test_mamba_revert_is_found_and_control_is_clean():
    kw = dict(model="hybrid", async_sched=True)
    res = R.run(R.spec_for_seed(9, variant="fix:73405,revert:70068", **kw))
    assert "mamba/ready-mismatch:wrong-history" in R.check_names(res) and not res["o0"]
    control = R.run(R.spec_for_seed(9, variant="fix:73405", **kw))
    assert control["status"] == "clean", control


@pytest.mark.skipif(not vllm035.MAIN, reason="main only")
def test_preemption_bug_in_a_hybrid_model_needs_the_revert():
    kw = dict(model="hybrid")
    res = R.run(R.spec_for_seed(43, variant="revert:73405", **kw))
    assert "orphaned-claim:wrong-history" in R.check_names(res), res
    assert R.run(R.spec_for_seed(43, **kw))["status"] == "clean"


def test_unannounced_hash_fails_closed(monkeypatch):
    real = vllm035.Scheduler.schedule

    def schedule(self, *a, **k):
        out = real(self, *a, **k)
        pool = self.kv_cache_manager.block_pool
        for rid in out.num_scheduled_tokens:
            block = pool.blocks[self.kv_cache_manager.get_block_ids(rid)[0][-1]]  # the partial block, not hashed yet
            if block.block_hash is None:
                pool._insert_block_hash(b"not announced" + bytes(4), block, num_tokens=16)
        return out

    monkeypatch.setattr(vllm035.Scheduler, "schedule", schedule)
    assert R.run(R.spec_for_seed(0))["status"] == "unmodeled(claim-path)"
