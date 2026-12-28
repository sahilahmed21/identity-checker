"""Faithful tier: vLLM's worker state code on shadow tensors, compared with the fast tier."""
import json
from pathlib import Path

import pytest

from idcheck import run as R
from idcheck import store
from idcheck.adapters import vllm035
from idcheck.campaign import campaign

BUG = "revert:73405" if vllm035.MAIN else "stock"  # #73405 is fixed on main

G1 = Path(__file__).resolve().parent.parent / "replays" / "0f6a67d4cc3c187f.json"


def paired(seed, model, variant="fix:73405", **kw):
    return dict(R.spec_for_seed(seed, model=model, variant=variant, **kw), tier="paired")


def test_tiers_agree_on_clean_runs():
    for model, seed, kw in [("attn", 0, {}), ("faithful", 1, dict(async_sched=True)), ("faithful", 0, {})]:
        res = R.run(paired(seed, model, **kw))
        assert res["status"] == "clean", (model, seed, res)


def test_injected_slot_mapping_fault_is_seen_only_by_the_faithful_tier(tmp_path):
    for model, seed in [("attn", 0), ("faithful", 1)]:
        spec = R.spec_for_seed(seed, model=model, variant="fix:73405,inject:slotmap")
        assert R.run(spec)["status"] == "clean"
        assert R.run(spec, tier="faithful")["status"] == "violation"
    spec = dict(spec, tier="paired")
    res = R.run(spec)
    assert res["status"] == "tier-divergence"
    first = res["divergence"]
    assert first["fast"][1] == first["faithful"][1] == "write" and first["fast"][3] != first["faithful"][3]  # unit
    data = R.load_replay(R.save_replay(spec, res, tmp_path))
    again = R.run(data["spec"])
    assert again["divergence"] == json.loads(json.dumps(data["result"]["divergence"]))


def test_divergence_compares_traces_and_status():
    a = dict(trace=[[0, "read", 1]], status="clean", exception=None, violations=[])
    assert R.divergence(a, dict(a)) is None
    assert R.divergence(a, dict(a, trace=[[0, "read", 2]]))["index"] == 0
    assert R.divergence(a, dict(a, trace=[]))["faithful"] is None
    assert R.divergence(a, dict(a, status="unmodeled(x)"))["faithful_status"] == "unmodeled(x)"


def test_unmodeled_output_field_fails_closed_in_the_faithful_tier(monkeypatch):
    real = R.vllm035.Scheduler.schedule

    def schedule(self, *a, **k):
        out = real(self, *a, **k)
        out.has_sync_kv_loads = True
        return out

    monkeypatch.setattr(R.vllm035.Scheduler, "schedule", schedule)
    assert R.run(R.spec_for_seed(0), tier="faithful")["status"] == "unmodeled(has_sync_kv_loads)"


@pytest.mark.skipif(vllm035.MAIN, reason="a 0.35.0 replay of revert:70068")
def test_g1_replay_is_flagged_by_the_faithful_tier_and_fixed_is_clean():
    spec = R.load_replay(G1)["spec"]
    assert "mamba/ready-mismatch:wrong-history" in R.check_names(R.run(spec, tier="faithful"))
    assert R.run(dict(spec, variant="fix:73405"), tier="faithful")["status"] == "clean"


def test_router_reruns_findings_and_gives_the_faithful_profile_its_share(tmp_path):
    out = campaign(2, seed0=694, out_dir=tmp_path, faithful_share=0.5, variant=BUG)
    assert out["routed"]["finding"] == 1 and out["routed"]["own-profile"] >= 1
    assert out["divergences"] == 0, out["first_divergences"]
    tiers = store.connect(tmp_path / "campaigns.db").execute("SELECT DISTINCT tier FROM runs")
    assert {t for t, in tiers} == {"fast", "paired"}


def test_two_copy_on_writes_in_one_step():
    # Regression (faithful-harness bug): a column-major run list sent the copy kernel to address 0x10.
    res = R.run(paired(11, "hybrid"))
    assert res["status"] == "clean", res.get("divergence")


def test_stale_bytes_survive_reallocation_in_both_tiers():
    # Regression (tier-divergence, faithful-harness bug): seed 695 reads a reallocated, unwritten block.
    res = R.run(dict(R.spec_for_seed(695, variant=BUG), tier="paired"))
    assert res["status"] == "violation", res.get("divergence")
