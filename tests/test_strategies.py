"""Strategies: the seed fixes the RunSpec, resume rebuilds the corpus, feedback never changes a verdict."""
import json

import pytest

from idcheck import store
from idcheck.campaign import campaign
from idcheck.run import run, spec_for_seed
from idcheck.strategies import STRATEGIES, Dependency

ARGS = dict(variant="fix:73405", async_sched=True)


def corpus_for(model):
    corpus = []
    for seed in range(6):
        spec = spec_for_seed(seed, model=model, **ARGS)
        life = run(spec, life=True)["life"]
        corpus.append(dict(seed=seed, spec=spec, features=life["features"], windows=life["windows"]))
    return corpus


@pytest.mark.parametrize("model", ["attn", "offload-hybrid"])
def test_every_strategy_is_deterministic_and_makes_clean_runnable_specs(model):
    corpus = corpus_for(model)
    seen = {tuple(f) for e in corpus for f in e["features"]}
    assert any(e["windows"] for e in corpus)
    for name, cls in STRATEGIES.items():
        specs = [cls(model, **ARGS).next(seed, corpus, seen) for seed in range(8)]
        assert specs == [cls(model, **ARGS).next(seed, corpus, seen) for seed in range(8)], name
        for spec in specs:
            res = run(spec)  # step_cap is vLLM's known offload stall
            assert res["status"] in ("clean", "step_cap"), (name, res["status"], res["exception"])


def test_mutating_strategies_use_the_corpus():
    corpus = corpus_for("attn")
    spec = Dependency("attn", **ARGS)
    assert any(spec.next(seed, corpus) != spec.fresh(seed) for seed in range(8))


def test_feedback_does_not_change_the_result():
    spec = spec_for_seed(3, model="offload", variant="fix:73405,inject:fence", async_sched=True)
    with_life = run(spec, life=True)
    with_life.pop("life")
    assert with_life == run(spec)


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_resume_rebuilds_the_same_runs(tmp_path, name):
    db_path = tmp_path / "campaigns.db"
    specs = "SELECT seed, spec_sha, status FROM runs ORDER BY seed"
    cid = campaign(24, out_dir=tmp_path, strategy=name, **ARGS)["campaign"]
    db = store.connect(db_path)
    before = db.execute(specs).fetchall()
    with db:  # as if the campaign had been killed after seed 11
        db.execute("DELETE FROM runs WHERE seed >= 12")
        for slot, entry in db.execute("SELECT slot, entry FROM corpus").fetchall():
            if json.loads(entry)["seed"] >= 12:
                db.execute("DELETE FROM corpus WHERE slot = ?", (slot,))
    out = campaign(resume=cid, out_dir=tmp_path)
    assert out["ran"] == 12 and out["strategy"] == name
    assert db.execute(specs).fetchall() == before
    assert bool(out["corpus"]) == STRATEGIES[name].feedback
