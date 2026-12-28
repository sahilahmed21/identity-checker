"""Coordinator: resume, and how engine, harness, timeout and worker-death failures are recorded."""
import os
import signal
import time

import pytest

from idcheck import store
from idcheck.adapters import vllm035
from idcheck.campaign import campaign


def rows(tmp_path, sql="SELECT seed, status FROM runs ORDER BY seed"):
    return store.connect(tmp_path / "campaigns.db").execute(sql).fetchall()


def test_resume_runs_exactly_the_missing_seeds(tmp_path):
    cid = campaign(12, out_dir=tmp_path, workers=2)["campaign"]
    db = store.connect(tmp_path / "campaigns.db")
    with db:
        db.execute("DELETE FROM runs WHERE seed IN (3, 7, 8)")
    out = campaign(resume=cid, out_dir=tmp_path, workers=2)
    assert out["ran"] == 3
    assert rows(tmp_path, "SELECT count(*), count(DISTINCT seed), min(seed), max(seed) FROM runs") == [(12, 12, 0, 11)]


def break_scheduler(monkeypatch):
    real = vllm035.Scheduler.schedule

    def schedule(self, *a, **k):
        self.waiting = None  # vLLM's own code then raises, in its own frame
        return real(self, *a, **k)

    monkeypatch.setattr(vllm035.Scheduler, "schedule", schedule)


def break_harness(monkeypatch):
    monkeypatch.setattr(vllm035, "runner_output", None)  # idcheck's step loop then raises


def hang(monkeypatch):
    monkeypatch.setattr(vllm035.Scheduler, "schedule", lambda *a, **k: time.sleep(60))


@pytest.mark.parametrize("fault, status", [(break_scheduler, "engine-exception"),
                                           (break_harness, "harness-exception"),
                                           (hang, "harness-timeout")])
def test_injected_faults_are_classified(tmp_path, monkeypatch, fault, status):
    # The pre-fork warm-up run goes through the fault too; only the workers' runs may time out.
    parent, patched = os.getpid(), {}
    fault(monkeypatch)
    if fault is hang:
        patched = vllm035.Scheduler.schedule
        monkeypatch.undo()
        real = vllm035.Scheduler.schedule
        monkeypatch.setattr(vllm035.Scheduler, "schedule",
                            lambda *a, **k: patched(*a, **k) if os.getpid() != parent else real(*a, **k))
    campaign(2, out_dir=tmp_path, workers=2, timeout=2)
    assert rows(tmp_path) == [(0, status), (1, status)]


@pytest.mark.parametrize("always, status", [(False, "clean"), (True, "harness-exception")])
def test_dead_worker_is_retried_then_recorded(tmp_path, monkeypatch, always, status):
    real, parent, marker = vllm035.Scheduler.schedule, os.getpid(), tmp_path / "killed"

    def schedule(self, *a, **k):
        if os.getpid() != parent and (always or not marker.exists()):
            marker.touch()
            os.kill(os.getpid(), signal.SIGKILL)
        return real(self, *a, **k)

    monkeypatch.setattr(vllm035.Scheduler, "schedule", schedule)
    out = campaign(1, seed0=1, variant="fix:73405", out_dir=tmp_path)
    assert out["worker_deaths"] == (2 if always else 1)
    assert rows(tmp_path) == [(1, status)]
