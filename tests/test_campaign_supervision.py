import os
import time

import pytest

from hall import campaign, store, worker
from hall import campaign_worker as supervisor
from hall.campaign_api import Extra, extend


@pytest.fixture
def case(tmp_path, monkeypatch):
    for k, v in {
        "ROOT": tmp_path,
        "STATE": tmp_path / ".state",
        "DATA": tmp_path / "data",
        "RUNS": tmp_path / "runs",
    }.items():
        monkeypatch.setattr(store, k, v)
    store.init()
    cfg = campaign.Campaign(profile="Night").model_dump(mode="json")
    job = store.submit("campaign", cfg)
    worker.claim()
    dest = campaign.folder(job)
    dest.mkdir(parents=True)
    killed = []

    class Process:
        pid = os.getpid()
        returncode = None

        def __init__(self, *args, **kwargs):
            self.returncode = None

        def poll(self):
            if (dest / "interrupt.json").exists():
                self.returncode = 0
            return self.returncode

    def kill(proc):
        killed.append(proc.pid)
        proc.returncode = 73

    monkeypatch.setattr(supervisor.subprocess, "Popen", Process)
    monkeypatch.setattr(supervisor, "kill_tree", kill)
    return job, cfg, dest, killed


def test_stalled_process_has_bounded_retries(case):
    job, cfg, dest, killed = case

    def stalled():
        old = time.time() - 300
        os.utime(dest / "pulse", (old, old))

    with pytest.raises(RuntimeError, match="Watchdog"):
        supervisor.supervise(job, cfg, lambda *_: None, stalled)
    assert len(killed) == 3 and store.read(dest / "clock.json")["retries"] == 3


def test_budget_pause_and_extension(case):
    job, cfg, dest, _ = case
    store.save(
        dest / "clock.json",
        {
            "started": time.time(),
            "compute": 30.0,
            "download": 3.0,
            "limit": 30,
            "wall_limit": 100,
            "retries": 0,
        },
    )
    with pytest.raises(worker.Controlled, match="paused"):
        supervisor.supervise(job, cfg, lambda *_: None, lambda: None)
    assert "бюджет" in store.read(dest / "clock.json")["reason"]
    with store.db() as c:
        c.execute("UPDATE jobs SET state='paused' WHERE id=?", (job,))
    assert extend(job, Extra(seconds=60))["state"] == "queued"
    assert store.read(dest / "clock.json")["limit"] == 90


def test_emergency_terminates_process(case):
    job, cfg, dest, killed = case
    (dest / "emergency").touch()
    with pytest.raises(worker.Controlled, match="cancelled"):
        supervisor.supervise(job, cfg, lambda *_: None, lambda: None)
    assert len(killed) == 1
