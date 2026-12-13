import pytest

from hall import store, worker


@pytest.fixture
def local(tmp_path, monkeypatch):
    for key, path in {
        "ROOT": tmp_path,
        "DATA": tmp_path / "data",
        "STATE": tmp_path / ".state",
        "RUNS": tmp_path / "runs",
    }.items():
        monkeypatch.setattr(store, key, path)
    store.init()


def test_controls_and_recovery(local):
    first = store.submit("fixture", {})
    second = store.submit("fixture", {}, priority=1)
    assert worker.claim()["id"] == second
    worker.control(second, "pause")
    worker.recover()
    assert store.jobs()[0]["state"] == "interrupted"
    worker.control(second, "resume")
    assert worker.claim()["id"] == second
    worker.control(second, "cancel")
    worker.recover()
    assert store.jobs()[0]["state"] == "cancelled"
    assert worker.claim()["id"] == first
    store.init()
    assert len(store.jobs()) == 2


def test_checkpoint_resume(local):
    from hall import data, train

    m = data.ingest(data.synthetic(1200), source="fixture", symbol="TEST", step=60)
    cfg = {
        "dataset": m["id"],
        "model": "HALL-TCN",
        "width": 32,
        "device": "cpu",
        "epochs": 2,
        "window": 16,
        "batch": 64,
    }
    events = []

    class Pause(Exception):
        pass

    def log(k, v):
        events.append(k)
        if k == "epoch":
            raise Pause

    with pytest.raises(Pause):
        train.fit("paused", cfg, log)
    train.fit("paused", cfg)
    train.fit("whole", cfg)
    a = store.read(store.RUNS / "paused" / "forecast.json")
    b = store.read(store.RUNS / "whole" / "forecast.json")
    assert a == b
