import pytest

from hall import data, registry, scenarios, store, train, worker


@pytest.fixture
def lab(tmp_path, monkeypatch):
    for k, p in {
        "ROOT": tmp_path,
        "DATA": tmp_path / "data",
        "STATE": tmp_path / ".state",
        "RUNS": tmp_path / "runs",
    }.items():
        monkeypatch.setattr(store, k, p)
    store.init()
    return data.ingest(data.synthetic(), source="fixture", symbol="TEST", step=60)


def test_sealed_holdout_and_stress(lab):
    c = {"dataset": lab["id"]}
    train.fit("ridge", c)
    assert registry.final_test("final", "ridge", lambda *_: None, lambda: None)["n"] > 0
    with pytest.raises(ValueError, match="Holdout"):
        registry.final_test("final-other", "ridge", lambda *_: None, lambda: None)
    res = scenarios.stress(
        "stress",
        {"base": {"run": "ridge"}, "fees": [0, 5], "delays": [1], "leverages": [1, 2]},
        lambda *_: None,
        lambda: None,
    )
    assert res["scenarios"] == 4
    rows = store.read(store.RUNS / "stress" / "report.json")["cases"]
    assert float(rows[0]["closed_fees"]) < float(rows[2]["closed_fees"])
    assert registry.reference("ridge")["run"] == "ridge"


def test_recover_failure_and_cancel(lab, monkeypatch):
    attempts = []

    def execute(kind, job, cfg, log, boundary):
        attempts.append(job)
        if len(attempts) == 1:
            raise RuntimeError("fixture failure")
        worker.control(job, "cancel")
        boundary()
        pytest.fail("unreachable")

    monkeypatch.setattr(worker, "dispatch", execute)
    id = store.submit("train", {})
    worker.run_one(worker.claim())
    assert store.jobs()[0]["state"] == "failed"
    worker.control(id, "retry")
    worker.run_one(worker.claim())
    assert store.jobs()[0]["state"] == "cancelled"
    assert attempts == [id, id]


def test_bounded_oom_retry_on_cuda(lab, monkeypatch):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from hall.neural import Network

    original = Network.forward
    called = []

    def injected(self, x):
        if not called:
            called.append(True)
            raise torch.OutOfMemoryError("Injected allocation failure")
        return original(self, x)

    monkeypatch.setattr(Network, "forward", injected)
    events = []
    train.fit(
        "oom",
        {
            "dataset": lab["id"],
            "model": "HALL-TCN",
            "width": 32,
            "device": "cuda",
            "epochs": 1,
        },
        lambda k, v: events.append((k, v)),
    )
    assert next(v["batch"] for k, v in events if k == "oom") == 32


def test_point_in_time_arrivals(lab):
    content = data.synthetic(3)
    t = 1704067200
    arrivals = {t + i * 60: t + (i + 1) * 60 + 2.5 for i in range(3)}
    m = data.ingest(
        content, source="collector", symbol="TEST", step=60, arrivals=arrivals
    )
    assert data.bars(m["id"])["available_at"][0] == t + 62.5
    with pytest.raises(ValueError, match="фиксированным"):
        train.fit("collector", {"dataset": m["id"]})
