"""Regression checks for campaign isolation, controls, budgets and recovery."""

import json

import numpy as np
import pytest

from hall import (
    campaign,
    campaign_final,
    store,
    worker,
)
from hall import campaign_data as cd
from hall import campaign_trials as ct
from hall.campaign_worker import exhausted


@pytest.fixture
def local(tmp_path, monkeypatch):
    for k, v in {
        "ROOT": tmp_path,
        "STATE": tmp_path / ".state",
        "DATA": tmp_path / "data",
        "RUNS": tmp_path / "runs",
    }.items():
        monkeypatch.setattr(store, k, v)
    store.init()


def test_budget_recovery_and_resume(local):
    cfg = campaign.Campaign(profile="Night").model_dump(mode="json")
    assert cfg["compute_seconds"] == 21600
    job = store.submit("campaign", cfg)
    worker.claim()
    worker.recover()
    assert worker.claim()["id"] == job
    worker.control(job, "pause")
    worker.recover()
    assert store.jobs()[0]["state"] == "paused"
    worker.control(job, "resume")
    worker.claim()
    worker.control(job, "cancel")
    worker.recover()
    assert store.jobs()[0]["state"] == "cancelled"
    c = {"started": 0, "wall_limit": 100, "limit": 20, "compute": 10}
    assert exhausted(c, 99) is None and exhausted(c, 100)
    assert exhausted({**c, "compute": 20}, 50)


def test_purged_protocol_and_future_invariance():
    n = 16000
    b = {"time": np.arange(n) * 60, "split": int(0.85 * n)}
    x = np.arange(n * 3, dtype="float32").reshape(n, 3)
    y = x[:, :1]
    samples = [cd.sample(b, x, y, f, True) for f in range(4)]
    for s in samples:
        train, inner, evaluation = s.splits.values()
        assert train[-1] + cd.FORWARD < inner[0] - cd.WINDOW
        assert inner[-1] + cd.FORWARD < evaluation[0] - cd.WINDOW
        assert evaluation[-1] + cd.FORWARD < b["split"]
    assert samples[0].splits["evaluation"][-1] < samples[1].splits["evaluation"][0]
    x[samples[0].bounds["train"][1] :] = 1e8
    again = cd.sample(b, x, y, 0, True)
    np.testing.assert_array_equal(again.mean, samples[0].mean)
    np.testing.assert_array_equal(
        again.x[again.splits["train"]], samples[0].x[again.splits["train"]]
    )


def test_freeze_and_single_holdout_audit(local):
    job = store.submit("campaign", {})
    dest = campaign.folder(job)
    item = {
        "candidate": "Zero",
        "task": "Zero_f3_s42",
        "seed": 42,
        "model": "Zero",
        "fold": 3,
    }
    store.save(
        dest / "progress.json",
        {
            "stages": {"report": {"status": "completed"}},
            "ranking": [{"candidate": "Zero", "folds": 3}],
            "results": [item],
            "snapshot": "fixture-only",
            "code": "fixture",
            "config": {},
        },
    )
    store.save(dest / "trials" / item["task"] / "preprocess.json", {})
    with pytest.raises(FileNotFoundError):
        campaign_final.request_reveal(job)
    frozen = campaign_final.freeze(job, "Zero")
    assert frozen == campaign_final.freeze(job, "Zero") and frozen["hashes"]
    assert campaign_final.request_reveal(job)["state"] == "queued"
    with pytest.raises(ValueError):
        campaign_final.request_reveal(job)


def test_cuda_checkpoint_and_bounded_oom(local, monkeypatch):
    import torch

    from hall import data, neural, research

    if not torch.cuda.is_available():
        pytest.skip("CUDA отсутствует")
    torch.set_num_threads(2)
    m = data.ingest(data.synthetic(1300), source="fixture", symbol="TEST", step=60)
    c = ct.config(m, {"model": "HALL-TCN", "width": 32}, 42, True, 32).model_copy(
        update={"epochs": 2, "device": "cuda"}
    )
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 14)).astype("float32")
    y = rng.normal(size=(500, 1)).astype("float32")
    s = research.Sample(
        x,
        y,
        {"train": np.arange(40, 260), "validation": np.arange(320, 400)},
        x.mean(0),
        x.std(0),
        [5],
        {},
    )
    dest = store.RUNS / "cuda"
    store.save(dest / "preprocess.json", {"snapshot": m["id"]})
    original = neural.Network.forward
    count = [0]

    def once(self, xb):
        count[0] += 1
        if count[0] == 1:
            raise torch.OutOfMemoryError("test injection")
        return original(self, xb)

    monkeypatch.setattr(neural.Network, "forward", once)
    events = []

    class Pause(Exception):
        pass

    def pause(k, v):
        events.append((k, v))
        if k == "epoch":
            raise Pause

    with pytest.raises(Pause):
        neural.train_net(c, s, dest, pause, lambda: None)
    before = torch.load(dest / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert (
        before["epoch"] == 1
        and before["cuda_rng"] is not None
        and before["batch"] == 16
    )
    assert (
        before["scaler"]
        and before["optimizer"]["state"]
        and before["scheduler"]
        and before["config"]
    )
    _, info = neural.train_net(
        c, s, dest, lambda k, v: events.append((k, v)), lambda: None
    )
    after = torch.load(dest / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert (
        info["device"] == "cuda"
        and info["epochs"] == 2
        and after["step"] > before["step"]
    )
    assert any(k == "resume" and v["step"] == before["step"] for k, v in events)
    assert sum(k == "oom" for k, v in events) == 1


def test_incomplete_candidates_and_identical_zero():
    rows = [{"fold": f, "candidate": "A", "delta": -1} for f in (1, 2)]
    assert not ct.ranking(rows)[0]["all_better"]
    rows.append({"fold": 3, "candidate": "A", "delta": np.float32(-0.1)})
    assert json.loads(json.dumps(ct.ranking(rows)))[0]["all_better"]
