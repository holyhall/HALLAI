"""Protocol, budget and planner regression tests. All metrics here are fixtures."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from hall import adaptive, campaign_final, campaign_worker, store, trial_metrics, worker
from hall import adaptive_policy as p
from hall import campaign_data as cd
from hall.adaptive_report import terminal
from hall.campaign import Campaign, folder
from hall.campaign_api import Extra, LiveDuration, detail, extend, run_paper


@pytest.fixture
def job(tmp_path, monkeypatch):
    for k, path in {
        "ROOT": tmp_path,
        "DATA": tmp_path / "data",
        "STATE": tmp_path / ".state",
        "RUNS": tmp_path / "runs",
    }.items():
        monkeypatch.setattr(store, k, path)
    store.init()
    return store.submit(
        "campaign", Campaign(profile="Night Adaptive").model_dump(mode="json")
    )


def test_sealed_access(job):
    for action in (
        lambda: adaptive.market_view(False, p.SEALED_AT + 1),
        lambda: cd.series({"research_until": 99}, "klines", 100, ["time"]),
        lambda: campaign_final.freeze(job, "test"),
        lambda: campaign_final.request_reveal(job),
        lambda: campaign_final.reveal(job, lambda: None),
        lambda: run_paper(job, LiveDuration()),
    ):
        with pytest.raises(ValueError):
            action()
    # Even corrupt unrelated files in the holdout directory cannot influence reports or detail.
    (folder(job)).mkdir(parents=True)
    (folder(job) / "holdout.json").write_text("unreadable")
    terminal(
        job, Campaign(profile="Night Adaptive").model_dump(mode="json"), "cancelled"
    )
    assert detail(job)["holdout_result"] is None


@pytest.mark.parametrize("fold", range(6))
def test_fold_and_matched_rows(tmp_path, fold):
    n = 20000
    t = np.arange(n) * 60
    b = {"split": n, "time": t, "available_at": t + 60}
    x = np.arange(n, dtype="float32")[:, None]

    def make(x, w):
        return cd.sample(
            b,
            x,
            x,
            fold,
            bounds=adaptive.fold_bounds(5),
            window=w,
            eval_window=64,
            train_cap=512,
            inner_cap=128,
            outer_cap=256,
        )

    a = make(x, 32)
    long = make(x, 64)
    changed = x.copy()
    changed[a.bounds["train"][1] :] += 100000
    np.testing.assert_array_equal(a.mean, make(changed, 32).mean)
    dest = tmp_path / "camp" / "trials" / "one"

    def ctx(s, w, f):
        return trial_metrics.context(
            dest,
            {"id": "fixture"},
            b,
            s,
            SimpleNamespace(
                window=w, fold=f, seed=42, model="HALL-GRU", horizons=[300]
            ),
            f,
            "screening",
        )

    c = ctx(a, 32, fold)
    assert (
        c["evaluation_protocol"] == ctx(long, 64, fold)["evaluation_protocol"]
        and c["split_hash"] != ctx(long, 64, fold)["split_hash"]
    )
    assert (
        c["fold_id"] == fold == c["bounds"]["fold_id"]
        and a.splits["evaluation"][-1] + cd.FORWARD < n
    )
    assert a.splits["validation"][0] - 64 > a.splits["train"][-1] + cd.FORWARD
    with pytest.raises(ValueError):
        ctx(a, 32, (fold + 1) % 6)
    ev = trial_metrics.event(c, {"epoch": 4, "step": 20})
    assert ev["trial_id"] == "one" and ev["global_step"] == 20


def test_planner_graph():
    plan = p.design(
        Campaign(profile="Night Adaptive").model_dump(),
        "commit",
        {"summary": {}, "campaign": "test"},
    )
    plan.update(wall_seconds=21600, max_trials=160)
    rows = []
    seen = set()
    assert p.proposal(plan, [], seen, 0, lambda _: (1, 1))[1] == "budget_exhausted"
    while True:
        decision, reason = p.proposal(plan, rows, seen, 21600, lambda _: (1, 1))
        if not decision:
            break
        sp = decision["spec"]
        assert sp["id"] not in seen and (sp["parent"] is None or sp["parent"] in seen)
        seen.add(sp["id"])
        skill = (
            0.004
            if sp["family"] == "GRU96"
            else 0.001
            if sp["family"] == "LightGBM"
            else -0.12
        )
        rows.append(
            {
                "spec": sp,
                "task": sp["id"],
                "skill": skill,
                "skill_ci": [skill - 0.002, skill + 0.002],
                "fold": sp["fold"],
                "seconds": 1,
                "candidate": sp["candidate"],
            }
        )
    assert reason == "exhausted_search_space" and any(
        r["spec"]["level"] == 3 for r in rows
    )
    confirm = [
        r["spec"]
        for r in rows
        if r["spec"]["phase"] == "confirmation" and r["spec"]["family"] == "GRU96"
    ]
    assert {s["seed"] for s in confirm} == {42, 137, 271} and {
        s["fold"] for s in confirm
    } == {1, 2, 3}
    assert not any(r["spec"]["parent"] and r["spec"]["family"] == "TCN64" for r in rows)
    assert (
        p.proposal({**plan, "max_trials": 2}, rows, seen, 21600, lambda _: (1, 1))[1]
        == "trial_limit"
    )


def test_deadline_and_extension(job, monkeypatch):
    cfg = Campaign(profile="Night Adaptive").model_dump(mode="json")
    with store.db() as c:
        c.execute("UPDATE jobs SET created=? WHERE id=?", (time.time() - 21620, job))

    def no_child(*_, **__):
        raise AssertionError("child after deadline")

    monkeypatch.setattr(campaign_worker.subprocess, "Popen", no_child)
    assert (
        campaign_worker.supervise(job, cfg, lambda *_: None, lambda: None)["reason"]
        == "deadline"
    )
    orig = store.read(folder(job) / "clock.json")
    worker.control(job, "pause")
    with pytest.raises(ValueError):
        worker.control(job, "resume")
    campaign_worker.expire_waiting()
    assert detail(job)["state"] == "completed"
    extend(job, Extra(seconds=60))
    new = store.read(folder(job) / "clock.json")
    assert (
        new["deadline"] >= time.time() + 58
        and new["original_deadline"] == orig["deadline"]
        and new["compute"] == orig["compute"]
    )
    assert len(new["extensions"]) == 1


def test_read_through_atomic_replace(job, monkeypatch):
    from pathlib import Path

    path = folder(job) / "progress.json"
    store.save(path, {"stage": "screening"})
    original = Path.read_bytes
    calls = []

    def transient(p):
        calls.append(p)
        if len(calls) < 3:
            raise PermissionError("sharing violation")
        return original(p)

    monkeypatch.setattr(Path, "read_bytes", transient)
    assert store.read(path)["stage"] == "screening" and len(calls) == 3


@pytest.mark.parametrize("reason", ["temperature", "disk"])
def test_worker_resource_report(job, monkeypatch, reason):
    if reason == "temperature":
        store.save(
            store.STATE / "telemetry.json", {"gpu_temp_c": 95, "at": time.time()}
        )
    else:
        monkeypatch.setattr(
            worker.shutil, "disk_usage", lambda _: SimpleNamespace(free=0)
        )
    monkeypatch.setattr(
        worker,
        "dispatch",
        lambda *_: pytest.fail("resource limit should stop dispatch"),
    )
    worker.run_one(worker.claim())
    d = detail(job)
    assert d["stop_reason"] == "safety_stop" and d["reports"] == ["report"]
    assert d["errors"][-1]["message"] and d["state"] in ("paused", "failed")


@pytest.mark.parametrize("model", ["HALL-GRU", "HALL-TCN", "HALL-Transformer"])
def test_numerical_cuda_resume(job, tmp_path, model):
    import torch

    from hall import neural, research
    from hall.campaign_trials import AdaptiveTrain

    if not torch.cuda.is_available():
        pytest.skip("CUDA отсутствует")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 14)).astype("float32")
    y = rng.normal(size=(500, 1)).astype("float32")
    data = research.Sample(
        x,
        y,
        {"train": np.arange(40, 184), "validation": np.arange(224, 310)},
        x.mean(0),
        x.std(0),
        [5],
        {},
    )
    cfg = AdaptiveTrain(
        dataset="fixture",
        model=model,
        width=32,
        device="cuda",
        horizons=[300],
        epochs=3,
        batch=32,
    )
    a = tmp_path / "whole"
    b = tmp_path / "resumed"
    for dest in (a, b):
        store.save(dest / "preprocess.json", {"snapshot": "fixture", "fold": 0})
    neural.train_net(cfg, data, a, lambda *_: None, lambda: None)

    class Pause(Exception):
        pass

    def pause(kind, body):
        if kind == "epoch" and body["epoch"] == 1:
            raise Pause

    with pytest.raises(Pause):
        neural.train_net(cfg, data, b, pause, lambda: None)
    neural.train_net(cfg, data, b, lambda *_: None, lambda: None)
    original = torch.load(a / "checkpoint.pt", map_location="cpu", weights_only=True)
    resumed = torch.load(b / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert (
        original["step"] == resumed["step"] == 15
        and original["epoch"] == resumed["epoch"] == 3
    )
    for k in original["model"]:
        torch.testing.assert_close(
            original["model"][k], resumed["model"][k], rtol=1e-5, atol=2e-6
        )
    assert (
        original["scheduler"] == resumed["scheduler"]
        and original["scaler"] == resumed["scaler"]
    )


def test_full_custom_uses_night_development():
    cfg = Campaign(
        profile="Adaptive Custom", compute_seconds=300, development_scope="full"
    ).model_dump()
    plan = p.design(cfg, "test", {"summary": {}, "campaign": "test"})
    assert not plan["short"] and plan["limits"][0] == 49152
    with pytest.raises(ValueError):
        Campaign(profile="Night Adaptive", development_scope="month")


def test_legacy_provenance(job):
    store.save(
        folder(job) / "trials" / "abc" / "preprocess.json",
        {"config": {"fold": 0}, "bounds": {"inner": [3, 4]}},
    )
    rows = [
        {"seq": i, "kind": "epoch", "created": t, "body": {"step": 4}}
        for i, t in enumerate((2, 9))
    ]
    state = {
        "id": job,
        "snapshot": "test",
        "folds": [{}, {"bounds": {"inner": [3, 4]}}],
        "tasks": {"abc": {"started": 1, "ended": 5}},
        "results": [
            {
                "task": "abc",
                "fold": 1,
                "model": "GRU",
                "seed": 137,
                "scope": "walk-forward",
            }
        ],
    }
    trial_metrics.historical_events(rows, state)
    assert (
        rows[0]["body"]["corrected_fold"] == 1
        and rows[0]["body"]["original_config_fold"] == 0
        and rows[1]["body"]["confidence"] == "unknown"
    )
