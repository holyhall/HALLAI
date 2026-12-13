import json

from hall import adaptive_policy as policy
from hall import research_memory, store, worker
from hall.campaign import Campaign


def test_persistent_protocol(tmp_path, monkeypatch):
    for name in ("ROOT", "STATE", "DATA", "RUNS"):
        monkeypatch.setattr(store, name, tmp_path / name)
    store.ROOT.mkdir()
    store.init()
    cfg = Campaign(
        profile="Continuous Adaptive", compute_seconds=360000, repeat_until_stopped=True
    ).model_dump(mode="json")
    cid = store.submit("campaign", cfg)
    plan = policy.design(cfg, "v1", {"summary": {}, "campaign": "old"})
    plan.update(
        implementation="impl",
        execution={"fee": 4},
        continuous=True,
        wall_seconds=360000,
        exploration=0.3,
    )
    path = store.STATE / "campaigns" / cid
    path.mkdir(parents=True)
    store.save(path / "plan.json", plan)
    sp = policy.spec(plan, "LightGBM")
    row = {
        "task": sp["id"],
        "spec": sp,
        "skill": 0,
        "skill_ci": [-0.1, 0.1],
        "seconds": 1,
        "candidate": sp["candidate"],
        "fold": 0,
        "finance": {},
    }
    store.save(path / "progress.json", {"results": [row]})
    assert research_memory.sync() == research_memory.sync() == 1
    assert research_memory.prior(plan)[0]["exact"]
    assert not research_memory.prior({**plan, "implementation": "changed"})[0]["exact"]
    assert not research_memory.prior({**plan, "execution": {"fee": 2}})
    seen = {policy.spec(plan, k)["id"] for k in plan["families"]}
    plan.update(remembered_ids=list(seen), memory=[])
    attempted = set()
    for _ in range(12):
        d, _ = policy.proposal(plan, [row], attempted, 360000, lambda _: (1, 2))
        s = d["spec"]
        assert s["id"] not in attempted | seen
        attempted.add(s["id"])
    assert s["variant"].startswith("search-")
    monkeypatch.setattr(
        worker, "dispatch", lambda *args: {"reason": "trial_limit", "trials": 2}
    )
    worker.run_one(worker.claim())
    with store.db() as db:
        child = db.execute("SELECT config FROM jobs WHERE state='queued'").fetchone()
        assert json.loads(child[0])["previous_cycle"] == cid
