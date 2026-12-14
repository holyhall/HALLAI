import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np
import pytest

from hall import adaptive_policy as policy
from hall import campaign_api, store
from hall.campaign import Campaign, folder
from hall.campaign_trials import evaluate
from hall.decision import Rule
from hall.meta import blocks
from hall.shadow import accumulated, opportunities
from hall.trial_metrics import fingerprint, stamps_hash

pytest_plugins = ["tests.test_api"]


def market(slope):
    t = 1704067200 + np.arange(700) * 60
    price = 100 + np.arange(len(t)) * slope
    return {
        "time": t,
        "available_at": t + 60,
        "open": price,
        "high": price,
        "low": price,
        "close": price,
        "volume": np.ones(len(t)),
        "split": len(t),
        "funding": {"available_at": np.array([], dtype=int), "rate": np.array([])},
        "funded_months": {"2024-01"},
        "mark": {"time": np.array([], dtype=int), "close": np.array([])},
    }


def execution(**updates):
    return dict(
        {
            "horizon": 300,
            "delay_s": 1,
            "virtual_balance": 200,
            "position_size": 100,
            "fee_bps": 4,
            "spread_bps": 2,
            "slippage_bps": 1,
            "threshold_bps": 1,
            "max_drawdown": 0.1,
            "max_loss": 20,
            "funding_bps_day": 10,
        },
        **updates,
    )


@pytest.mark.parametrize("slope", [0, -0.1, 0.1])
def test_opportunities_match_isolated_ledger(slope):
    b = market(slope)
    ix = np.array([80])
    for mult in (1, 2):
        labels, end = opportunities(b, ix, execution(), mult)
        for col, sign in enumerate((1, -1)):
            result = evaluate(
                b, ix, np.array([sign]), execution(), mult, rule=Rule(0, 0)
            )
            assert result["net"] == pytest.approx(labels[0, col], abs=1e-8)
            assert end[0, col] == b["available_at"][80] + 300
        if slope == 0:
            assert (labels < 0).all()
        elif slope > 0:
            assert labels[0, 0] > 0 > labels[0, 1]
        else:
            assert labels[0, 1] > 0 > labels[0, 0]


def test_shadow_gap_unknown_funding_and_drawdown():
    b = market(-0.2)
    ix = np.array([80])
    for side, sign in enumerate((1, -1)):
        cfg = execution(max_loss=0.05, funding_bps_day=None)
        expected = evaluate(b, ix, [sign], cfg, 1, rule=Rule(0, 0))
        result, _ = opportunities(b, ix, cfg)
        assert result[0, side] == pytest.approx(expected["net"], abs=1e-8)
    b["funded_months"].clear()
    assert np.isnan(opportunities(b, ix, execution(funding_bps_day=None))[0]).all()
    b["time"][83:] += 60
    assert np.isnan(opportunities(b, ix, execution())[0]).all()


def test_accumulator_prefix_and_oof_purge():
    times = np.array([0, 60, 120, 180, 600, 660])
    values = np.array([1, 2, 3, -4, 1, 0])
    result = accumulated(times, values)
    assert np.array_equal(result[:3], accumulated(times[:3], values[:3]))
    assert 2 < result[2] < 3 and result[3] < result[2]
    assert result[4] == 1 and 0 < result[5] < 1
    for train, target in blocks(np.arange(1000), 62):
        assert train[-1] + 62 < target[0]


def test_judge_promotes_predictor_with_no_trades():
    cfg = Campaign(profile="Adaptive Smoke", research_mode="intelligence").model_dump()
    plan = policy.design(cfg, "code", {"campaign": "archive", "summary": {}})
    plan.update(wall_seconds=1800, max_trials=150)
    spec = policy.spec(plan, "GRU96")
    attempted = {policy.spec(plan, fam)["id"] for fam in plan["families"]}
    row = {
        "spec": spec,
        "task": spec["id"],
        "seconds": 1,
        "candidate": spec["candidate"],
        "fold": 0,
        "skill": 0.005,
        "skill_ci": [-0.001, 0.01],
        "stress_net": 0,
        "finance": {
            "net": 0,
            "net_return": 0,
            "trades": 0,
            "turnover": 0,
            "drawdown": 0,
        },
    }
    chosen, _ = policy.proposal(plan, [row], attempted, 1700, lambda _: (1, 1))
    assert chosen["spec"]["phase"] == "predictive-scale"
    assert chosen["spec"]["level"] == 1
    attempted.add(chosen["spec"]["id"])
    later, _ = policy.proposal(plan, [row], attempted, 1700, lambda _: (1, 1))
    assert later["spec"]["id"] not in attempted


def test_full_zip_endpoint_and_compact(client):
    job = campaign_api.create(Campaign(profile="Adaptive Smoke"))["id"]
    other = campaign_api.create(Campaign(profile="Adaptive Smoke"))["id"]
    dest = folder(job)
    times = np.arange(1704100000, 1704100000 + 60 * 50, 60)
    buf = io.BytesIO()
    np.savez_compressed(buf, available_at=times, forecast_bps=np.ones(len(times)))
    raw = buf.getvalue()
    store.atomic(dest / "trials" / "one" / "predictions.npz", raw)
    row = {
        "task": "one",
        "candidate": "Ridge/base",
        "model": "Ridge",
        "fold": 0,
        "scope": "screening",
        "seed": 42,
        "seconds": 1,
        "spec": {"family": "Ridge", "level": 0},
        "start": int(times[0]),
        "end": int(times[-1]),
        "rows": len(times),
        "context": {
            "horizon": 300,
            "dataset_hash": "sample",
            "evaluation_protocol": fingerprint(
                ["sample", stamps_hash(times), [300], "MAE-bps/1"]
            ),
        },
        "finance": {"net": 0},
        "stress_net": 0,
        "predictions_sha256": store.digest(raw),
    }
    store.save(
        dest / "progress.json",
        {
            "id": job,
            "stage": "screening",
            "holdout": "locked",
            "snapshot": "sample",
            "code": "commit",
            "policy_version": "adaptive-mae/1",
            "config": {},
            "results": [row],
        },
    )
    store.save(dest / "plan.json", {"version": "adaptive-mae/1"})
    for compact in (False, True):
        response = client.get(
            f"/api/campaigns/{job}/ai-context", params={"compact": compact}
        )
        assert response.status_code == 200, response.text[:600]
        assert response.headers["content-type"] == "application/zip"
        with ZipFile(io.BytesIO(response.content)) as archive:
            assert archive.testzip() is None
            manifest = json.loads(archive.read("manifest.json"))
            assert manifest["campaign_id"] == job and manifest["provisional"]
            assert ("raw_predictions/one.npz" in archive.namelist()) != compact
            for name, spec in manifest["files"].items():
                assert spec["sha256"] == hashlib.sha256(archive.read(name)).hexdigest()
    assert client.get(f"/api/campaigns/{other}/ai-context").status_code == 409
    assert client.get("/api/campaigns/%2e%2e/ai-context").status_code in (404, 422)
