from datetime import UTC, datetime

import numpy as np
import pytest

from hall import adaptive_policy, campaign_data, profit_policy
from hall.campaign import Campaign
from hall.config import Scenario
from hall.decision import Action, Rule, choose
from hall.sim import Ledger
from scripts.export_ai_context import snapshot


def plan(**opts):
    config = Campaign(profile="Adaptive Smoke", research_mode="profit", **opts)
    p = adaptive_policy.design(
        config.model_dump(), "code", {"summary": {}, "campaign": "archive"}
    )
    p["wall_seconds"] = 1800
    return p


def test_rule_and_risk_are_causal():
    rule = Rule(11, 15, volatility_multiple=2, confidence=0.6, cost_bps=10)
    assert rule.decide(11, 2, 0.8) == Action.HOLD
    assert rule.decide(-12, 2, 0.8) == Action.HOLD
    assert rule.decide(20, 11, 0.8) == Action.HOLD
    assert rule.decide(20, 2, 0.59) == Action.HOLD
    assert rule.decide(20, 2, 0.8) == Action.LONG
    assert rule.decide(-20, 2, 0.8) == Action.SHORT

    ledger = Ledger(Scenario(run="test", max_loss=0.5, gas_quote=0, balance=200), 60)
    ledger.quote(0, 100, 100, 100)
    ledger.signal(0, 20)
    ledger.quote(60, 100, 100, 100)
    ledger.quote(120, 99, 100, 99)
    assert ledger.result()["risk_locked"]
    assert ledger.result()["closed"] == 1
    ledger.signal(120, 20)
    assert ledger.pending is None


def test_calibration_cannot_replay_external_indices_or_choose_fragile_net():
    inner = np.arange(200)

    def replay(ix, pred, probability, rule, multiple):
        assert ix[0] > 50 and ix[-1] < 200
        return {
            "net": (1 if multiple == 1 else -1) if rule.active else 0,
            "drawdown": 0.01,
            "trades": 20 if rule.active else 0,
            "turnover": 100,
        }

    cfg = {"fee_bps": 4, "spread_bps": 2, "threshold_bps": 1}
    y = np.full(len(inner), 16.0)
    selected, _ = choose(inner, y, y, None, cfg, np.arange(207, 400), replay)
    assert not selected.active
    with pytest.raises(ValueError, match="внешнего блока"):
        choose(inner, y, y, None, cfg, np.arange(205, 400), replay)


@pytest.mark.parametrize("horizon", [300, 900, 1800, 3600])
def test_target_and_purge_for_each_horizon(horizon):
    n = 5000
    t = np.arange(n) * 60
    b = {"time": t, "split": n, "close": np.exp(np.arange(n) / 10000)}
    y = campaign_data.target(b, horizon)
    s = campaign_data.sample(b, np.ones((n, 1)), y, 0, horizon=horizon)
    purge = horizon // 60 + 2
    assert y[s.splits["evaluation"][0], 0] == pytest.approx(horizon / 60)
    assert s.splits["train"][-1] + purge < s.bounds["inner"][0]
    assert s.splits["validation"][-1] + purge < s.bounds["evaluation"][0]
    assert s.splits["evaluation"][-1] + purge < s.bounds["evaluation"][1]


def row(sp, *, net=0, n=0):
    return {
        "spec": sp,
        "fold": sp["fold"],
        "seed": sp["seed"],
        "scope": sp["phase"],
        "model": sp["model"],
        "task": sp["id"],
        "candidate": sp["candidate"],
        "seconds": 1,
        "skill": 0.5,
        "stress_net": net / 2,
        "finance": {
            "net": net,
            "net_return": net / 200,
            "net_ci": [net / 2, net],
            "drawdown": 0.01,
            "turnover": 100,
            "trades": n,
        },
        "context": {"horizon": sp["horizon"]},
    }


def test_profit_has_finite_plateau_and_zero_skips_promotion():
    p = plan(max_trials=500, horizons=[300, 3600], plateau_trials=2)
    rows, attempted = [], set()
    for _ in range(150):
        selection, reason = adaptive_policy.proposal(
            p, rows, attempted, 1800, lambda _: (1, 1)
        )
        if selection is None:
            break
        sp = selection["spec"]
        assert sp["id"] not in attempted
        attempted.add(sp["id"])
        rows.append(row(sp))
    assert reason == "exhausted_search_space"
    assert len(rows) < 100
    assert {r["spec"]["horizon"] for r in rows} == {300, 3600}
    assert not any(r["spec"]["phase"] == "scale" for r in rows)
    assert not any(r["positive_all"] for r in profit_policy.leaderboard(rows, p))


def test_confirmation_freezes_candidates_and_export_counts_current_state():
    p = plan(max_trials=100)
    base = adaptive_policy.spec(p, "LightGBM")
    rows = [row(base, net=10, n=20)]
    folds = p["confirm_folds"]
    for fold in folds:
        sp = adaptive_policy.spec(
            p, "LightGBM", fold=fold, phase="confirmation", parent=base["id"]
        )
        rows.append(row(sp, net=2, n=12))
    state = {
        "id": "campaign",
        "code": "git",
        "snapshot": "snap",
        "holdout": "locked",
        "policy_version": p["version"],
        "config": {"research_mode": "profit", "key": "secret"},
        "results": rows,
    }
    ranked = profit_policy.leaderboard(rows, p)
    assert len(ranked) == 1 and ranked[0]["positive_all"]
    selected, _ = adaptive_policy.proposal(
        p,
        rows,
        {r["task"] for r in rows},
        1800,
        lambda _: (1, 1),
    )
    assert selected["spec"]["phase"] == "confirmation"
    meta, members = snapshot("campaign", state, p, datetime.now(UTC))
    assert meta["trial_count"] == 4
    assert b"secret" not in members["campaign_config.json"]
    assert len(members["all_trials.csv"].splitlines()) == 5
