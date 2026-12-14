import pytest

from scripts.audit_adaptive_finance import summarize


def report(rows):
    return {
        "id": "test",
        "snapshot": "test-development",
        "holdout": "locked",
        "plan": {"confirm_folds": [1, 2], "seeds": [42, 137], "execution": {}},
        "results": rows,
    }


def row(fold, seed, stress=0.5, complete=True, protocol=None):
    return {
        "candidate": "GRU96/base",
        "scope": "confirmation",
        "fold": fold,
        "seed": seed,
        "spec": {"level": 0, "model": "HALL-GRU"},
        "context": {"evaluation_protocol": protocol or str(fold)},
        "finance": {"net": 1.0, "complete": complete, "drawdown": 0.01, "trades": 2},
        "stress_net": stress,
    }


def test_requires_positive_base_and_stress_for_every_planned_fold_and_seed():
    rows = [row(fold, seed) for fold in (1, 2) for seed in (42, 137)]
    assert summarize(report(rows))["candidates"][0][
        "positive_on_all_confirmation_trials"
    ]

    rows[-1]["stress_net"] = -0.1
    candidate = summarize(report(rows))["candidates"][0]
    assert candidate["folds"][1]["mean_stress_net_usdt"] > 0
    assert not candidate["positive_on_all_confirmation_trials"]


def test_distinguishes_absent_from_unavailable_trials():
    rows = [row(1, 42), row(1, 137, complete=False), row(2, 42)]
    candidate = summarize(report(rows))["candidates"][0]
    assert candidate["unavailable"] == [(1, 137)]
    assert candidate["missing"] == [(2, 137)]
    assert candidate["folds"][0]["usable_trials"] == 1
    assert candidate["folds"][0]["planned_trials"] == 2
    assert not candidate["positive_on_all_confirmation_trials"]


@pytest.mark.parametrize(
    "rows, message",
    [
        ([row(1, 42), row(1, 42)], "повтор trial"),
        ([row(1, 42), row(1, 137, protocol="other")], "разные окна"),
    ],
)
def test_rejects_incompatible_confirmation_rows(rows, message):
    with pytest.raises(ValueError, match=message):
        summarize(report(rows))


def test_rejects_revealed_holdout():
    with pytest.raises(ValueError, match="закрытым holdout"):
        summarize({**report([]), "holdout": "revealed"})
