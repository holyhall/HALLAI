import numpy as np

from hall.ensemble import accumulate, combine, weights


def test_redundant_members_are_discounted_and_regime_falls_back():
    actual = np.arange(64) % 7
    pair = actual + np.sin(actual)
    other = actual + np.cos(actual)
    fit = np.stack((pair, pair, other), axis=1)
    w = weights(fit, actual)
    assert w[0] == w[1] and np.isclose(w.sum(), 1)
    regime = np.zeros(len(actual), dtype=bool)
    result, metadata = combine("regime", fit, actual, fit, regime, regime)
    assert metadata["regime_weights"] == {}
    np.testing.assert_allclose(result, fit @ w)


def test_accumulator_prefix_gap_and_idle():
    t = np.array([0, 60, 120, 600, 660])
    p = np.array([20, 20, -20, 20, 0])
    v = np.ones(5)
    regime = np.zeros(5, dtype=bool)
    result = accumulate(t, p, v, v, regime, 12, 120)
    np.testing.assert_array_equal(
        result[:3], accumulate(t[:3], p[:3], v[:3], v[:3], regime[:3], 12, 120)
    )
    assert result[2] <= 0
    assert result[3] == result[0]
    assert result[4] == 0


def test_vote_has_no_unanimity_requirement():
    p = np.array([[12, 8, -9], [9, -9, 0]])
    result, _ = combine("vote", p, np.zeros(2), p, np.zeros(2), np.zeros(2))
    np.testing.assert_array_equal(result, [9, 0])
