import numpy as np

from hall import cross


def test_asof_and_no_future_values():
    b = {
        "close": [100 + i * 0.2 for i in range(60)],
        "available_at": list(range(60, 3660, 60)),
    }
    p = {
        "close": [90 + i * 0.1 for i in range(55)],
        "available_at": list(range(90, 3390, 60)),
    }
    x = cross.align(b, p, 60, 30)
    assert x[0, 3] == 1 and x[3, 3] == 0 and x[3, 1] == 30 and x[-1, 3] == 1
    original = x[:30].copy()
    p["close"][31:] = [1000000] * len(p["close"][31:])
    np.testing.assert_array_equal(original, cross.align(b, p, 60, 30)[:30])
