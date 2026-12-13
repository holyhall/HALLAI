import numpy as np
import pytest

from hall import data, research, store


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path)
    m = data.ingest(data.synthetic(), source="fixture", symbol="SYNTH", step=60)
    return m, data.bars(m["id"])


def test_seconds():
    assert (
        data.seconds("2024-01-01T03:00:00+03:00")
        == data.seconds(1704067200000000)
        == data.seconds(1704067200000)
    )
    with pytest.raises(ValueError):
        data.seconds("2024-01-01 03:00:00")


def test_ingestion(sample):
    m, b = sample
    assert b["available_at"][0] == b["time"][0] + 60
    assert data.ingest(data.synthetic(), source="fixture", symbol="SYNTH", step=60) == m
    a = list(data.aggregate(b, 60, 300))
    assert len(a) == 360 and a[0]["close"] == float(b["close"][4])
    content = data.synthetic(8).splitlines()
    result = data.ingest(
        b"\n".join(content[:4] + content[5:] + [content[1]]),
        source="fixture",
        symbol="SYNTH",
        step=60,
    )
    assert (result["duplicates"], result["missing"]) == (1, 1)


def test_future_invariance_and_purge(sample):
    _m, b = sample
    s = research.prepare(b, 60, [60, 300], 24)
    model = research.linear_fit(s, "Ridge")
    altered = {**b, "close": b["close"][:1300] + ["99999"] * 500}
    a = research.prepare(altered, 60, [60, 300], 24)
    np.testing.assert_array_equal(s.x[:1300], a.x[:1300])
    np.testing.assert_array_equal(
        research.linear_predict(model, s.x[:1300])[0][0],
        research.linear_predict(model, a.x[:1300])[0][0],
    )
    assert "holdout" not in s.splits
    for split, ix in s.splits.items():
        left, right = s.bounds[split]
        assert ix[0] - 23 - 16 >= left and ix[-1] + 5 < right
