import io
import zipfile

import numpy as np
import pytest

from hall import futures as f
from hall import store
from hall.campaign_data import asof, closed_bars, indices


def test_checked_cache_and_repair(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path)
    stem = "BTCUSDT-1m-2022-01-01"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(stem + ".csv", "1640995200000,1,2,1,2,5,1640995259999,3,4,0,0,0\n")
    raw = buf.getvalue()
    task = {
        "kind": "klines",
        "key": stem + ".zip",
        "size": len(raw),
        "etag": "v1",
        "day": "2022-01-01",
    }
    calls = []

    def load(url, *args):
        calls.append(url)
        return (
            (store.digest(raw) + "  " + stem + ".zip").encode()
            if url.endswith("CHECKSUM")
            else raw
        )

    monkeypatch.setattr(f, "fetch", load)
    r = f.acquire(task)
    assert f.acquire(task) == r and len(calls) == 2
    (f.root() / r["parquet"]).write_bytes(b"damage")
    assert f.acquire(task) == r and len(calls) == 2
    (f.root() / r["raw"]).write_bytes(b"damage")
    assert f.acquire(task) == r and len(calls) == 4
    plan = {
        "symbol": "BTCUSDT",
        "start": r["first"],
        "end": r["first"] + 60,
        "parts": [r],
    }
    m = f.verify(plan)
    assert f.verify(plan) == m and m["rows"] == 1
    monkeypatch.setattr(
        f,
        "fetch",
        lambda url, *args: (
            b"0" * 64 + b"  " + (stem + ".zip").encode()
            if url.endswith("CHECKSUM")
            else raw
        ),
    )
    with pytest.raises(ValueError, match="SHA-256"):
        f.acquire({**task, "etag": "v2"})


def test_closed_frames_and_purge():
    t = np.arange(1000) * 60
    v = np.arange(1000) + 1.0
    bars = {"time": t, "open": v, "high": v, "low": v, "close": v, "volume": v}
    frame = closed_bars(bars, 60)
    x, ok = asof(t, frame["available_at"], frame["close"], 3600)
    assert not ok[59] and x[60] == 60
    tr = indices(t, 0, 400, 200, False)
    ev = indices(t, 400, 700, 200, True)
    assert tr.max() + 7 < 400 < ev.min() - 32
    t[300:] += 60
    assert not any(i - 48 < 300 <= i + 7 for i in indices(t, 0, 700, 1000, False))
