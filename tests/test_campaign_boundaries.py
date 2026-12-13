import io
import zipfile
from datetime import date

import numpy as np
import pytest

from hall import campaign, campaign_data, campaign_final, campaign_paper, futures, store


def test_synthetic_reveal_and_forward_gate(tmp_path, monkeypatch):
    from hall.campaign_api import LiveDuration, run_paper

    for k, v in {
        "ROOT": tmp_path,
        "STATE": tmp_path / ".state",
        "DATA": tmp_path / "data",
        "RUNS": tmp_path / "runs",
    }.items():
        monkeypatch.setattr(store, k, v)
    store.init()
    ts = futures.utc(date(2022, 1, 1))
    symbol = "BTCUSDT"
    key = symbol + "-1m-2022-01-01"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        rows = [
            f"{(ts + i * 60) * 1000},100,101,99,100,1,{(ts + i * 60 + 60) * 1000 - 1},1,1,1,1,1"
            for i in range(1440)
        ]
        archive.writestr(key + ".csv", "\n".join(rows))
    raw = buf.getvalue()
    monkeypatch.setattr(
        futures,
        "fetch",
        lambda url, *args: (
            (store.digest(raw) + "  " + key + ".zip").encode()
            if url.endswith("CHECKSUM")
            else raw
        ),
    )
    part = futures.acquire(
        {
            "key": key + ".zip",
            "kind": "klines",
            "size": len(raw),
            "etag": "fixture",
            "day": "2022-01-01",
        }
    )
    m = futures.verify(
        {"parts": [part], "symbol": symbol, "start": ts, "end": ts + 86400}
    )
    assert [m["timeframes"][str(k)][0]["rows"] for k in (5, 15, 60)] == [288, 96, 24]
    b, x, _, names = campaign_data.build(m)
    assert len(x) == int(1440 * 0.85) and b["time"][-1] < b["holdout_time"]
    cfg = campaign.Campaign(profile="Smoke").model_dump(mode="json")
    job = store.submit("campaign", cfg)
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
            "snapshot": m["id"],
            "code": "fixture",
            "config": cfg,
        },
    )
    store.save(
        dest / "trials" / item["task"] / "preprocess.json",
        {
            "version": campaign_data.FEATURE_VERSION,
            "features": names,
            "mean": [0] * len(names),
            "scale": [1] * len(names),
            "config": {"dataset": m["id"], "model": "Zero", "horizons": [300]},
        },
    )
    campaign_final.freeze(job, "Zero")
    with pytest.raises(ValueError):
        run_paper(job, LiveDuration())
    campaign_final.request_reveal(job)
    result = campaign_final.reveal(job, lambda: None)
    assert (
        result["rows"] > 100
        and result["mae"] == 0
        and store.read(dest / "holdout.json")["start"] >= b["holdout_time"]
    )
    assert run_paper(job, LiveDuration(seconds=120))["state"] == "queued"


def test_forward_window_and_stale_feed():
    t0 = 1640995200
    candles = [
        [
            1000 * (t0 + i * 60),
            100,
            102,
            99,
            101,
            2,
            1000 * (t0 + 60 * i + 60) - 1,
            0,
            1,
            0,
            0,
            0,
        ]
        for i in range(181)
    ]
    rows = {kind: candles for kind in futures.KINDS[:3]}
    rows.update(
        fundingRate=[
            {"fundingTime": t0 * 1000, "fundingRate": ".0001", "markPrice": "100"}
        ],
        metrics=[{"timestamp": t0 * 1000, "sumOpenInterest": "10"}],
    )
    tape = {"received": t0 + 180 * 60 + 4, "rows": rows}
    b, aux = campaign_paper.unpack(tape)
    x, _ = campaign_data.feature_matrix(b, lambda kind, key: aux[kind])
    assert len(x) == 180 and np.isfinite(x).all()
    b["close"][-1] *= 1.005
    changed, _ = campaign_data.feature_matrix(b, lambda kind, key: aux[kind])
    np.testing.assert_array_equal(changed[:-1], x[:-1])
    with pytest.raises(ValueError):
        campaign_paper.unpack({**tape, "received": t0 + 185 * 60})


def test_windows_sharing_retry(tmp_path, monkeypatch):
    original = store.os.replace
    calls = []

    def transient(source, dest):
        calls.append(source)
        if len(calls) < 3:
            raise PermissionError("busy")
        original(source, dest)

    monkeypatch.setattr(store.os, "replace", transient)
    store.save(tmp_path / "live.json", {"value": 123})
    assert len(calls) == 3 and store.read(tmp_path / "live.json") == {"value": 123}
