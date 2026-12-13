"""Backward as-of join for contemporaneous market context."""

import numpy as np

from . import data

COLUMNS = [
    "peer_return_bps",
    "peer_age_s",
    "peer_corr_16",
    "peer_missing",
    "peer_corr_missing",
]


def align(b, peer, step, max_age):
    t = np.asarray(b["available_at"])
    clock = np.asarray(peer["available_at"])
    index = np.searchsorted(clock, t, side="right") - 1
    safe = np.maximum(index, 0)
    age = t - clock[safe]
    valid = (index >= 1) & (age >= 0) & (age <= max_age)
    valid &= clock[safe] - clock[np.maximum(safe - 1, 0)] == step
    price = np.log(np.asarray(peer["close"], float))
    r = np.where(valid, 10000 * (price[safe] - price[np.maximum(safe - 1, 0)]), 0)
    x = np.log(np.asarray(b["close"], float))
    primary = np.diff(x, prepend=x[0]) * 10000
    corr = np.zeros(len(t))
    known = np.zeros(len(t), bool)
    if len(t) >= 16:
        windows = np.lib.stride_tricks.sliding_window_view
        a = windows(primary, 16)
        v = windows(r, 16)
        av = a - a.mean(1, keepdims=True)
        bv = v - v.mean(1, keepdims=True)
        denom = np.sqrt((av**2).sum(1) * (bv**2).sum(1))
        good = (
            windows(valid, 16).all(1) & (denom > 1e-8) & (t[15:] - t[:-15] == 15 * step)
        )
        corr[15:] = np.divide(
            (av * bv).sum(1), denom, out=np.zeros_like(denom), where=good
        )
        known[15:] = good
    return np.column_stack((r, np.where(valid, age, 0), corr, ~valid, ~known)).astype(
        "float32"
    )


def context(config, manifest, b):
    if not config.companion:
        return None
    other = data.manifest(config.companion)
    if (
        other["source"] != manifest["source"]
        or other["step"] != manifest["step"]
        or other["symbol"] == manifest["symbol"]
    ):
        raise ValueError(
            "Для контекста выберите другой инструмент того же источника и интервала"
        )
    x = align(b, data.bars(other["id"]), manifest["step"], config.max_age_s)
    if x[:, 3].min() > 0:
        raise ValueError("Нет пересечения по времени с контекстным рынком")
    return x
