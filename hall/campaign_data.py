"""Causal features and purged evaluation blocks for the autonomous laboratory."""

from functools import lru_cache

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import futures, research

FEATURE_VERSION = "um-closed-v1"
WINDOW = 32
# Last input can be followed by one minute execution latency and five minutes in position.
FORWARD = 7


@lru_cache(maxsize=8192)
def checked_hash(path, mtime_ns, size):
    return futures.filehash(path)


class DataIntegrityError(ValueError):
    """An immutable data partition no longer matches the registered snapshot."""


def series(m, kind, cutoff, columns):
    if cutoff > m.get("research_until", cutoff):
        raise ValueError("Доступ за закрытую границу запрещён")
    tables = []
    for part in m["parts"]:
        if part["kind"] != kind or part["last"] < m["first"] or part["first"] >= cutoff:
            continue
        path = futures.root() / part["parquet"]
        stat = path.stat()
        if checked_hash(path, stat.st_mtime_ns, stat.st_size) != part["parquet_hash"]:
            raise DataIntegrityError(f"Изменилась партиция снимка {path.name}")
        tab = pq.read_table(
            path,
            columns=columns,
            filters=[("time", ">=", m["first"]), ("time", "<", cutoff)],
        )
        if len(tab):
            tables.append(tab)
    if not tables:
        return {k: np.empty(0) for k in columns}
    tab = pa.concat_tables(tables, promote_options="permissive")
    result = {k: tab[k].to_numpy() for k in columns}
    if np.any(np.diff(result["time"]) <= 0):
        raise ValueError(f"Пересечение времён {kind}")
    return result


def closed_bars(b, minutes):
    t = b["time"]
    i = np.flatnonzero(t % (minutes * 60) == 0)
    i = i[i + minutes <= len(t)]
    i = i[t[i + minutes - 1] - t[i] == 60 * (minutes - 1)]
    ix = i[:, None] + np.arange(minutes)
    return {
        "time": t[i],
        "available_at": t[i] + minutes * 60,
        "open": b["open"][i],
        "close": b["close"][i + minutes - 1],
        "high": b["high"][ix].max(1),
        "low": b["low"][ix].min(1),
        "volume": b["volume"][ix].sum(1),
    }


def asof(signal, times, values, max_age):
    if not len(times):
        return np.zeros(len(signal)), np.zeros(len(signal), bool)
    idx = np.searchsorted(times, signal, side="right") - 1
    ok = (idx >= 0) & (signal - times[np.maximum(idx, 0)] < max_age)
    return np.where(ok, values[np.maximum(idx, 0)], 0), ok


def feature_matrix(b, load_aux):
    t = b["available_at"]
    blocks = [research.features(b)]
    names = list(research.FEATURES)
    for minutes in (5, 15, 60):
        high = closed_bars(b, minutes)
        change = np.log(high["close"] / high["open"]) * 10000
        val, ok = asof(t, high["available_at"], change, minutes * 60)
        blocks.extend((val[:, None], ok[:, None]))
        names.extend((f"body_{minutes}m", f"valid_{minutes}m"))
    for kind, key, age in (
        ("markPriceKlines", "close", 60),
        ("indexPriceKlines", "close", 60),
        ("fundingRate", "rate", 9 * 3600),
        ("metrics", "oi", 600),
    ):
        aux = load_aux(kind, key)
        val, ok = asof(t, aux["available_at"], aux[key], age)
        if key == "close":
            val = np.log(np.where(ok, val, b["close"]) / b["close"]) * 10000
        elif key == "oi":
            val = np.log1p(val)
        else:
            val *= 10000
        blocks.extend((val[:, None], ok[:, None]))
        names.extend((kind, kind + "_valid"))
    return np.column_stack(blocks).astype("float32"), names


def build(m, holdout=False):
    # A timestamp-only scan fixes the split by observation count even across gaps.
    all_t = series(m, "klines", m["last"] + 60, ["time"])["time"]
    split = int(len(all_t) * 0.85)
    cutoff = int(all_t[split])
    end = int(all_t[-1]) + 60 if holdout else cutoff
    return build_period(m, end, split, cutoff)


def build_period(m, end, split, cutoff):
    b = series(
        m,
        "klines",
        end,
        ["time", "available_at", "open", "high", "low", "close", "volume"],
    )
    x, names = feature_matrix(
        b, lambda kind, key: series(m, kind, end, ["time", "available_at", key])
    )
    # Event charges use actual published settlement observations; dates without
    # a funding archive cannot be scored as zero-cost carry.
    b["funding"] = series(m, "fundingRate", end, ["time", "available_at", "rate"])
    b["funded_months"] = {p["day"] for p in m["parts"] if p["kind"] == "fundingRate"}
    b["mark"] = series(m, "markPriceKlines", end, ["time", "close"])
    b["split"] = split
    b["holdout_time"] = cutoff
    return b, x, target(b, 300), names


def target(b, horizon):
    n = horizon // 60
    close = b["close"]
    y = np.full((len(close), 1), np.nan, dtype="float32")
    y[:-n, 0] = 10000 * np.log(close[n:] / close[:-n])
    return y


def indices(t, left, right, cap, contiguous, window=WINDOW, forward=FORWARD):
    i = np.arange(left + window + research.WARMUP, right - forward)
    i = i[
        t[i + forward] - t[i - window - research.WARMUP]
        == (window + research.WARMUP + forward) * 60
    ]
    if len(i) < 16:
        raise ValueError("Недостаточно непрерывных баров для фолда")
    if len(i) > cap:
        if contiguous:
            # One predeclared continuous chronological block from the fold midpoint.
            a = (len(i) - cap) // 2
            i = i[a : a + cap]
        else:
            i = i[np.linspace(0, len(i) - 1, cap, dtype=int)]
    return i


def sample(
    b,
    x,
    y,
    fold,
    small=False,
    *,
    train_cap=None,
    inner_cap=None,
    outer_cap=None,
    window=WINDOW,
    eval_window=WINDOW,
    recent=False,
    bounds=None,
    horizon=300,
):
    n = b["split"]
    # Screening has its own early development block; every subsequent outer
    # evaluation is later than screening. Early stopping sees only an inner block.
    left, right = (bounds or [(0.36, 0.49), (0.49, 0.66), (0.66, 0.83), (0.83, 1.0)])[
        fold
    ]
    a, z = int(n * left), int(n * right)
    inner = int(a * 0.82)
    t = b["time"]
    cap = train_cap or (256 if small else 49152)
    forward = horizon // 60 + 2
    tr = indices(t, 0, inner, len(t) if recent else cap, False, window, forward)
    if recent:
        tr = tr[-cap:]
    va = indices(
        t, inner, a, inner_cap or (128 if small else 4096), True, eval_window, forward
    )
    ev = indices(
        t, a, z, outer_cap or (512 if small else 32768), True, eval_window, forward
    )
    # Statistics use only train rows, fitted once per fold.
    fit = x[tr[0] - window + 1 : inner] if recent else x[:inner]
    mean = fit.mean(0, dtype=np.float64).astype("float32")
    scale = fit.std(0, dtype=np.float64).astype("float32")
    scale[scale < 1e-6] = 1
    normalized = np.clip((x - mean) / scale, -12, 12)
    return research.Sample(
        normalized,
        y,
        {"train": tr, "validation": va, "evaluation": ev},
        mean,
        scale,
        [horizon // 60],
        {
            "fold_id": fold,
            "train": [0, inner],
            "inner": [inner, a],
            "evaluation": [a, z],
            "holdout_start": n,
        },
    )
