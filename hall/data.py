"""Immutable raw inputs and content-addressed closed-candle datasets."""

import csv
import io
import itertools
import json
import math
import re
import time
from datetime import datetime
from decimal import Decimal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import store

COLUMNS = ["time", "open", "high", "low", "close", "volume"]
INTERVALS = (1, 5, 15, 30, 60, 300)
MAX_ROWS = 150_000
MAX_BYTES = 16 * 1024**2


def seconds(value):
    """UTC epoch with exact second resolution; reject silently rounded instants."""
    s = str(value).strip()
    if not re.fullmatch(r"[0-9]+", s):
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None or dt.microsecond:
            raise ValueError("Нужен timestamp UTC с точностью до секунды")
        return int(dt.timestamp())
    n = int(s)
    divisor = 1_000_000 if n >= 10**14 else 1000 if n >= 10**11 else 1
    if n % divisor or not 946684800 <= n // divisor <= 4102444800:
        raise ValueError("Некорректная единица или точность timestamp")
    return n // divisor


def synthetic(count=1800):
    rng = np.random.default_rng(42)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    price = 100.0
    for i in range(count):
        close = price * math.exp(rng.normal(0, 0.0008))
        writer.writerow(
            [
                1704067200 + i * 60,
                f"{price:.8f}",
                f"{max(price, close) * 1.0001:.8f}",
                f"{min(price, close) * 0.9999:.8f}",
                f"{close:.8f}",
                f"{rng.gamma(2):.5f}",
            ]
        )
        price = close
    return out.getvalue().encode()


def rows_from(content, fmt, mapping):
    if fmt == "parquet":
        f = pq.ParquetFile(io.BytesIO(content))
        if (
            f.metadata.num_rows > MAX_ROWS
            or sum(
                f.metadata.row_group(i).total_byte_size for i in range(f.num_row_groups)
            )
            > 64 * 1024**2
        ):
            raise ValueError("Parquet превышает бюджет")
        for batch in f.iter_batches(
            batch_size=2048, columns=[mapping.get(k, k) for k in COLUMNS]
        ):
            yield from batch.to_pylist()
    else:
        yield from csv.DictReader(io.StringIO(content.decode("utf-8-sig")))


def ingest(
    content,
    *,
    source,
    symbol,
    step,
    fmt="csv",
    mapping=None,
    origin=None,
    raw=None,
    recipe_extra=None,
    arrivals=None,
):
    if not re.fullmatch(r"[A-Z0-9_-]{1,24}", symbol) or step not in INTERVALS:
        raise ValueError("Неверный инструмент или интервал")
    if len(content) > MAX_BYTES:
        raise ValueError("Превышен размер файла")
    mapping = mapping or {}
    unique = {}
    duplicates = 0
    for idx, row in enumerate(rows_from(content, fmt, mapping)):
        if idx >= MAX_ROWS:
            raise ValueError("Превышен лимит строк")
        try:
            t, *numbers = [row[mapping.get(k, k)] for k in COLUMNS]
            t = seconds(t)
            op, hi, lo, cl, vol = values = tuple(Decimal(str(v)) for v in numbers)
            if not all(v.is_finite() and abs(v) <= Decimal("1e16") for v in values):
                raise ValueError("Нечисловое значение")
            if (
                min(lo, op, cl) <= 0
                or not lo <= min(op, cl) <= max(op, cl) <= hi
                or vol < 0
                or t % step
            ):
                raise ValueError("OHLCV или сетка времени")
            if t + step > time.time():
                raise ValueError("Свеча ещё не закрыта")
            if t in unique:
                if unique[t] != values:
                    raise ValueError("Конфликт строк с одним timestamp")
                duplicates += 1
            unique[t] = values
        except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Строка {idx + 2}: {exc}") from exc
    if not unique:
        raise ValueError("Пустая выборка")
    raw = raw if raw is not None else content
    raw_sha = store.digest(raw)
    recipe = {
        "version": 1,
        "source": source,
        "symbol": symbol,
        "step": step,
        "raw_sha256": raw_sha,
        "mapping": mapping,
        "format": fmt,
    }
    if recipe_extra:
        recipe["transform"] = recipe_extra
    if arrivals is not None:
        recipe["clock"] = "observed-v1"
    key = source + "-" + store.digest(json.dumps(recipe, sort_keys=True).encode())[:16]
    dest = store.DATA / key
    if (dest / "manifest.json").exists():
        return store.read(dest / "manifest.json")
    timestamps = sorted(unique)
    cols = {
        "time": timestamps,
        "available_at": [
            max(t + step, arrivals[t]) if arrivals is not None else t + step
            for t in timestamps
        ],
    }
    if arrivals is not None:
        cols["received_at"] = [arrivals[t] for t in timestamps]
    for j, k in enumerate(COLUMNS[1:]):
        cols[k] = [str(unique[t][j]) for t in timestamps]
    table = pa.table(cols)
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf, compression="zstd")
    encoded = buf.getvalue().to_pybytes()
    store.atomic(dest / "bars.parquet", encoded)
    store.atomic(dest / "raw.bin", raw)
    gaps = [
        {"after": a, "missing": (b - a) // step - 1}
        for a, b in itertools.pairwise(timestamps)
        if b - a > step
    ]
    manifest = dict(
        recipe,
        id=key,
        rows=len(unique),
        start=timestamps[0],
        end=timestamps[-1] + step,
        duplicates=duplicates,
        gaps=gaps[:250],
        gap_count=len(gaps),
        missing=sum(g["missing"] for g in gaps),
        size_bytes=len(raw) + len(encoded),
        derived_sha256=store.digest(encoded),
        origin=origin,
        received_at=time.time(),
        availability="observed receive time"
        if arrivals is not None
        else "open_time + interval; historical assumption",
    )
    store.save(dest / "manifest.json", manifest)
    return manifest


def manifest(identifier):
    return store.read(store.DATA / store.safe_id(identifier) / "manifest.json")


def datasets():
    return sorted(
        (store.read(p) for p in store.DATA.glob("*/manifest.json")),
        key=lambda x: -x["received_at"],
    )


def original(raw_sha):
    for m in datasets():
        if m["raw_sha256"] == raw_sha:
            return store.DATA / m["id"] / "raw.bin"
    raise FileNotFoundError("Не найден исходный снимок")


def bars(identifier):
    return pq.read_table(
        store.DATA / store.safe_id(identifier) / "bars.parquet"
    ).to_pydict()


def aggregate(rows, source_step, target_step):
    if target_step < source_step or target_step % source_step:
        raise ValueError("Недопустимый интервал")
    buckets = {}
    for i, t in enumerate(rows["time"]):
        buckets.setdefault(t // target_step * target_step, []).append(i)
    for t, ids in buckets.items():
        if len(ids) != target_step // source_step:
            continue
        yield {
            "time": t,
            "open": float(rows["open"][ids[0]]),
            "close": float(rows["close"][ids[-1]]),
            "high": max(float(rows["high"][i]) for i in ids),
            "low": min(float(rows["low"][i]) for i in ids),
            "volume": sum(float(rows["volume"][i]) for i in ids),
        }
