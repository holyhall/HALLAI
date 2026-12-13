"""Verified, content-addressed USD-M archives. UTC ranges are half-open."""

import calendar
import hashlib
import io
import json
import re
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from xml.etree import ElementTree

import numpy as np
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

from . import resources, store
from .sources import fetch

SITE = "https://data.binance.vision/"
BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?"
TERMS = (
    "https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md"
)
KINDS = ("klines", "markPriceKlines", "indexPriceKlines", "fundingRate", "metrics")
FORMAT = "um-1m-v2"
DAY = timedelta(days=1)


def root():
    return store.DATA / "futures-um"


def utc(d):
    return calendar.timegm(d.timetuple())


def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def quiet(*args):
    pass


def listing(prefix, tick):
    query = {"list-type": "2", "prefix": prefix}
    result = {}
    while True:
        doc = ElementTree.fromstring(fetch(BUCKET + urlencode(query), quiet, tick))
        for obj in doc.findall("{*}Contents"):
            key = obj.findtext("{*}Key")
            result[key] = (int(obj.findtext("{*}Size")), obj.findtext("{*}ETag"))
        token = doc.findtext("{*}NextContinuationToken")
        if not token:
            return result
        query["continuation-token"] = token


def inventory(symbol, first, last, tick=quiet):
    if (
        symbol not in ("BTCUSDT", "ETHUSDT")
        or not date(2019, 1, 1) <= first <= last < datetime.now(UTC).date()
    ):
        raise ValueError("Требуется завершённый период UTC")
    tasks = []
    for kind in KINDS:
        base = f"{kind}/{symbol}/" + ("1m/" if kind in KINDS[:3] else "")
        stem = symbol + ("-1m-" if kind in KINDS[:3] else f"-{kind}-")
        paths = {
            freq: f"data/futures/um/{freq}/{base}{stem}"
            for freq in ("daily", "monthly")
        }
        monthly = listing(paths["monthly"], tick)
        daily = {}
        for year in range(first.year, last.year + 1):
            # Daily objects are needed for missing months and partial edges.
            start = max(first, date(year, 1, 1))
            end = min(last, date(year, 12, 31))
            d = start
            while d <= end:
                month = d.strftime("%Y-%m")
                key = paths["monthly"] + month + ".zip"
                days = calendar.monthrange(d.year, d.month)[1]
                whole = d.day == 1 and date(d.year, d.month, days) <= end
                if key + ".CHECKSUM" in monthly and (whole or kind == "fundingRate"):
                    size, etag = monthly[key]
                    tasks.append(
                        {
                            "kind": kind,
                            "key": key,
                            "size": size,
                            "etag": etag,
                            "day": month,
                        }
                    )
                    d = date(d.year, d.month, days) + DAY
                    continue
                if year not in daily:
                    daily[year] = listing(paths["daily"] + str(year), tick)
                key = paths["daily"] + str(d) + ".zip"
                if key + ".CHECKSUM" in daily[year]:
                    size, etag = daily[year][key]
                    tasks.append(
                        {
                            "kind": kind,
                            "key": key,
                            "size": size,
                            "etag": etag,
                            "day": str(d),
                        }
                    )
                d += DAY
    if not any(t["kind"] == "klines" for t in tasks):
        raise ValueError("Нет проверяемых архивов свечей")
    return tasks


def normalize(raw, task):
    stem = Path(task["key"]).stem
    kind = task["kind"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        (info,) = z.infolist()
        if info.file_size > 32 * 2**20 or info.filename != stem + ".csv":
            raise ValueError(f"Схема ZIP: {stem}")
        content = z.read(info)
    header = content[:1].isalpha()
    tab = pcsv.read_csv(
        io.BytesIO(content),
        read_options=pcsv.ReadOptions(
            autogenerate_column_names=not header, use_threads=False
        ),
    )
    if not len(tab):
        raise ValueError(f"Пустой архив {stem}")

    def col(i):
        return tab.column(i).to_numpy()

    if kind in KINDS[:3]:
        if header and tab.column_names[:7] != [
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
        ]:
            raise ValueError(f"Заголовок свечей {stem}")
        if tab.num_columns != 12:
            raise ValueError("Ожидалось 12 колонок свечи")
        stamp = col(0).astype("int64")
        unit = 1000000 if stamp[0] >= 10**14 else 1000
        t = stamp // unit
        if np.any(stamp % (60 * unit)) or np.any(col(6) != (t + 60) * unit - 1):
            raise ValueError(f"Границы свечи {stem}")
        o, h, l, c, v = [col(i).astype(float) for i in range(1, 6)]
        if not all(np.isfinite(a).all() for a in (o, h, l, c, v)) or np.any(
            (l <= 0) | (v < 0) | (l > np.minimum(o, c)) | (h < np.maximum(o, c))
        ):
            raise ValueError(f"OHLCV {stem}")
        values = {
            "time": t,
            "available_at": t + 60,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
        }
    elif kind == "fundingRate":
        if tab.column_names != [
            "calc_time",
            "funding_interval_hours",
            "last_funding_rate",
        ]:
            raise ValueError("Схема funding")
        stamp = col(0)
        t = stamp // 1000
        values = {
            "time": t,
            "available_at": (stamp + 999) // 1000,
            "rate": col(2),
            "interval_h": col(1),
        }
    else:
        if not {"create_time", "symbol", "sum_open_interest"}.issubset(
            tab.column_names
        ) or set(tab["symbol"].unique().to_pylist()) != {stem.split("-")[0]}:
            raise ValueError("Схема open interest")
        t = tab["create_time"].to_numpy().astype("datetime64[s]").astype("int64")
        values = {
            "time": t,
            "available_at": t + 300,
            "oi": tab["sum_open_interest"].to_numpy(),
        }
    quality = {"reordered": int(np.sum(np.diff(t) < 0)), "duplicates": 0, "invalid": 0}
    period = task["day"]
    first = date.fromisoformat(period if len(period) == 10 else period + "-01")
    days = 1 if len(period) == 10 else calendar.monthrange(first.year, first.month)[1]
    if np.any((t < utc(first)) | (t >= utc(first) + 86400 * days)):
        raise ValueError(f"Время за пределами партиции {stem}")
    order = np.argsort(t, kind="stable")
    values = {k: np.asarray(a)[order] for k, a in values.items()}
    t = values["time"]
    dup = np.r_[False, np.diff(t) == 0]
    if np.any(dup):
        if any(np.any(a[1:][dup[1:]] != a[:-1][dup[1:]]) for a in values.values()):
            raise ValueError(f"Конфликт дубликатов {stem}")
        quality["duplicates"] = int(dup.sum())
        values = {k: a[~dup] for k, a in values.items()}
    valid = np.logical_and.reduce([np.isfinite(a) for a in values.values()])
    if kind == "metrics":
        valid &= values["oi"] > 0
    quality["invalid"] = int((~valid).sum())
    if not valid.any() or (kind != "metrics" and not valid.all()):
        raise ValueError(f"Недостоверное значение {stem}")
    return pa.table({k: a[valid] for k, a in values.items()}), quality


def acquire(task):
    key = task["key"]
    entry = root() / "catalog" / (key + ".json")
    old = store.read(entry) if entry.exists() else {}
    if old.get("etag") == task["etag"]:
        rawpath = root() / old["raw"]
        if rawpath.is_file() and filehash(rawpath) == old["sha256"]:
            part = root() / old["parquet"]
            if (
                old.get("format") == FORMAT
                and part.is_file()
                and filehash(part) == old["parquet_hash"]
            ):
                return old
            raw = rawpath.read_bytes()
        else:
            raw = None
    else:
        raw = None
    if raw is None:
        checksum = fetch(SITE + key + ".CHECKSUM", quiet, quiet).decode().split()
        if (
            len(checksum) != 2
            or not re.fullmatch("[0-9a-fA-F]{64}", checksum[0])
            or checksum[1].lstrip("*") != Path(key).name
        ):
            raise ValueError(f"Схема CHECKSUM {key}")
        raw = fetch(SITE + key, quiet, quiet)
        if store.digest(raw) != checksum[0].lower() or len(raw) != task["size"]:
            raise ValueError(f"SHA-256/размер {key}")
    digest = store.digest(raw)
    rawfile = f"raw/{digest}.zip"
    store.atomic(root() / rawfile, raw)
    tab, quality = normalize(raw, task)
    buf = io.BytesIO()
    pq.write_table(tab, buf, compression="zstd")
    parquet = buf.getvalue()
    phash = store.digest(parquet)
    part = f"parquet/{task['kind']}/{task['day']}/{phash}.parquet"
    store.atomic(root() / part, parquet)
    record = dict(
        **task,
        sha256=digest,
        raw=rawfile,
        parquet=part,
        parquet_hash=phash,
        format=FORMAT,
        rows=len(tab),
        quality=quality,
        first=tab["time"][0].as_py(),
        last=tab["time"][-1].as_py(),
    )
    store.save(entry, record)
    return record


def download(symbol, first, last, progress, tick=quiet):
    tasks = inventory(symbol, first, last, tick)
    # Allow for compressed raw, Parquet, matrices and training artifacts.
    missing = sum(
        t["size"]
        for t in tasks
        if not (root() / "catalog" / (t["key"] + ".json")).exists()
    )
    estimate = 512 * 2**20 + missing * 7
    b = resources.budget()
    if estimate > min(
        shutil.disk_usage(store.ROOT).free - b.reserve_gib * 2**30,
        b.storage_gib * 2**30 - resources.footprint(),
    ):
        raise OSError("Недостаточно места в бюджете для снимка")
    parts = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0, len(tasks), 8):
            tick()
            parts.extend(pool.map(acquire, tasks[i : i + 8]))
            progress(
                {
                    "done": len(parts),
                    "total": len(tasks),
                    "key": parts[-1]["key"],
                    "estimated_bytes": estimate,
                }
            )
    return {
        "symbol": symbol,
        "start": utc(first),
        "end": utc(last + DAY),
        "parts": parts,
    }


def verify(plan):
    from .campaign_data import closed_bars

    frames = {str(k): [] for k in (5, 15, 60)}
    times = []
    for p in plan["parts"]:
        if p["kind"] == "klines":
            tab = pq.read_table(
                root() / p["parquet"],
                filters=[("time", ">=", plan["start"]), ("time", "<", plan["end"])],
            )
            bars = {k: tab[k].to_numpy() for k in tab.column_names}
            times.append(bars["time"])
            for width in (5, 15, 60):
                agg = pa.table(closed_bars(bars, width))
                if not len(agg):
                    continue
                buf = io.BytesIO()
                pq.write_table(agg, buf, compression="zstd")
                raw = buf.getvalue()
                digest = store.digest(raw)
                rel = f"parquet/{width}m/{p['day']}/{digest}.parquet"
                if not (root() / rel).is_file() or filehash(root() / rel) != digest:
                    store.atomic(root() / rel, raw)
                frames[str(width)].append(
                    {"parquet": rel, "sha256": digest, "rows": len(agg)}
                )
    t = np.concatenate(times)
    if not len(t) or np.any(np.diff(t) <= 0):
        raise ValueError("Пересечение партиций или пустой снимок")
    gaps = [
        [int(a + 60), int(b)]
        for a, b in zip(t[:-1][np.diff(t) > 60], t[1:][np.diff(t) > 60], strict=True)
    ]
    if t[0] > plan["start"]:
        gaps.insert(0, [plan["start"], int(t[0])])
    manifest = dict(
        **plan,
        format=FORMAT,
        timeframes=frames,
        market="USD-M perpetual",
        source=SITE,
        terms=TERMS,
        attribution="Binance Vision · CC BY-NC-SA 4.0",
        rows=len(t),
        first=int(t[0]),
        last=int(t[-1]),
        gaps=gaps,
        missing_minutes=sum((b - a) // 60 for a, b in gaps),
        unpublished_tail_minutes=(plan["end"] - int(t[-1]) - 60) // 60,
    )
    identifier = store.digest(json.dumps(manifest, sort_keys=True).encode())[:24]
    manifest["id"] = identifier
    path = root() / "snapshots" / identifier / "manifest.json"
    if not path.exists():
        store.save(path, manifest)
    return manifest
