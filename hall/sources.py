import csv
import hashlib
import io
import json
import random
import time
import zipfile
from datetime import UTC, date, datetime, timedelta
from urllib import error, request

from . import data, store
from .config import Archive, Collector

ARCHIVE = "https://data.binance.vision/data/spot/daily/klines"
LIVE = "https://data-api.binance.vision/api/v3/klines"
STORM = "https://api.storm.tg/api/markets"
LIMIT = 16 * 1024**2


def fetch(url, log, boundary):
    for attempt in range(3):
        try:
            with request.urlopen(
                request.Request(
                    url, headers={"User-Agent": "HALL-Quant-Lab/1.0", "Accept": "*/*"}
                ),
                timeout=12,
            ) as res:
                total = int(res.headers.get("Content-Length", 0))
                parts = bytearray()
                while chunk := res.read(65536):
                    boundary()
                    parts.extend(chunk)
                    if len(parts) > LIMIT:
                        raise ValueError("Источник превысил лимит 16 МиБ")
                    if total or len(parts) > 65536:
                        log(
                            "transfer", {"received": len(parts), "total": total or None}
                        )
                return bytes(parts)
        except (error.URLError, TimeoutError) as exc:
            status = getattr(exc, "code", None)
            if attempt == 2 or (status and status < 500 and status != 429):
                raise
            delay = (
                float(exc.headers.get("Retry-After", 2**attempt))
                if status == 429
                else 2**attempt + random.random()
            )
            if delay > 20:
                raise
            log("retry", {"attempt": attempt + 1, "error": str(exc), "wait_s": delay})
            time.sleep(delay)
    raise RuntimeError("Источник недоступен")


def normalize_klines(rows, step):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(data.COLUMNS)
    for row in rows:
        if len(row) != 12:
            raise ValueError("Неизвестная схема kline")
        t = data.seconds(row[0])
        unit = 1000000 if int(row[0]) >= 10**14 else 1000
        if int(row[6]) != (t + step) * unit - 1:
            raise ValueError("Неверное время закрытия свечи")
        w.writerow([t, *row[1:6]])
    return out.getvalue().encode()


def archive(cfg, log, boundary):
    c = Archive.model_validate(cfg)
    first = date.fromisoformat(c.day)
    last = date.fromisoformat(c.end_day) if c.end_day else first
    count = (last - first).days + 1
    if (
        not 1 <= count <= 31
        or count * 86400 // c.step > data.MAX_ROWS
        or last >= datetime.now(UTC).date()
    ):
        raise ValueError("Выберите до 31 завершённого дня в пределах 150 000 свечей")
    parts = []
    for offset in range(count):
        boundary()
        day = str(first + timedelta(days=offset))
        interval = {1: "1s", 60: "1m", 300: "5m"}[c.step]
        url = f"{ARCHIVE}/{c.symbol}/{interval}/{c.symbol}-{interval}-{day}.zip"
        cached = next(
            (
                m
                for m in data.datasets()
                if m["origin"] == url and m["source"] == "binance"
            ),
            None,
        )
        m = cached or archive_day({**cfg, "day": day}, log, boundary)
        parts.append(m["id"])
        log(
            "part",
            {"day": day, "done": offset + 1, "total": count, "cached": bool(cached)},
        )
    from .builder import combine

    return combine(parts, c.step)


def archive_day(cfg, log, boundary):
    c = Archive.model_validate(cfg)
    if date.fromisoformat(c.day) >= datetime.now(UTC).date():
        raise ValueError("Выберите завершённый день UTC")
    interval = {1: "1s", 60: "1m", 300: "5m"}[c.step]
    stem = f"{c.symbol}-{interval}-{c.day}"
    url = f"{ARCHIVE}/{c.symbol}/{interval}/{stem}.zip"
    expected = fetch(url + ".CHECKSUM", log, boundary).decode().split()[0].lower()
    raw = fetch(url, log, boundary)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Контрольная сумма Binance не совпала")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if len(z.infolist()) != 1:
            raise ValueError("Ожидался один CSV")
        obj = z.infolist()[0]
        if obj.filename != stem + ".csv" or obj.file_size > 32 * 1024**2:
            raise ValueError("Неожиданный файл в архиве")
        with z.open(obj) as f:
            content = normalize_klines(
                csv.reader(io.TextIOWrapper(f, encoding="utf-8")), c.step
            )
    return data.ingest(
        content, source="binance", symbol=c.symbol, step=c.step, origin=url, raw=raw
    )


def poll(symbol, limit, interval, log, boundary):
    unit = {"1s": 1, "1m": 60, "5m": 300}[interval]
    url = f"{LIVE}?symbol={symbol}&interval={interval}&limit={limit}"
    payload = json.loads(fetch(url, log, boundary))
    received = time.time()
    if not isinstance(payload, list):
        raise ValueError("Неверный формат источника")  # noqa: TRY004 - malformed remote data, not a caller type error
    closed = [r for r in payload if int(r[6]) / 1000 < received]
    if not closed or received - (data.seconds(closed[-1][0]) + unit) > max(
        12, unit * 2
    ):
        raise ValueError("Источник вернул устаревшие свечи")
    return closed, received


def collect(job, cfg, log, boundary):
    c = Collector.model_validate(cfg)
    start = time.monotonic()
    path = store.RUNS / job / "stream.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    if path.exists():
        for line in path.read_text().splitlines():
            item = json.loads(line)
            records[item["row"][0]] = item["row"]
    while time.monotonic() - start < c.seconds:
        boundary()
        rows, received = poll(c.symbol, 12, "1s", log, boundary)
        with path.open("a", encoding="utf-8") as f:
            for r in rows:
                if r[0] not in records:
                    records[r[0]] = r
                    f.write(json.dumps({"row": r, "received_at": received}) + "\n")
        log(
            "heartbeat",
            {
                "rows": len(records),
                "lag_s": received - data.seconds(rows[-1][0]) - 1,
                "received": received,
            },
        )
        time.sleep(2)
    rows = sorted(records.values(), key=lambda r: r[0])
    raw = path.read_bytes()
    arrivals = {
        data.seconds(r["row"][0]): r["received_at"]
        for r in map(json.loads, raw.splitlines())
    }
    return data.ingest(
        normalize_klines(rows, 1),
        source="collector",
        symbol=c.symbol,
        step=1,
        origin=LIVE,
        raw=raw,
        arrivals=arrivals,
    )


def storm(log, boundary):
    checked = time.time()
    try:
        raw = json.loads(fetch(STORM, log, boundary))
        if not isinstance(raw, list) or not all(
            isinstance(m, dict) and "address" in m and "amm" in m for m in raw
        ):
            raise ValueError("Схема Storm изменилась")
        result = {"status": "verified", "count": len(raw), "markets": raw}
    except (ValueError, error.URLError, TimeoutError) as exc:
        result = {"status": "offline", "error": str(exc), "markets": []}
    result.update(
        source=STORM, checked=checked, historical_fees="missing", schema="markets/1"
    )
    store.save(store.STATE / "storm.json", result)
    return {"status": result["status"], "checked": checked}


def run_source(kind, job, cfg, log, boundary):
    if kind == "storm":
        return storm(log, boundary)
    if kind == "fixture":
        m = data.ingest(data.synthetic(), source="fixture", symbol="SYNTH", step=60)
    elif kind == "archive":
        m = archive(cfg, log, boundary)
    elif kind == "build":
        from .builder import combine

        m = combine(cfg["ids"], cfg["step"], cfg.get("start"), cfg.get("end"))
    elif kind == "collector":
        m = collect(job, cfg, log, boundary)
    else:
        path = store.STATE / "uploads" / store.safe_id(cfg["blob"])
        try:
            content = path.read_bytes()
        except FileNotFoundError:
            content = data.original(cfg["blob"]).read_bytes()
        if cfg.get("layout") == "trades":
            from .builder import import_trades

            m = import_trades(
                content,
                cfg["symbol"],
                cfg["step"],
                cfg.get("mapping", {}),
                cfg["format"],
                cfg.get("synthetic", False),
            )
        else:
            m = data.ingest(
                content,
                source="fixture-file" if cfg.get("synthetic") else "import",
                symbol=cfg["symbol"],
                step=cfg["step"],
                fmt=cfg["format"],
                mapping=cfg.get("mapping"),
            )
    return {"dataset": m["id"], "rows": m["rows"]}
