import asyncio
import csv
import io
import json
import os
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import data, store, worker
from .config import Archive, Collector, Scenario, Search, Strict, Train
from .doctor import hardware


@asynccontextmanager
async def lifespan(app):
    store.init()
    proc = None
    (store.STATE / "worker.stop").unlink(missing_ok=True)

    def spawn():
        with (store.STATE / "worker.log").open("a", encoding="utf-8") as log:
            return subprocess.Popen(
                [sys.executable, "-m", "hall.worker"],
                env={**os.environ, "HALL_PARENT": str(os.getpid()), "PYTHONUTF8": "1"},
                stdout=log,
                stderr=log,
                cwd=Path(__file__).resolve().parents[1],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

    watch = None
    if os.environ.get("HALL_NO_WORKER") != "1":
        proc = spawn()

        async def supervise_worker():
            nonlocal proc
            from .campaign_worker import kill_tree

            restarts = []
            launched = time.time()
            while True:
                await asyncio.sleep(2)
                beat = store.STATE / "heartbeat.json"
                seen = max(launched, beat.stat().st_mtime if beat.exists() else 0)
                if proc.poll() is None and time.time() - seen > 90:
                    await asyncio.to_thread(kill_tree, proc)
                if proc.poll() is not None:
                    restarts = [t for t in restarts if time.monotonic() - t < 300]
                    if len(restarts) >= 3:
                        store.save(
                            store.STATE / "worker-failure.json",
                            {"at": time.time(), "reason": "3 перезапуска за 5 минут"},
                        )
                        return
                    restarts.append(time.monotonic())
                    proc = spawn()
                    launched = time.time()

        watch = asyncio.create_task(supervise_worker())
    try:
        yield
    finally:
        if watch:
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)
        if proc and proc.poll() is None:
            (store.STATE / "worker.stop").touch()
            try:
                await asyncio.to_thread(proc.wait, 20)
            except subprocess.TimeoutExpired:
                from .campaign_worker import kill_tree

                await asyncio.to_thread(kill_tree, proc)


app = FastAPI(
    title="HALL QUANT LAB",
    version="1.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)
from .campaign_api import router as campaign_router

app.include_router(campaign_router)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)


@app.middleware("http")
async def local_gate(req: Request, next_call):
    if req.method not in ("GET", "HEAD", "OPTIONS"):
        origin = req.headers.get("origin")
        valid = {
            "http://" + req.headers.get("host", ""),
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        }
        if (origin and origin not in valid) or req.headers.get(
            "x-hall-client"
        ) != "local":
            return JSONResponse({"detail": "Разрешён только локальный клиент"}, 403)
        length = req.headers.get("content-length", "")
        if not length.isdecimal() or int(length) > data.MAX_BYTES + 65536:
            return JSONResponse(
                {"detail": "Превышен размер запроса или отсутствует Content-Length"},
                413,
            )
    response = await next_call(req)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.exception_handler(ValueError)
async def bad(req, exc):
    return JSONResponse({"detail": str(exc)}, 422)


@app.exception_handler(FileNotFoundError)
@app.exception_handler(KeyError)
async def absent(req, exc):
    return JSONResponse({"detail": "Объект не найден"}, 404)


def submit(kind, cfg, priority=0):
    return {"id": store.submit(kind, cfg, priority), "state": "queued"}


@app.get("/api/health")
def health():
    path = store.STATE / "heartbeat.json"
    h = store.read(path) if path.exists() else {}
    return {
        "status": "ok",
        "mode": "paper",
        "worker": time.time() - h.get("at", 0) < 6,
        "at": time.time(),
    }


@app.get("/api/system")
def system():
    path = store.STATE / "hardware.json"
    return dict(hardware(), gpu=store.read(path) if path.exists() else None, **health())


@app.get("/api/market/live")
def live_market(
    symbol: Literal["BTCUSDT", "ETHUSDT"] = "BTCUSDT",
    step: Literal["1", "60", "300"] = "60",
):
    from urllib.error import URLError

    from .sources import normalize_klines, poll

    unit = int(step)
    try:
        rows, received = poll(
            symbol,
            100,
            {1: "1s", 60: "1m", 300: "5m"}[unit],
            lambda *_: None,
            lambda: None,
        )
    except (URLError, TimeoutError, ValueError) as exc:
        raise HTTPException(503, "Публичный источник недоступен: " + str(exc)) from exc
    parsed = list(csv.DictReader(io.StringIO(normalize_klines(rows, unit).decode())))
    output = [
        {k: int(v) if k == "time" else float(v) for k, v in row.items()}
        for row in parsed
    ]
    return {
        "bars": output,
        "symbol": symbol,
        "step": unit,
        "received": received,
        "lag": received - output[-1]["time"] - unit,
    }


@app.get("/api/datasets")
def datasets():
    return data.datasets()


@app.get("/api/bars/{identifier}")
def candles(
    identifier: str,
    step: int = 0,
    limit: int = Query(500, ge=1, le=5000),
    end: int | None = None,
):
    m = data.manifest(identifier)
    step = step or m["step"]
    all_rows = data.bars(identifier)
    return [
        b
        for b in data.aggregate(all_rows, m["step"], step)
        if end is None or b["time"] + step <= end
    ][-limit:]


@app.get("/api/datasets/{identifier}")
def manifest(identifier: str):
    return data.manifest(identifier)


@app.post("/api/sources/fixture")
def fixture():
    return submit("fixture", {})


@app.post("/api/sources/archive")
def archive(c: Archive):
    return submit("archive", c.model_dump())


@app.post("/api/sources/collector")
def collector(c: Collector):
    return submit("collector", c.model_dump())


@app.post("/api/sources/storm")
def refresh_storm():
    return submit("storm", {})


@app.get("/api/sources/storm")
def storm():
    path = store.STATE / "storm.json"
    if not path.exists():
        return {"status": "unchecked", "markets": []}
    v = store.read(path)
    markets = [
        {
            "name": m["config"].get("ticker"),
            "asset": m["config"].get("baseAsset"),
            "settlement": m["config"].get("settlementToken"),
            "time": m["amm"].get("blockTimestamp"),
            "index_raw": m["amm"].get("indexPrice"),
            "fee_raw": m["settings"].get("fee"),
        }
        for m in v["markets"]
        if all(isinstance(m.get(k), dict) for k in ("amm", "settings", "config"))
    ]
    return {**v, "markets": markets, "stale": time.time() - v["checked"] > 300}


@app.post("/api/datasets/import")
async def upload(
    file: Annotated[UploadFile, File()],
    symbol: str = Form(pattern=r"^[A-Z0-9_-]{1,24}$"),
    step: int = Form(60),
    mapping: str = Form("{}"),
    layout: Literal["bars", "trades"] = Form("bars"),
    synthetic: bool = Form(False),
):
    fmt = Path(file.filename or "").suffix.lower()[1:]
    if step not in data.INTERVALS or fmt not in ("parquet", "csv"):
        raise ValueError("Проверьте интервал и расширение CSV/Parquet")
    content = await file.read(data.MAX_BYTES + 1)
    if len(content) > data.MAX_BYTES:
        raise ValueError("Максимум 16 МиБ")
    cols = json.loads(mapping)
    allowed = (
        data.COLUMNS if layout == "bars" else ["time", "trade_id", "price", "quantity"]
    )
    if not isinstance(cols, dict) or not all(
        k in allowed and isinstance(v, str) for k, v in cols.items()
    ):
        raise ValueError("Некорректный mapping")
    blob = store.digest(content)
    store.atomic(store.STATE / "uploads" / blob, content)
    return submit(
        "import",
        {
            "blob": blob,
            "format": fmt,
            "symbol": symbol,
            "step": step,
            "mapping": cols,
            "layout": layout,
            "synthetic": synthetic,
        },
    )


class Build(Strict):
    start: int | None = None
    end: int | None = None
    ids: list[str] = Field(min_length=1, max_length=31)
    step: Literal[1, 5, 15, 30, 60, 300]


@app.post("/api/datasets/build")
def build(c: Build):
    for identifier in c.ids:
        data.manifest(identifier)
    return submit("build", c.model_dump())


@app.post("/api/train")
def train(c: Train):
    m = data.manifest(c.dataset)
    if any(h % m["step"] for h in c.horizons):
        raise ValueError("Горизонт несовместим с частотой данных")
    return submit("train", c.model_dump())


class Tune(Strict):
    dataset: str = Field(pattern=r"^[a-z0-9-]{1,81}$")
    window: int = Field(32, ge=8, le=256)
    horizons: list[Literal[5, 15, 30, 60, 300, 900]] = Field(
        default_factory=lambda: [60, 300], min_length=1, max_length=6
    )
    seed: int = Field(42, ge=0, le=100000)
    trials: int = Field(3, ge=1, le=40)
    max_seconds: int = Field(300, ge=10, le=28800)


@app.post("/api/search")
def tune(c: Tune):
    data.manifest(c.dataset)
    return submit("search", c.model_dump())


class Captured(Strict):
    session: str = Field(pattern=r"^[a-z0-9-]{1,81}$")


@app.post("/api/paper/reproduce")
def reproduce(c: Captured):
    report = store.read(store.RUNS / c.session / "report.json")
    if report["kind"] != "live":
        raise ValueError("Нужна запись live paper")
    return submit("reproduce", c.model_dump())


class Paper(Scenario):
    speed: Literal[1, 10, 60, 600] = 600
    live_seconds: int = Field(0, ge=0, le=3600)


@app.post("/api/backtests")
def backtest(c: Scenario):
    return submit("backtest", c.model_dump())


@app.post("/api/paper")
def paper(c: Paper):
    return submit("paper", c.model_dump())


@app.get("/api/jobs")
def jobs(
    offset: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=200),
    state: str | None = None,
):
    return store.jobs(offset, limit, state)


@app.post("/api/jobs/{job}/duplicate")
def duplicate(job: str):
    return worker.duplicate(store.safe_id(job))


@app.post("/api/jobs/{job}/{action}")
def control(job: str, action: Literal["pause", "resume", "retry", "cancel"]):
    return worker.control(store.safe_id(job), action)


def event_rows(job, cursor):
    with store.db() as c:
        rows = c.execute(
            "SELECT * FROM events WHERE job=? AND seq>? ORDER BY seq LIMIT 1000",
            (job, cursor),
        ).fetchall()
    parsed = [dict(dict(r), body=json.loads(r["body"])) for r in rows]
    if any(r["kind"] == "epoch" and "trial_id" not in r["body"] for r in parsed):
        from .campaign import folder, read_or
        from .trial_metrics import historical_events

        state = read_or(folder(job) / "progress.json", {})
        if state:
            historical_events(parsed, state)
    return parsed


@app.get("/api/jobs/{job}/events")
def events(job: str, after: int = 0):
    return event_rows(store.safe_id(job), after)


@app.get("/api/jobs/{job}/stream")
async def stream(job: str, req: Request, after: int = 0):
    job = store.safe_id(job)
    cursor = max(after, int(req.headers.get("last-event-id", 0)))

    async def content():
        nonlocal cursor
        while not await req.is_disconnected():
            rows = await asyncio.to_thread(event_rows, job, cursor)
            for row in rows:
                cursor = row["seq"]
                yield f"id: {cursor}\ndata: {json.dumps(row)}\n\n"
            if not rows:
                yield ": heartbeat\n\n"
            await asyncio.sleep(1)

    return StreamingResponse(content(), media_type="text/event-stream")


@lru_cache(maxsize=256)
def summary(path, mtime, size):
    r = store.read(path)
    return {
        k: r.get(k)
        for k in (
            "id",
            "kind",
            "created",
            "config",
            "metrics",
            "hardware",
            "status",
            "validation_mae",
        )
    }


@app.get("/api/runs")
def runs(
    offset: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=200),
    kind: str | None = None,
):
    result = []
    for path in sorted(
        store.RUNS.glob("*/report.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        stat = path.stat()
        r = summary(path, stat.st_mtime_ns, stat.st_size)
        if kind is not None and r["kind"] != kind:
            continue
        if offset:
            offset -= 1
            continue
        result.append(r)
        if len(result) >= limit:
            break
    return result


@app.get("/api/runs/{identifier}")
def report(identifier: str):
    return store.read(store.RUNS / store.safe_id(identifier) / "report.json")


@app.get("/api/runs/{identifier}/forecasts")
def forecasts(
    identifier: str, horizon: int = 300, limit: int = Query(200, ge=1, le=1000)
):
    rows = store.read(store.RUNS / store.safe_id(identifier) / "forecast.json")
    return [v for v in rows if v["horizon"] == horizon][-limit:]


@app.get("/api/runs/{identifier}/export/{fmt}")
def export(identifier: str, fmt: Literal["json", "html", "csv"]):
    folder = store.RUNS / store.safe_id(identifier)
    r = report(identifier)
    if fmt == "html":
        from .report import html_report

        return HTMLResponse(
            html_report(r),
            headers={
                "Content-Disposition": f'attachment; filename="{identifier}.html"'
            },
        )
    if fmt == "csv" and r["kind"] == "train":
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(
            [
                "origin_utc_s",
                "horizon_s",
                "prediction_bps",
                "outcome_at_utc_s",
                "actual_bps",
            ]
        )
        for v in store.read(folder / "forecast.json"):
            w.writerow(
                [
                    v[k]
                    for k in ("origin", "horizon", "prediction", "outcome_at", "actual")
                ]
            )
        return StreamingResponse(
            iter([out.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{identifier}.csv"'},
        )
    path = folder / ("ledger.csv" if fmt == "csv" else "report.json")
    if not path.exists():
        raise FileNotFoundError
    return FileResponse(path, filename=f"{identifier}.{fmt}")


@app.post("/api/matches")
def matches(c: Search):
    from .study import analogues

    return analogues(c.model_dump())


@app.get("/api/events")
def event_list(cutoff: int | None = None):
    from .study import events_at

    return events_at(cutoff if cutoff is not None else time.time())


@app.post("/api/events")
def event_import(rows: list[dict]):
    from .study import add_events

    return {"added": add_events(rows)}


@app.post("/api/events/file")
async def event_file(file: Annotated[UploadFile, File()]):
    from .study import add_events

    raw = await file.read(2 * 1024**2 + 1)
    if len(raw) > 2 * 1024**2:
        raise ValueError("Лимит файла событий 2 МиБ")
    text = raw.decode("utf-8-sig")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".csv", ".json"):
        raise ValueError("Нужен CSV или JSON")
    rows = (
        list(csv.DictReader(io.StringIO(text)))
        if suffix == ".csv"
        else json.loads(text)
    )
    return {"added": add_events(rows)}


@app.get("/api/event-study/{identifier}")
def study(identifier: str, category: str):
    from .study import event_study

    return event_study(identifier, category)


from datetime import UTC

from . import registry, resources


@app.get("/api/resources")
def get_resources():
    return {"budget": resources.budget(), "series": resources.history()}


@app.post("/api/resources")
def configure_resources(b: resources.Budget):
    return resources.set_budget(b)


@app.get("/api/registry")
def registry_state():
    return registry.registry()


class Annotation(Strict):
    status: Literal[
        "experimental",
        "candidate",
        "validated",
        "archived",
        "rejected",
        "baseline",
        "frozen",
    ] = "candidate"
    tags: list[str] = Field(default_factory=list, max_length=10)
    notes: str = Field("", max_length=2000)


@app.post("/api/registry/{run}")
def annotate(run: str, c: Annotation):
    return registry.register(store.safe_id(run), c.status, c.tags, c.notes)


@app.post("/api/reference/{run}")
def set_reference(run: str):
    return registry.reference(store.safe_id(run))


class StressGrid(Strict):
    base: Scenario
    fees: list[float] = Field(min_length=1, max_length=8)
    delays: list[int] = Field(min_length=1, max_length=8)
    leverages: list[float] = Field(min_length=1, max_length=8)


@app.post("/api/stress")
def grid(c: StressGrid):
    if len(c.fees) * len(c.delays) * len(c.leverages) > 64:
        raise ValueError("Максимум 64 сценария")
    if (
        any(not 0 <= f <= 100 for f in c.fees)
        or any(not 1 <= d <= 300 for d in c.delays)
        or any(not 1 <= v <= 20 for v in c.leverages)
    ):
        raise ValueError("Проверьте сетку сценариев")
    return submit("stress", c.model_dump())


@app.post("/api/sources/depth")
def depth(c: Collector):
    return submit("depth", c.model_dump())


class ConfirmHoldout(Strict):
    confirm: Literal["HOLDOUT"]


@app.post("/api/holdout/{run}")
def open_holdout(run: str, c: ConfirmHoldout):
    registry.model_card(run)
    return submit("holdout", {"run": store.safe_id(run)})


@app.get("/api/datasets/{identifier}/coverage")
def coverage(identifier: str):
    from collections import Counter
    from datetime import datetime

    import pyarrow.parquet as pq

    m = data.manifest(identifier)
    col = pq.read_table(store.DATA / m["id"] / "bars.parquet", columns=["time"])[
        "time"
    ].to_pylist()
    counts = Counter(t // 86400 * 86400 for t in col)
    # Include internal empty days. Return recent portion for pathological ranges.
    begin = max(
        m["start"] // 86400 * 86400, (m["end"] - 1) // 86400 * 86400 - 365 * 86400
    )
    return [
        {
            "day": datetime.fromtimestamp(t, UTC).date().isoformat(),
            "rows": counts[t],
            "expected": (min(t + 86400, m["end"]) - max(t, m["start"])) // m["step"],
        }
        for t in range(begin, m["end"], 86400)
    ]


@app.post("/api/system/verify")
def verify():
    return submit("doctor", {})


@app.get("/api/system/bundle")
def diagnostic_bundle():
    counts = {
        k: sum(r["state"] == k for r in store.jobs())
        for k in ("queued", "running", "failed", "interrupted")
    }
    result = {
        "system": system(),
        "jobs": counts,
        "datasets": len(data.datasets()),
        "storage_bytes": resources.footprint(),
    }
    saved = store.STATE / "consistency.json"
    if saved.exists():
        result["consistency"] = store.read(saved)
    return JSONResponse(
        result,
        headers={"Content-Disposition": "attachment; filename=hall-diagnostics.json"},
    )


@app.get("/api/cache")
def cache():
    hashes = {m["raw_sha256"] for m in data.datasets()}
    return [
        {"id": p.name, "size": p.stat().st_size}
        for p in (store.STATE / "uploads").glob("*")
        if p.name in hashes
    ]


class ClearCache(Strict):
    confirm: Literal[True]


@app.post("/api/cache/{blob}")
def clear_cache(blob: str, c: ClearCache):
    blob = store.safe_id(blob)
    raw = data.original(blob)
    if store.digest(raw.read_bytes()) != blob:
        raise ValueError("Хеш исходного снимка не совпал")
    (store.STATE / "uploads" / blob).unlink(missing_ok=True)
    return {"cleared": blob}


if store.WEB.exists():
    app.mount("/", StaticFiles(directory=store.WEB, html=True))
