import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from threading import BoundedSemaphore
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from filelock import FileLock
from pydantic import Field
from starlette.background import BackgroundTask

from . import resources, store, worker
from .adaptive_policy import PROFILES
from .campaign import STAGES, Campaign, compact, folder, read_or
from .config import Strict

router = APIRouter(prefix="/api/campaigns")
export_slot = BoundedSemaphore(1)


def record(job):
    store.safe_id(job)
    with store.db() as con:
        row = con.execute(
            "SELECT id,state,error,created,config,result FROM jobs WHERE kind='campaign' AND id=?",
            (job,),
        ).fetchone()
    if not row:
        raise KeyError(job)
    return dict(
        dict(row),
        config=json.loads(row["config"]),
        result=json.loads(row["result"] or "null"),
    )


@router.get("")
def campaigns():
    with store.db() as con:
        rows = con.execute(
            "SELECT id,state,created,config FROM jobs WHERE kind='campaign' ORDER BY created DESC LIMIT 100"
        ).fetchall()
    return {
        "items": [dict(dict(r), config=json.loads(r["config"])) for r in rows],
        "disk_free_gib": shutil.disk_usage(store.ROOT).free / 2**30,
        "logon_shortcut": (
            Path(os.environ.get("APPDATA", ""))
            / "Microsoft/Windows/Start Menu/Programs/Startup/HALL QUANT LAB.lnk"
        ).is_file(),
        "budget": resources.budget(),
    }


@router.post("")
def create(c: Campaign):
    cfg = c.model_dump(mode="json")
    return {"id": store.submit("campaign", cfg), "state": "queued"}


@router.get("/{job}")
def detail(job: str):
    row = record(job)
    dest = folder(job)
    state = read_or(dest / "progress.json", {})
    latest_diagnostic = next(
        (r for r in reversed(state.get("results", [])) if r.get("shadow")), None
    )
    if latest_diagnostic:
        state["latest_diagnostic"] = {
            k: latest_diagnostic.get(k)
            for k in ("task", "candidate", "shadow", "judge", "meta", "decision")
        }
    state["results"] = [compact(r) for r in state.get("results", [])]
    clock = read_or(dest / "clock.json", {})
    from .campaign_trials import candidates

    bench = state.get("benchmark", {})
    adaptive = row["config"].get("profile") in PROFILES
    if not adaptive and bench and row["state"] in ("running", "paused", "queued"):
        cfg = row["config"]
        per = bench.get("by_model", {})
        grid = candidates(cfg)
        # Bound remaining NN work by measured throughput of the configured families.
        # The lower bound allows early stopping. Upper bound uses all scheduled epochs.
        winners = state.get("promoted") or [
            c["key"]
            for c in sorted(
                grid,
                key=lambda c: per.get(f"{c['model']}-{c['width']}", bench)["epoch_s"],
                reverse=True,
            )[:2]
        ]
        seconds = 0.0
        for c in grid:
            planned = 1 + ((3 * len(state["seeds"])) if c["key"] in winners else 0)
            done = sum(r["candidate"] == c["key"] for r in state["results"])
            seconds += (
                max(0, planned - done)
                * per.get(f"{c['model']}-{c['width']}", bench)["epoch_s"]
            )
        left = max(
            0, clock.get("limit", cfg["compute_seconds"]) - clock.get("compute", 0)
        )
        state["eta"] = [
            min(left, seconds),
            min(left, seconds * (1 if cfg["profile"] == "Smoke" else 8)),
        ]
    if not adaptive and (dest / "reports" / "report.json").is_file():
        state["verdict"] = store.read(dest / "reports" / "report.json")["verdict"]
    allowed = [p.stem for p in (dest / "reports").glob("*.json")]
    return {
        **state,
        **row,
        "clock": clock,
        "reports": [s for s in STAGES if s in allowed],
        "frozen": read_or(dest / "freeze.json", None),
        "plan": read_or(dest / "plan.json", None) if adaptive else None,
        "holdout_result": None if adaptive else read_or(dest / "holdout.json", None),
        "telemetry": read_or(store.STATE / "telemetry.json", {}),
    }


@router.get("/{job}/ai-context")
def ai_context(job: str, compact: bool = False):
    from scripts.export_ai_context import ExportTooLarge, export

    row = record(job)
    if not (folder(job) / "progress.json").is_file():
        raise HTTPException(409, "Для этой кампании ещё нет завершённых испытаний")
    if not export_slot.acquire(blocking=False):
        raise HTTPException(
            429, "Формируется другой отчёт. Повторите после его загрузки."
        )
    temp = None
    try:
        temp = tempfile.TemporaryDirectory(prefix="hallai-ai-", dir=store.STATE)
        path = export(
            job, Path(temp.name), full=not compact, runtime_state=row["state"]
        )
    except Exception as exc:
        if temp is not None:
            temp.cleanup()
        export_slot.release()
        if isinstance(exc, ExportTooLarge):
            raise HTTPException(413, str(exc)) from exc
        raise

    def cleanup():
        try:
            temp.cleanup()
        finally:
            export_slot.release()

    return FileResponse(
        path,
        filename=path.name,
        media_type="application/zip",
        headers={"Cache-Control": "no-store"},
        background=BackgroundTask(cleanup),
    )


@router.get("/{job}/analysis/{fmt}")
def analysis(job: str, fmt: Literal["json", "csv", "md"]):
    if job != "5d0e57ad0a044426":
        raise FileNotFoundError
    return FileResponse(
        Path(__file__).resolve().parents[1] / "docs" / "analysis" / f"night-{job}.{fmt}"
    )


@router.get("/{job}/trials/{trial}/{artifact}")
def trial_artifact(
    job: str, trial: str, artifact: Literal["preprocess.json", "result.json"]
):
    path = folder(job) / "trials" / store.safe_id(trial) / artifact
    if not path.is_file():
        raise FileNotFoundError
    return FileResponse(path)


class Extra(Strict):
    seconds: int = Field(ge=60, le=172800)


@router.post("/{job}/extend")
def extend(job: str, c: Extra):
    dest = folder(job)
    with FileLock(dest / "management.lock", timeout=5):
        row = record(job)
        adaptive = row["config"].get("profile") in PROFILES
        progress = read_or(dest / "progress.json", {})
        finished = (
            adaptive
            and row["state"] == "completed"
            and progress.get("stop_reason") in ("budget_exhausted", "deadline")
        )
        if row["state"] != "paused" and not finished:
            raise ValueError("Продление доступно на паузе")
        path = dest / "clock.json"
        clock = read_or(
            path,
            {
                "started": row["created"],
                "wall_limit": row["config"]["total_seconds"],
                "limit": row["config"]["compute_seconds"],
                "compute": 0.0,
                "download": 0.0,
                "retries": 0,
            },
        )
        clock["limit"] += c.seconds
        clock["wall_limit"] = (
            max(clock["wall_limit"], time.time() - clock["started"]) + c.seconds
        )
        if adaptive:
            prev = clock.get(
                "deadline", row["created"] + row["config"]["total_seconds"]
            )
            clock.setdefault("original_deadline", prev)
            clock["deadline"] = max(time.time(), prev) + c.seconds
            clock["wall_limit"] = clock["deadline"] - clock["started"]
            clock.setdefault("extensions", []).append(
                {
                    "at": time.time(),
                    "previous": prev,
                    "deadline": clock["deadline"],
                    "seconds": c.seconds,
                }
            )
        clock["reason"] = None
        store.save(path, clock)
        store.emit(job, "extension", {"seconds": c.seconds, "limit": clock["limit"]})
        if finished:
            with store.db() as con:
                if (
                    con.execute(
                        "UPDATE jobs SET state='queued',updated=?,result=NULL WHERE id=? AND state='completed'",
                        (time.time(), job),
                    ).rowcount
                    != 1
                ):
                    raise ValueError("Состояние изменилось")
            return {"id": job, "state": "queued"}
        return worker.control(job, "resume")


class Freeze(Strict):
    candidate: str = Field(max_length=100)


@router.post("/{job}/freeze")
def freeze(job: str, c: Freeze):
    from .campaign_final import freeze as lock

    return lock(store.safe_id(job), c.candidate)


class Confirm(Strict):
    confirm: Literal["HOLDOUT"]


@router.post("/{job}/holdout")
def open_final(job: str, c: Confirm):
    from .campaign_final import request_reveal

    return request_reveal(store.safe_id(job))


class LiveDuration(Strict):
    seconds: int = Field(600, ge=120, le=3600)


@router.post("/{job}/paper")
def run_paper(job: str, c: LiveDuration):
    from .campaign_final import require_final_access

    require_final_access(job)
    if not (folder(job) / "holdout.json").is_file():
        raise ValueError("Сначала завершите оценку зафиксированной модели")
    return {
        "id": store.submit("campaign-paper", {"campaign": job, "seconds": c.seconds}),
        "state": "queued",
    }


@router.post("/{job}/emergency")
def emergency(job: str):
    row = record(job)
    if row["state"] not in ("running", "pausing", "queued"):
        raise ValueError("Кампания не выполняется")
    result = worker.control(job, "cancel")
    folder(job).mkdir(parents=True, exist_ok=True)
    (folder(job) / "emergency").touch()
    return result


@router.get("/{job}/reports/{stage}/{fmt}")
def report(job: str, stage: str, fmt: Literal["json", "csv", "md", "html"]):
    if stage not in STAGES:
        raise ValueError("Неизвестный этап")
    path = folder(job) / "reports" / (stage + "." + fmt)
    if not path.is_file():
        raise FileNotFoundError
    return FileResponse(path, filename=f"{job}-{stage}.{fmt}")
