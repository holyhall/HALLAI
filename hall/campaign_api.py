import json
import shutil
import time
from typing import Literal
from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import Field
from filelock import FileLock
from . import store,resources,worker
from .campaign import Campaign, STAGES, compact, folder, read_or
from .config import Strict

router=APIRouter(prefix="/api/campaigns")


def record(job):
    store.safe_id(job)
    with store.db() as con:
        row=con.execute("SELECT id,state,error,created,config,result FROM jobs WHERE kind='campaign' AND id=?",(job,)).fetchone()
    if not row: raise KeyError(job)
    return dict(dict(row),config=json.loads(row["config"]),result=json.loads(row["result"] or "null"))


@router.get("")
def campaigns():
    with store.db() as con:
        rows=con.execute("SELECT id,state,created,config FROM jobs WHERE kind='campaign' ORDER BY created DESC LIMIT 100").fetchall()
    return dict(items=[dict(dict(r),config=json.loads(r["config"])) for r in rows],disk_free_gib=shutil.disk_usage(store.ROOT).free/2**30,budget=resources.budget())


@router.post("")
def create(c:Campaign):
    cfg=c.model_dump(mode="json")
    return dict(id=store.submit("campaign",cfg),state="queued")


@router.get("/{job}")
def detail(job:str):
    row=record(job)
    dest=folder(job)
    state=read_or(dest/"progress.json",{})
    state["results"]=[compact(r) for r in state.get("results",[])]
    clock=read_or(dest/"clock.json",{})
    allowed=[p.stem for p in (dest/"reports").glob("*.json")]
    return {**state,**row,"clock":clock,"reports":[s for s in STAGES if s in allowed],
            "frozen":read_or(dest/"freeze.json",None),"holdout_result":read_or(dest/"holdout.json",None),
            "telemetry":read_or(store.STATE/"telemetry.json",{})}


class Extra(Strict):
    seconds:int=Field(ge=60,le=172800)


@router.post("/{job}/extend")
def extend(job:str,c:Extra):
    dest=folder(job)
    with FileLock(dest/"management.lock",timeout=5):
        row=record(job)
        if row["state"]!="paused": raise ValueError("Продление доступно на паузе")
        path=dest/"clock.json"
        clock=store.read(path)
        clock["limit"]+=c.seconds
        clock["wall_limit"]=max(clock["wall_limit"],time.time()-clock["started"])+c.seconds
        clock["reason"]=None
        store.save(path,clock)
        store.emit(job,"extension",dict(seconds=c.seconds,limit=clock["limit"]))
        return worker.control(job,"resume")


class Freeze(Strict):
    candidate:str=Field(max_length=100)


@router.post("/{job}/freeze")
def freeze(job:str,c:Freeze):
    from .campaign_final import freeze as lock
    return lock(store.safe_id(job),c.candidate)


class Confirm(Strict):
    confirm:Literal["HOLDOUT"]


@router.post("/{job}/holdout")
def open_final(job:str,c:Confirm):
    from .campaign_final import request_reveal
    return request_reveal(store.safe_id(job))


@router.post("/{job}/emergency")
def emergency(job:str):
    row=record(job)
    if row["state"] not in ("running","pausing","queued"): raise ValueError("Кампания не выполняется")
    result=worker.control(job,"cancel")
    folder(job).mkdir(parents=True,exist_ok=True)
    (folder(job)/"emergency").touch()
    return result


@router.get("/{job}/reports/{stage}/{fmt}")
def report(job:str,stage:str,fmt:Literal["json","csv","md","html"]):
    if stage not in STAGES: raise ValueError("Неизвестный этап")
    path=folder(job)/"reports"/(stage+"."+fmt)
    if not path.is_file(): raise FileNotFoundError
    return FileResponse(path,filename=f"{job}-{stage}.{fmt}")
