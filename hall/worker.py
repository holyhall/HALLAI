import json
import os
import shutil
import signal
import sys
import threading
import time
import traceback
from filelock import FileLock,Timeout
import psutil
from . import store

STOP=threading.Event()


class Controlled(Exception):
    pass


def control(job,action):
    transitions={"pause":{"running":"pausing","queued":"paused"},
                 "cancel":{"running":"cancelling","pausing":"cancelling","queued":"cancelled","paused":"cancelled","interrupted":"cancelled"},
                 "resume":{"paused":"queued","interrupted":"queued"},
                 "retry":{"failed":"queued","cancelled":"queued"}}
    with store.db() as c:
        c.execute("BEGIN IMMEDIATE")
        row=c.execute("SELECT state FROM jobs WHERE id=?",(job,)).fetchone()
        if row is None: raise KeyError("Задача не найдена")
        state=transitions.get(action,{}).get(row[0])
        if not state: raise ValueError("Действие недоступно в текущем состоянии")
        c.execute("UPDATE jobs SET state=?,updated=?,error=NULL WHERE id=?",(state,time.time(),job))
    store.emit(job,"control",{"action":action,"state":state})
    return {"id":job,"state":state}


def recover():
    with store.db() as c:
        c.execute("UPDATE jobs SET state=CASE state WHEN 'cancelling' THEN 'cancelled' ELSE 'interrupted' END, updated=? WHERE state IN ('running','pausing','cancelling')",(time.time(),))


def claim():
    with store.db() as c:
        c.execute("BEGIN IMMEDIATE")
        row=c.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY priority DESC,created LIMIT 1").fetchone()
        if row:
            c.execute("UPDATE jobs SET state='running',updated=? WHERE id=?",(time.time(),row["id"]))
        return dict(row) if row else None


def dispatch(kind,job,cfg,log,boundary):
    if kind=="train":
        from .train import fit
        return fit(job,cfg,log,boundary)
    if kind in ("archive","collector","storm","fixture","import"):
        from .sources import run_source
        return run_source(kind,job,cfg,log,boundary)
    if kind in ("backtest","paper"):
        from .sim import replay
        return replay(job,cfg,log,boundary,kind)
    if kind=="search":
        from .study import tune
        return tune(job,cfg,log,boundary)
    raise ValueError("Неизвестная задача")


def run_one(row):
    job=row["id"]
    def log(kind,body):
        store.emit(job,kind,body)
    def boundary():
        with store.db() as c:
            state=c.execute("SELECT state FROM jobs WHERE id=?",(job,)).fetchone()[0]
        if state in ("pausing","cancelling"):
            raise Controlled("paused" if state=="pausing" else "cancelled")
        if STOP.is_set():
            raise Controlled("interrupted")
        if shutil.disk_usage(store.ROOT).free<512*1024**2:
            raise OSError("Осталось менее 512 МиБ")
    try:
        log("start",{"kind":row["kind"]})
        boundary()
        result=dispatch(row["kind"],job,json.loads(row["config"]),log,boundary)
        state,error="completed",None
    except Controlled as exc:
        state,error,result=str(exc),None,None
    except Exception as exc:
        state,error,result="failed",f"{type(exc).__name__}: {exc}",None
        log("error",{"message":error})
        traceback.print_exc()
    with store.db() as c:
        # A request acknowledged just before completion must win.
        c.execute("""UPDATE jobs SET state=CASE state WHEN 'cancelling' THEN 'cancelled'
                  WHEN 'pausing' THEN 'paused' ELSE ? END,error=?,result=?,updated=? WHERE id=?""",
                  (state,error,json.dumps(result),time.time(),job))
    log("finish",{"state":state})


def main():
    store.init()
    lock=FileLock(store.STATE/"worker.lock",timeout=0)
    try: lock.acquire()
    except Timeout: return
    try:
        recover()
        parent=os.environ.get("HALL_PARENT")
        def heartbeat():
            while not STOP.is_set():
                store.save(store.STATE/"heartbeat.json",dict(pid=os.getpid(),at=time.time()))
                if parent and (not psutil.pid_exists(int(parent)) or (store.STATE/"worker.stop").exists()):
                    STOP.set()
                STOP.wait(1)
        threading.Thread(target=heartbeat,daemon=True).start()
        signal.signal(signal.SIGTERM,lambda *_:STOP.set())
        while not STOP.is_set():
            row=claim()
            if row: run_one(row)
            else: STOP.wait(.35)
    finally:
        lock.release()


if __name__=="__main__":
    main()

