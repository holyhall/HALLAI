import json
import os
import shutil
import signal
import threading
import time
import traceback

import psutil
from filelock import FileLock, Timeout

from . import resources, store

STOP = threading.Event()


class Controlled(Exception):
    pass


def control(job, action):
    transitions = {
        "pause": {"running": "pausing", "queued": "paused"},
        "cancel": {
            "running": "cancelling",
            "pausing": "cancelling",
            "queued": "cancelled",
            "paused": "cancelled",
            "interrupted": "cancelled",
        },
        "resume": {"paused": "queued", "interrupted": "queued"},
        "retry": {"failed": "queued", "cancelled": "queued"},
    }
    with store.db() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT state,kind FROM jobs WHERE id=?", (job,)).fetchone()
        if row is None:
            raise KeyError("Задача не найдена")
        state = transitions.get(action, {}).get(row[0])
        if not state:
            raise ValueError("Действие недоступно в текущем состоянии")
        if action == "retry" and row["kind"] == "campaign":
            (store.STATE / "campaigns" / job / "emergency").unlink(missing_ok=True)
            c.execute("DELETE FROM meta WHERE key=?", ("recoveries-" + job,))
        c.execute(
            "UPDATE jobs SET state=?,updated=?,error=NULL WHERE id=?",
            (state, time.time(), job),
        )
    store.emit(job, "control", {"action": action, "state": state})
    return {"id": job, "state": state}


def duplicate(job):
    with store.db() as c:
        r = c.execute(
            "SELECT kind,config,priority FROM jobs WHERE id=?", (job,)
        ).fetchone()
    if not r:
        raise KeyError("Задача не найдена")
    if r["kind"] in ("holdout", "campaign-holdout"):
        raise ValueError("Открытие holdout требует отдельного подтверждения")
    return {
        "id": store.submit(r["kind"], json.loads(r["config"]), r["priority"]),
        "state": "queued",
    }


def recover():
    with store.db() as c:
        c.execute("BEGIN IMMEDIATE")
        campaigns = c.execute(
            "SELECT id,state FROM jobs WHERE kind='campaign' AND state IN ('running','interrupted','pausing')"
        ).fetchall()
        for row in campaigns:
            key = "recoveries-" + row["id"]
            previous = c.execute(
                "SELECT value FROM meta WHERE key=?", (key,)
            ).fetchone()
            count = (int(previous[0]) if previous else 0) + int(
                row["state"] == "running"
            )
            state = (
                "paused"
                if row["state"] == "pausing"
                else ("queued" if count <= 3 else "failed")
            )
            c.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, str(count)))
            c.execute(
                "UPDATE jobs SET state=?,updated=?,error=? WHERE id=?",
                (
                    state,
                    time.time(),
                    "Превышен лимит восстановления worker"
                    if state == "failed"
                    else None,
                    row["id"],
                ),
            )
        c.execute(
            "UPDATE jobs SET state=CASE state WHEN 'cancelling' THEN 'cancelled' ELSE 'interrupted' END, updated=? WHERE state IN ('running','pausing','cancelling')",
            (time.time(),),
        )


def claim():
    with store.db() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute(
            "SELECT * FROM jobs WHERE state='queued' ORDER BY priority DESC,created LIMIT 1"
        ).fetchone()
        if row:
            c.execute(
                "UPDATE jobs SET state='running',updated=? WHERE id=?",
                (time.time(), row["id"]),
            )
        return dict(row) if row else None


def dispatch(kind, job, cfg, log, boundary):
    if kind == "campaign":
        from .campaign_worker import supervise

        return supervise(job, cfg, log, boundary)
    if kind == "campaign-paper":
        from .campaign_paper import run

        return run(job, cfg, log, boundary)
    if kind == "campaign-holdout":
        from .campaign_final import reveal

        return reveal(cfg["campaign"], boundary)
    if kind == "doctor":
        from .doctor import consistency

        return consistency(boundary)
    if kind == "reproduce":
        from .live import reproduce

        return reproduce(job, cfg["session"], boundary)
    if kind == "depth":
        from .book import collect

        return collect(job, cfg, log, boundary)
    if kind == "train":
        from .train import fit

        return fit(job, cfg, log, boundary)
    if kind in ("archive", "collector", "storm", "fixture", "import", "build"):
        from .sources import run_source

        return run_source(kind, job, cfg, log, boundary)
    if kind in ("backtest", "paper"):
        from .sim import replay

        return replay(job, cfg, log, boundary, kind)
    if kind == "holdout":
        from .registry import final_test

        return final_test(job, cfg["run"], log, boundary)
    if kind == "stress":
        from .scenarios import stress

        return stress(job, cfg, log, boundary)
    if kind == "search":
        from .study import tune

        return tune(job, cfg, log, boundary)
    raise ValueError("Неизвестная задача")


def run_one(row):
    job = row["id"]

    def log(kind, body):
        store.emit(job, kind, body)

    budget = resources.budget()
    checked = disk_checked = 0.0
    disk_size = 0

    def boundary():
        nonlocal checked, disk_checked, disk_size
        with store.db() as c:
            state = c.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone()[0]
        if state in ("pausing", "cancelling"):
            raise Controlled("paused" if state == "pausing" else "cancelled")
        if STOP.is_set():
            raise Controlled("interrupted")
        if time.monotonic() - checked < 3:
            return
        checked = time.monotonic()
        if checked - disk_checked >= 60:
            disk_size = resources.footprint()
            disk_checked = checked
        if (
            shutil.disk_usage(store.ROOT).free / 2**30 < budget.reserve_gib
            or disk_size / 2**30 > budget.storage_gib
        ):
            raise OSError("Достигнут заданный дисковый бюджет")
        limit_reason = None
        if psutil.Process().memory_info().rss / 2**30 > budget.worker_ram_gib:
            limit_reason = "RAM worker"
        snap = store.STATE / "telemetry.json"
        if row["kind"] in ("train", "campaign", "campaign-holdout") and snap.exists():
            temp = store.read(snap).get("gpu_temp_c")
            if temp is not None and temp >= budget.gpu_temp_c:
                limit_reason = "Температура GPU"
        if limit_reason:
            log("resource_pause", {"reason": limit_reason})
            raise Controlled("paused")

    try:
        log("start", {"kind": row["kind"]})
        boundary()
        result = dispatch(row["kind"], job, json.loads(row["config"]), log, boundary)
        state, error = "completed", None
    except Controlled as exc:
        state, error, result = str(exc), None, None
    except Exception as exc:
        state, error, result = "failed", f"{type(exc).__name__}: {exc}", None
        log("error", {"message": error})
        traceback.print_exc()
    with store.db() as c:
        # A request acknowledged just before completion must win.
        c.execute(
            """UPDATE jobs SET state=CASE state WHEN 'cancelling' THEN 'cancelled'
                  WHEN 'pausing' THEN 'paused' ELSE ? END,error=?,result=?,updated=? WHERE id=?""",
            (state, error, json.dumps(result), time.time(), job),
        )
    with store.db() as c:
        final = c.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone()[0]
    log("finish", {"state": final})


def main():
    store.init()
    lock = FileLock(store.STATE / "worker.lock", timeout=0)
    try:
        lock.acquire()
    except Timeout:
        return
    try:
        recover()
        parent = os.environ.get("HALL_PARENT")

        def heartbeat():
            last = 0.0
            while not STOP.is_set():
                if time.monotonic() - last > 5:
                    try:
                        store.save(store.STATE / "telemetry.json", resources.record())
                    except (OSError, ValueError):
                        traceback.print_exc()
                    last = time.monotonic()
                store.save(
                    store.STATE / "heartbeat.json",
                    dict(pid=os.getpid(), at=time.time()),
                )
                if parent and (
                    not psutil.pid_exists(int(parent))
                    or (store.STATE / "worker.stop").exists()
                ):
                    STOP.set()
                STOP.wait(1)

        threading.Thread(target=heartbeat, daemon=True).start()
        signal.signal(signal.SIGTERM, lambda *_: STOP.set())
        while not STOP.is_set():
            row = claim()
            if row:
                run_one(row)
            else:
                STOP.wait(0.35)
    finally:
        lock.release()


if __name__ == "__main__":
    from .runtime_log import redirect

    store.init()
    redirect(store.STATE / "queue.log")
    main()
