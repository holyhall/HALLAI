"""Supervise one resumable campaign process inside the existing serial job queue."""

import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from . import resources, store
from .campaign import exports, folder, read_or
from .worker import Controlled


def kill_tree(proc):
    try:
        children = psutil.Process(proc.pid).children(recursive=True)
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        proc.kill()
    except (psutil.NoSuchProcess, ProcessLookupError):
        pass
    proc.wait(timeout=10)


def exhausted(clock, now):
    if now - clock["started"] >= clock["wall_limit"]:
        return "Общий лимит кампании"
    if clock["compute"] >= clock["limit"]:
        return "Вычислительный бюджет исчерпан"
    return None


def expire_waiting():
    """The absolute deadline also applies to paused campaigns and time in the queue."""
    import json

    from filelock import FileLock, Timeout

    from .adaptive_policy import PROFILES
    from .adaptive_report import terminal

    with store.db() as con:
        rows = con.execute(
            "SELECT id,config,created FROM jobs WHERE kind='campaign' AND state IN ('queued','paused','interrupted')"
        ).fetchall()
    for r in rows:
        cfg = json.loads(r["config"])
        if cfg.get("profile") not in PROFILES:
            continue
        dest = folder(r["id"])

        def deadline(
            path=dest / "clock.json", original=r["created"] + cfg["total_seconds"]
        ):
            return read_or(path, {}).get("deadline", original)

        if time.time() < deadline():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(dest / "management.lock", timeout=0), store.db() as con:
                con.execute("BEGIN IMMEDIATE")
                if time.time() < deadline():
                    continue
                if con.execute(
                    "UPDATE jobs SET state='completed',updated=? WHERE id=? AND state IN ('queued','paused','interrupted')",
                    (time.time(), r["id"]),
                ).rowcount:
                    result = terminal(r["id"], cfg, "deadline")
                    con.execute(
                        "UPDATE jobs SET result=? WHERE id=?",
                        (json.dumps(result), r["id"]),
                    )
        except Timeout:
            continue


def supervise(job, cfg, log, boundary):
    dest = folder(job)
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "clock.json"
    clock = read_or(
        file,
        {
            "started": time.time(),
            "compute": 0.0,
            "download": 0.0,
            "limit": cfg["compute_seconds"],
            "wall_limit": cfg["total_seconds"],
            "retries": 0,
        },
    )
    from .adaptive_policy import PROFILES
    from .adaptive_report import terminal

    adaptive = cfg.get("profile") in PROFILES
    if adaptive and "deadline" not in clock:
        with store.db() as con:
            created = con.execute(
                "SELECT created FROM jobs WHERE id=?", (job,)
            ).fetchone()[0]
        clock.update(
            started=created,
            deadline=created + cfg["total_seconds"],
            original_deadline=created + cfg["total_seconds"],
            extensions=[],
        )
        store.save(file, clock)
    limits = resources.budget()
    while True:
        if adaptive and time.time() >= clock["deadline"]:
            return terminal(job, cfg, "deadline")
        (dest / "interrupt.json").unlink(missing_ok=True)
        (dest / "exit.json").unlink(missing_ok=True)
        (dest / "pulse").touch()
        with (dest / "child.log").open("a", encoding="utf-8") as out:
            proc = subprocess.Popen(
                [sys.executable, "-m", "hall.campaign", job],
                cwd=Path(__file__).resolve().parents[1],
                stdout=out,
                stderr=out,
                stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env={
                    **os.environ,
                    "HALL_SUPERVISOR": str(os.getpid()),
                    "PYTHONUTF8": "1",
                    "OPENBLAS_NUM_THREADS": str(limits.cpu_threads),
                    "OMP_NUM_THREADS": str(limits.cpu_threads),
                    "MKL_NUM_THREADS": str(limits.cpu_threads),
                },
            )
        clock.update(pid=proc.pid, reason=None)
        last = time.monotonic()
        request = None
        issue = None
        marker = dest / "stage.txt"
        stage = (
            marker.read_text(encoding="utf-8")
            if marker.exists()
            else ("verify" if adaptive else "download")
        )
        checkpoint_at = 0
        until = 0
        try:
            while proc.poll() is None:
                now = time.monotonic()
                clock["download" if stage == "download" else "compute"] += now - last
                last = now
                if now - checkpoint_at >= 2:
                    marker = dest / "stage.txt"
                    if marker.exists():
                        stage = marker.read_text(encoding="utf-8")
                    store.save(file, clock)
                    checkpoint_at = now
                if (dest / "emergency").exists():
                    request = "cancelled"
                    clock["reason"] = "Аварийная остановка"
                    kill_tree(proc)
                    break
                if request is None:
                    try:
                        boundary()
                        issue = (
                            ("deadline" if time.time() >= clock["deadline"] else None)
                            if adaptive
                            else exhausted(clock, time.time())
                        )
                        if issue:
                            raise Controlled("paused")
                        if time.time() - (dest / "pulse").stat().st_mtime > 240:
                            issue = "Watchdog: 240 с без признаков продвижения"
                            kill_tree(proc)
                            break
                        process = psutil.Process(proc.pid)
                        rss = sum(
                            p.memory_info().rss
                            for p in [process] + process.children(recursive=True)
                            if p.is_running()
                        )
                        clock["peak_rss_gib"] = max(
                            clock.get("peak_rss_gib", 0), rss / 2**30
                        )
                        if rss > limits.worker_ram_gib * 2**30:
                            issue = "Достигнут предел RAM кампании"
                            raise Controlled("paused")
                    except psutil.NoSuchProcess:
                        pass
                    except Controlled as exc:
                        request = str(exc)
                        issue = issue or exc.reason
                        clock["reason"] = issue or request
                        store.save(dest / "interrupt.json", {"reason": request})
                        until = now + (0 if issue == "deadline" else 18)
                elif now > until:
                    kill_tree(proc)
                    break
                time.sleep(0.5)
        finally:
            if proc.poll() is None:
                kill_tree(proc)
            clock.update(pid=None, updated=time.time())
            store.save(file, clock)
        if request:
            if adaptive:
                if issue == "deadline":
                    return terminal(job, cfg, "deadline")
                terminal(job, cfg, ("safety_stop" if issue else request), issue)
                raise Controlled(request)
            progress = read_or(dest / "progress.json", {})
            if progress:
                progress["partial"] = clock["reason"]
                exports(dest, progress["stage"], progress)
            raise Controlled(request)
        outcome = read_or(dest / "exit.json", {})
        if outcome.get("status") == "completed":
            if adaptive:
                clock["reason"] = outcome["result"]["reason"]
                store.save(file, clock)
                from .adaptive_report import export

                export(
                    job, store.read(dest / "progress.json"), "report", clock["reason"]
                )
            if adaptive and clock["reason"] == "safety_stop":
                raise Controlled("paused")
            return outcome["result"]
        clock["retries"] += 1
        clock["reason"] = (
            outcome.get("error")
            or issue
            or f"Процесс завершился с кодом {proc.returncode}"
        )
        store.save(file, clock)
        log(
            "campaign_restart", {"attempt": clock["retries"], "reason": clock["reason"]}
        )
        progress = read_or(dest / "progress.json", {})
        failure_key = progress.get("active") or progress.get("stage", "startup")
        attempts = clock.setdefault("failures", {})
        attempts[failure_key] = attempts.get(failure_key, 0) + 1
        store.save(file, clock)
        if attempts[failure_key] > 2:
            raise RuntimeError(clock["reason"])
