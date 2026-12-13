import json
import shutil
import subprocess
import time

import psutil
from pydantic import Field

from . import store
from .config import Strict


class Budget(Strict):
    cpu_threads: int = Field(4, ge=1, le=12)
    worker_ram_gib: float = Field(18, ge=1, le=64)
    vram_fraction: float = Field(0.70, ge=0.1, le=0.9)
    gpu_temp_c: int = Field(84, ge=55, le=95)
    reserve_gib: float = Field(1, ge=0.5, le=100)
    storage_gib: float = Field(20, ge=0.1, le=1024)


def budget():
    with store.db() as c:
        r = c.execute("SELECT value FROM meta WHERE key='budget'").fetchone()
    return Budget.model_validate_json(r[0]) if r else Budget()


def set_budget(b):
    with store.db() as c:
        c.execute(
            "INSERT OR REPLACE INTO meta VALUES('budget',?)", (b.model_dump_json(),)
        )
    return b


def footprint():
    return sum(
        p.stat().st_size
        for root in (
            store.DATA,
            store.RUNS,
            store.STATE / "uploads",
            store.STATE / "campaigns",
        )
        if root.exists()
        for p in root.rglob("*")
        if p.is_file() and not p.name.endswith(".tmp")
    )


def probe():
    mem = psutil.virtual_memory()
    data = {
        "at": time.time(),
        "cpu": psutil.cpu_percent(),
        "ram_gib": (mem.total - mem.available) / 2**30,
        "worker_gib": psutil.Process().memory_info().rss / 2**30,
        "disk_free_gib": shutil.disk_usage(store.ROOT).free / 2**30,
        "gpu_pct": None,
        "gpu_temp_c": None,
        "vram_mib": None,
    }
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            row = subprocess.run(
                [
                    smi,
                    "--query-gpu=utilization.gpu,temperature.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                    "-i",
                    "0",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            data["gpu_pct"], data["gpu_temp_c"], data["vram_mib"] = [
                float(v.strip()) for v in row.stdout.strip().split(",")
            ]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return data


def record():
    snap = probe()
    with store.db() as c:
        c.execute(
            "CREATE TABLE IF NOT EXISTS telemetry(t INTEGER PRIMARY KEY,body TEXT NOT NULL)"
        )
        c.execute(
            "INSERT OR REPLACE INTO telemetry VALUES(?,?)",
            (int(snap["at"]), json.dumps(snap)),
        )
        c.execute("DELETE FROM telemetry WHERE t<?", (int(time.time()) - 86400,))
    return snap


def history():
    with store.db() as c:
        exists = c.execute(
            "SELECT 1 FROM sqlite_master WHERE name='telemetry'"
        ).fetchone()
        rows = (
            c.execute("SELECT body FROM telemetry ORDER BY t DESC LIMIT 200").fetchall()
            if exists
            else []
        )
    return [json.loads(r[0]) for r in reversed(rows)]
