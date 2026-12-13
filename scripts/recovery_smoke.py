"""Exercise restart, SSE cursor, pause/resume and cancel on an isolated local station."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

URL = "http://127.0.0.1:18765/api"
ROOT = Path(__file__).resolve().parents[1]


def api(path, body=None):
    req = Request(
        URL + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "X-Hall-Client": "local"},
    )
    with urlopen(req, timeout=10) as r:
        return json.load(r)


def until(fn, limit=90):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        try:
            if value := fn():
                return value
        except OSError:
            pass
        time.sleep(0.1)
    raise TimeoutError("Не достигнуто условие восстановления")


def main():
    with tempfile.TemporaryDirectory(prefix="hall-recovery-") as home:
        state = Path(home) / ".state"

        def start():
            p = subprocess.Popen(
                [sys.executable, "-m", "hall.cli", "serve", "--port", "18765"],
                cwd=ROOT,
                env={**os.environ, "HALL_HOME": home, "PYTHONUTF8": "1"},
                stdout=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            until(lambda: p.poll() is None and api("/health")["worker"])
            return p

        def stop(p):
            (state / "server.stop").touch()
            p.wait(timeout=45)

        def job(j):
            return next(x for x in api("/jobs") if x["id"] == j)

        p = start()
        try:
            sample = api("/sources/fixture", {})["id"]
            until(lambda: job(sample)["state"] == "completed")
            cfg = {
                "dataset": job(sample)["result"]["dataset"],
                "model": "HALL-TCN",
                "device": "cpu",
                "width": 32,
                "epochs": 35,
                "patience": 35,
                "window": 32,
                "batch": 64,
            }
            j = api("/train", cfg)["id"]
            until(
                lambda: any(v["kind"] == "epoch" for v in api("/jobs/" + j + "/events"))
            )
            api("/jobs/" + j + "/pause", {})
            until(lambda: job(j)["state"] == "paused")
            checkpoint = Path(home) / "runs" / j / "checkpoint.pt"
            assert checkpoint.stat().st_size > 10000
            api("/jobs/" + j + "/resume", {})
            until(lambda: job(j)["state"] == "running")
            stop(p)
            p = start()
            until(lambda: job(j)["state"] == "interrupted")
            api("/jobs/" + j + "/resume", {})
            until(
                lambda: (
                    sum(e["kind"] == "resume" for e in api("/jobs/" + j + "/events"))
                    >= 1
                    and job(j)["state"] == "running"
                )
            )
            cursor = api("/jobs/" + j + "/events")[0]["seq"]
            req = Request(
                URL + "/jobs/" + j + "/stream", headers={"Last-Event-ID": str(cursor)}
            )
            with urlopen(req, timeout=8) as stream:
                line = stream.readline().decode().strip()
                assert line.startswith("id: ") and int(line.split()[1]) > cursor
            api("/jobs/" + j + "/cancel", {})
            until(lambda: job(j)["state"] == "cancelled")
            print(
                "RECOVERY OK: checkpoint, interruption, resume, SSE cursor, cancellation"
            )
        finally:
            if p.poll() is None:
                stop(p)


if __name__ == "__main__":
    main()
