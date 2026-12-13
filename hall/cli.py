import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib import request

from . import store

URL = "http://127.0.0.1:8765"
PROJECT = Path(__file__).resolve().parents[1]


def api(path, body=None):
    req = request.Request(
        URL + "/api" + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "X-Hall-Client": "local"},
    )
    with request.urlopen(req, timeout=10) as r:
        return json.load(r)


def running():
    f = store.STATE / "server.json"
    if not f.exists():
        return None
    import psutil

    m = store.read(f)
    try:
        p = psutil.Process(m["pid"])
        if abs(p.create_time() - m["created"]) < 0.1 and "serve" in p.cmdline():
            return p
    except psutil.Error:
        pass
    return None


async def serve(port):
    import psutil
    import uvicorn
    from filelock import FileLock

    from .doctor import doctor

    with FileLock(store.STATE / "server.lock", timeout=0):
        from .runtime_log import redirect

        redirect(store.STATE / "station.log")
        (store.STATE / "server.stop").unlink(missing_ok=True)
        store.save(
            store.STATE / "server.json",
            {
                "pid": os.getpid(),
                "created": psutil.Process().create_time(),
                "port": port,
            },
        )
        try:
            store.save(store.STATE / "hardware.json", doctor())
            server = uvicorn.Server(
                uvicorn.Config(
                    "hall.service:app", host="127.0.0.1", port=port, access_log=False
                )
            )

            async def monitor():
                while not server.should_exit:
                    if (store.STATE / "server.stop").exists():
                        server.should_exit = True
                    await asyncio.sleep(0.25)

            watcher = asyncio.create_task(monitor())
            try:
                await server.serve()
            finally:
                watcher.cancel()
        finally:
            (store.STATE / "server.json").unlink(missing_ok=True)


def start(open_browser):
    if not (store.WEB / "index.html").exists():
        raise SystemExit("Сначала выполните bootstrap: отсутствует сборка интерфейса")
    if not running():
        with (store.STATE / "server.log").open("a", encoding="utf-8") as f:
            p = subprocess.Popen(
                [sys.executable, "-m", "hall.cli", "serve"],
                cwd=PROJECT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                start_new_session=os.name != "nt",
                stdout=f,
                stderr=f,
                stdin=subprocess.DEVNULL,
                env={**os.environ, "PYTHONUTF8": "1"},
            )
        for _ in range(120):
            if p.poll() is not None:
                raise SystemExit("Сервер завершился. Проверьте .state/server.log")
            try:
                if api("/health")["worker"]:
                    break
            except OSError:
                pass
            time.sleep(0.5)
        else:
            raise SystemExit(
                "Таймаут запуска. Проверьте .state/server.log и .state/worker.log"
            )
    print(URL)
    if open_browser:
        import webbrowser

        webbrowser.open(URL)


def stop():
    import psutil

    p = running()
    if not p:
        print("Станция остановлена")
        return
    (store.STATE / "server.stop").touch()
    try:
        p.wait(timeout=45)
    except (psutil.Error, OSError) as exc:
        raise SystemExit(f"Остановка ещё выполняется: {exc}")
    print("Станция остановлена")


def wait(job):
    for _ in range(1200):
        rows = api("/jobs")
        r = next((x for x in rows if x["id"] == job), None)
        if r and r["state"] == "completed":
            return r["result"]
        if r and r["state"] not in ("queued", "running"):
            raise RuntimeError(f"{job}: {r['state']}: {r['error']}")
        time.sleep(0.4)
    raise TimeoutError(job)


def smoke():
    start(False)
    m = wait(api("/sources/fixture", {})["id"])
    results = {}
    for model in ["Ridge", "HALL-TCN"]:
        out = wait(
            api(
                "/train",
                {
                    "dataset": m["dataset"],
                    "model": model,
                    "device": "cpu",
                    "epochs": 2,
                    "width": 32,
                },
            )["id"]
        )
        results[model] = out
    sim = wait(api("/backtests", {"run": results["Ridge"]["run"]})["id"])
    print(
        json.dumps(
            {"dataset": m, "training": results, "replay": sim},
            ensure_ascii=False,
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["serve", "start", "stop", "doctor", "smoke", "train"]
    )
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument(
        "--profile",
        choices=["smoke-cpu", "rtx3060-balanced", "overnight"],
        default="smoke-cpu",
    )
    parser.add_argument("--dataset")
    args = parser.parse_args()
    store.init()
    if args.command == "serve":
        asyncio.run(serve(args.port))
    elif args.command == "start":
        start(args.open)
    elif args.command == "stop":
        stop()
    elif args.command == "doctor":
        from .doctor import doctor

        print(json.dumps(doctor(), ensure_ascii=False, indent=2))
    elif args.command == "smoke":
        smoke()
    elif args.command == "train":
        from . import data

        dataset = args.dataset or next(
            (
                m["id"]
                for m in data.datasets()
                if m["source"] == "binance" and m["step"] == 60
            ),
            None,
        )
        if not dataset:
            raise SystemExit(
                "Выберите снимок через --dataset или загрузите минутный архив Binance"
            )
        start(False)
        config = store.read(PROJECT / "configs" / (args.profile + ".json"))
        print(api("/train", dict(dataset=dataset, **config)))


if __name__ == "__main__":
    main()
