import json
import platform
import shutil
import sys

import psutil

from .store import ROOT


def hardware():
    mem = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_pct": psutil.cpu_percent(),
        "ram_used_gib": round((mem.total - mem.available) / 2**30, 2),
        "ram_gib": round(mem.total / 2**30, 2),
        "free_disk_gib": round(shutil.disk_usage(ROOT).free / 2**30, 2),
    }


def doctor():
    result = hardware()
    try:
        import torch

        result.update(
            torch=torch.__version__,
            cuda=torch.cuda.is_available(),
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        )
    except ImportError:
        result.update(torch=None, cuda=False, gpu=None)
    return result


if __name__ == "__main__":
    print(json.dumps(doctor(), ensure_ascii=False, indent=2))


def consistency(boundary):
    import hashlib
    import time

    from . import data, store

    rows = []
    for manifest in data.datasets():
        boundary()
        ok = True
        for name, key in (
            ("bars.parquet", "derived_sha256"),
            ("raw.bin", "raw_sha256"),
        ):
            path = store.DATA / manifest["id"] / name
            if not path.is_file():
                ok = False
                continue
            with path.open("rb") as f:
                ok &= hashlib.file_digest(f, "sha256").hexdigest() == manifest[key]
        rows.append({"dataset": manifest["id"], "ok": ok})
    result = {
        "checked": time.time(),
        "all_ok": all(x["ok"] for x in rows),
        "items": rows,
    }
    store.save(store.STATE / "consistency.json", result)
    if not result["all_ok"]:
        raise ValueError("Нарушена целостность снимка. См. диагностический отчёт.")
    return {"checked_datasets": len(rows), "all_ok": True}
