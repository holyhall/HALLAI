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
