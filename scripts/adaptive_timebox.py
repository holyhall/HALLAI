"""Exercise the full pinned development protocol on a five-minute wall clock."""

import json
import time

from hall import store
from hall.campaign import folder
from hall.cli import api
from scripts.campaign_acceptance import until


def main():
    if any(
        r["state"] in ("running", "queued", "pausing", "cancelling")
        for r in api("/jobs")
    ):
        raise RuntimeError("Для измерения нужен свободный worker")
    job = api(
        "/campaigns",
        {
            "profile": "Adaptive Custom",
            "development_scope": "full",
            "compute_seconds": 300,
            "models": ["HALL-GRU"],
        },
    )["id"]
    print(job, flush=True)

    def finished():
        d = api("/campaigns/" + job)
        if d["state"] in ("failed", "paused", "cancelled"):
            raise RuntimeError(d.get("error") or d.get("errors") or d["state"])
        return d if d["state"] == "completed" else False

    d = until(finished, 325)
    rows = d["results"]
    clock = d["clock"]
    assert (
        abs(clock["deadline"] - d["created"] - 300) < 0.01
        and d["stopped_at"] <= clock["deadline"] + 2
    )
    assert {r["model"] for r in rows} >= {
        "Zero",
        "Momentum",
        "Ridge",
        "LightGBM",
        "HALL-GRU",
    }
    assert d["quality"]["rows"] == 2211768 and d["quality"]["last"] < d["holdout_start"]
    assert d["holdout_result"] is None and not (folder(job) / "holdout.json").exists()
    assert (
        not d["errors"]
        and d["benchmark"]["device"] == "cuda"
        and len(rows) == len({r["task"] for r in rows})
    )
    assert any(v["spec"]["parent"] for v in d["decisions"])
    store.save(
        store.STATE / "adaptive-timebox.json",
        {
            "id": job,
            "test": "300s full development",
            "checked": time.time(),
            "reason": d["stop_reason"],
            "clock": clock,
            "rows": len(rows),
            "coverage": d["quality"],
            "decisions": len(d["decisions"]),
            "children": sum(bool(s["spec"]["parent"]) for s in d["decisions"]),
            "holdout": d["holdout"],
            "verdict": d["verdict"],
        },
    )
    print(
        json.dumps(
            {
                "id": job,
                "stop": d["stop_reason"],
                "completed": len(rows),
                "unused_seconds": clock["deadline"] - d["stopped_at"],
            }
        )
    )


if __name__ == "__main__":
    main()
