import time
from itertools import product

from . import data, store
from .config import Scenario
from .registry import model_card
from .sim import Ledger


def stress(job, cfg, log, boundary):
    base = Scenario.model_validate(cfg["base"])
    card = model_card(base.run)
    m = card["dataset"]
    b = data.bars(m["id"])
    by_index = {
        f["index"]: f["prediction"]
        for f in store.read(store.RUNS / base.run / "forecast.json")
        if f["horizon"] == base.horizon
    }
    if not by_index:
        raise ValueError("Горизонт отсутствует в прогнозах")
    grid = list(product(cfg["fees"], cfg["delays"], cfg["leverages"]))
    if len(grid) > 64:
        raise ValueError("Максимум 64 сценария")
    results = []
    for f, d, l in grid:
        boundary()
        scenario = Scenario.model_validate(
            dict(base.model_dump(), fee_bps=f, delay_s=d, leverage=l)
        )
        engine = Ledger(scenario, m["step"])
        for i in range(min(by_index), max(by_index) + base.horizon // m["step"] + 1):
            t = b["available_at"][i]
            engine.quote(t, b["close"][i], b["high"][i], b["low"][i])
            if i in by_index:
                engine.signal(t, by_index[i])
            if engine.interrupted:
                break
        results.append(dict(fee_bps=f, delay_s=d, leverage=l, **engine.result()))
        log("scenario", {"done": len(results), "total": len(grid)})
    store.save(
        store.RUNS / job / "report.json",
        {
            "id": job,
            "kind": "stress",
            "created": time.time(),
            "config": cfg,
            "dataset": m,
            "scenario_version": 1,
            "cases": results,
        },
    )
    return {"run": job, "scenarios": len(results)}
