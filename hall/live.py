import itertools
import json
import math
import time

import joblib
import numpy as np

from . import data, research, sources, store
from .config import Train
from .sim import Ledger, export_result


def predictor(card):
    c = Train.model_validate(card["config"])
    root = store.RUNS / store.safe_id(card["id"])
    prep = card["preprocessing"]
    if c.model.startswith("HALL"):
        import torch

        from .neural import Network, predict_net

        model = Network(c)
        model.load_state_dict(
            torch.load(root / "weights.pt", map_location="cpu", weights_only=True)
        )

        def evaluate(x):
            return predict_net(model, x, [len(x) - 1], c.window, 1)
    else:
        model = joblib.load(root / "baseline.joblib")

        def evaluate(x):
            return research.linear_predict(model, x[-1:])

    def predict(b):
        x = research.features(b)
        x = np.clip(
            (x - np.asarray(prep["mean"], np.float32))
            / np.asarray(prep["scale"], np.float32),
            -12,
            12,
        )
        outputs = evaluate(x)
        return {h: float(o[0][0]) for h, o in zip(c.horizons, outputs)}

    return predict


def live_paper(job, c, card, duration, log, boundary):
    m = card["dataset"]
    if card["config"].get("companion"):
        raise ValueError(
            "Для модели с межрыночным контекстом доступен исторический replay"
        )
    if m["source"] not in ("binance", "collector") or m["step"] not in (1, 60, 300):
        raise ValueError("Для live нужна модель на совместимом Binance Spot источнике")
    dest = store.RUNS / job
    dest.mkdir(parents=True, exist_ok=True)
    stream = dest / "paper-stream.jsonl"
    if stream.exists():
        raise ValueError("Для нового live-интервала создайте новую сессию")
    predict = predictor(card)
    step = m["step"]
    engine = Ledger(c, step)
    started = time.monotonic()
    try:
        with stream.open("x", encoding="utf-8") as f:
            while time.monotonic() - started < duration:
                boundary()
                rows, received = sources.poll(
                    m["symbol"],
                    min(500, card["config"]["window"] + 32),
                    {1: "1s", 60: "1m", 300: "5m"}[step],
                    lambda *_: None,
                    boundary,
                )
                ts = [data.seconds(r[0]) + step for r in rows]
                if any(b - a != step for a, b in itertools.pairwise(ts)):
                    raise ValueError("Разрыв в окне признаков")
                if len(rows) < card["config"]["window"] + 16:
                    raise ValueError("Недостаточно live-контекста")
                if engine.last is not None and ts[-1] < engine.last:
                    raise ValueError("Время источника пошло назад")
                if engine.last != ts[-1]:
                    if engine.last and ts[-1] - engine.last > step:
                        raise ValueError("Пропущена live-котировка")
                    b = {k: [r[i] for r in rows] for i, k in enumerate(data.COLUMNS)}
                    b["available_at"] = ts
                    engine.quote(ts[-1], b["close"][-1], b["high"][-1], b["low"][-1])
                    before = time.perf_counter()
                    pred = predict(b)[c.horizon]
                    decision = time.time()
                    engine.signal(ts[-1], pred, decision=decision, observed=received)
                    event = {
                        "timing_version": 2,
                        "time": ts[-1],
                        "received": received,
                        "decision": decision,
                        "inference_ms": (time.perf_counter() - before) * 1000,
                        "prediction": pred,
                        "rows": rows,
                    }
                    f.write(json.dumps(event) + "\n")
                    f.flush()
                    log("paper_tick", {k: v for k, v in event.items() if k != "rows"})
                time.sleep(0.2 if step == 1 else min(2, step / 4))
    except Exception as exc:
        from .worker import Controlled

        engine.interrupted = True
        if isinstance(exc, Controlled):
            raise
        log("error", {"message": str(exc), "source": "live"})
        raise Controlled("interrupted") from exc
    finally:
        export_result(dest, engine, c, "live", job, card)
    return {"run": job, **engine.result()}


def reproduce(job, session, boundary):
    from .config import Scenario

    original = store.read(store.RUNS / store.safe_id(session) / "report.json")
    c = Scenario.model_validate(original["config"])
    card = store.read(store.RUNS / c.run / "report.json")
    engine = Ledger(c, card["dataset"]["step"])
    with (store.RUNS / session / "paper-stream.jsonl").open(encoding="utf-8") as f:
        for line in f:
            boundary()
            record = json.loads(line)
            row = record["rows"][-1]
            engine.quote(record["time"], row[4], row[2], row[3])
            if record.get("timing_version") == 2:
                engine.signal(
                    record["time"],
                    record["prediction"],
                    decision=record["decision"],
                    observed=record["received"],
                )
            else:
                engine.signal(math.ceil(record["decision"]), record["prediction"])
    engine.interrupted = original["metrics"]["interrupted"]
    dest = store.RUNS / job
    dest.mkdir(parents=True, exist_ok=True)
    stats = export_result(dest, engine, c, "paper", job, card)
    comparable = [
        {k: v for k, v in item.items() if k in old}
        for item, old in zip(engine.ledger, original["ledger"])
    ]
    if (
        comparable != original["ledger"]
        or len(engine.ledger) != len(original["ledger"])
        or engine.curve != original["equity"]
    ):
        raise ValueError("Повтор записи разошёлся с исходным журналом")
    store.save(
        dest / "lineage.json",
        {
            "session": session,
            "stream_sha256": store.digest(
                (store.RUNS / session / "paper-stream.jsonl").read_bytes()
            ),
        },
    )
    return {"run": job, **stats}
