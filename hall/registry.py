import json
import time

import joblib
import numpy as np

from . import data, research, store
from .config import Train


def model_card(run):
    card = store.read(store.RUNS / store.safe_id(run) / "report.json")
    if card["kind"] != "train":
        raise ValueError("Нужен завершённый эксперимент")
    return card


def register(run, status, tags, notes):
    card = model_card(run)
    if status == "validated":
        with store.db() as con:
            row = con.execute(
                "SELECT id FROM jobs WHERE kind='holdout' AND state='completed' AND json_extract(config,'$.run')=?",
                (run,),
            ).fetchone()
        if not row or not (store.RUNS / row[0] / "report.json").is_file():
            raise ValueError("Требуется отдельная завершённая проверка модели")
        measured = store.read(store.RUNS / row[0] / "report.json")
        if measured.get("config", {}).get("run") != run or not measured.get("metrics"):
            raise ValueError("Отсутствуют измеренные метрики проверки")
    record = {
        "snapshot": card["dataset"]["id"],
        "horizons": card["config"]["horizons"],
        "source": "holdout/" + row[0]
        if status == "validated"
        else "development/" + run,
        "status": status,
        "tags": tags,
        "notes": notes,
        "updated": time.time(),
    }
    with store.db() as c:
        c.execute(
            "INSERT OR REPLACE INTO meta VALUES(?,?)",
            ("model:" + run, json.dumps(record)),
        )
    return record


def reference(run):
    card = model_card(run)
    key = "reference:" + card["dataset"]["id"]
    with store.db() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        history = json.loads(row[0]) if row else []
        history.append({"run": run, "at": time.time()})
        c.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, json.dumps(history)))
    return history[-1]


def registry():
    with store.db() as c:
        rows = c.execute(
            "SELECT * FROM meta WHERE key LIKE 'model:%' OR key LIKE 'reference:%'"
        ).fetchall()
    return {r["key"]: json.loads(r["value"]) for r in rows}


def seal_key(m):
    # Identical instrument and test dates stay sealed even after raw-file repackaging.
    return "holdout:" + m["source"] + ":" + m["symbol"] + ":" + str(m["end"])


def final_test(job, run, log, boundary):
    card = model_card(run)
    c = Train.model_validate(card["config"])
    m = card["dataset"]
    src = store.RUNS / run
    b = data.bars(m["id"])
    from .cross import context

    s = research.prepare(b, m["step"], c.horizons, c.window, c.fold, context(c, m, b))
    end = len(b["time"])
    lo = int(0.9 * end)
    t = np.asarray(b["time"])
    span = c.window + research.WARMUP - 1
    ix = np.arange(lo + span, end - max(s.offsets))
    ix = ix[
        t[ix + max(s.offsets)] - t[ix - span] == (span + max(s.offsets)) * m["step"]
    ]
    if len(ix) < 8:
        raise ValueError("Итоговое окно слишком коротко")
    boundary()
    key = seal_key(m)
    with store.db() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        if row and row[0] != job:
            raise ValueError("Holdout уже открыт. Требуется новый конечный период.")
        db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, job))
    if c.model.startswith("HALL"):
        import torch

        from .neural import Network, predict_net

        model = Network(c)
        model.load_state_dict(
            torch.load(src / "weights.pt", map_location="cpu", weights_only=True)
        )
        outputs = predict_net(model, s.x, ix, c.window, c.batch)
    else:
        model = joblib.load(src / "baseline.joblib")
        outputs = research.linear_predict(model, s.x[ix])
    metrics = {}
    for j, h in enumerate(c.horizons):
        pred, logits, q = outputs[j]
        p = research.softmax(logits.astype(float) / card["temperature"][j])
        metrics[str(h)] = research.metrics(s.y[ix, j], pred, p, q)
    report = {
        "id": job,
        "kind": "holdout",
        "created": time.time(),
        "config": {"run": run, "dataset": m["id"]},
        "dataset": m,
        "bounds": [lo, end],
        "first_origin": b["available_at"][ix[0]],
        "last_origin": b["available_at"][ix[-1]],
        "metrics": metrics,
    }
    store.save(store.RUNS / job / "report.json", report)
    return {"run": job, "n": len(ix)}
