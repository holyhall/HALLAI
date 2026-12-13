"""Explicit freeze and one audited holdout disclosure per dataset snapshot."""

import json
import time
import uuid

from filelock import FileLock

from . import futures, store
from .campaign import folder


def require_final_access(job):
    from .adaptive_policy import PROFILES

    with store.db() as con:
        row = con.execute(
            "SELECT config FROM jobs WHERE id=? AND kind='campaign'", (job,)
        ).fetchone()
    if row and json.loads(row["config"]).get("profile") in PROFILES:
        raise ValueError("Финальный holdout закрыт для адаптивного исследования")
    if (folder(job) / "plan.json").exists():
        raise ValueError("Финальный holdout закрыт для адаптивного исследования")


def freeze(job, candidate):
    require_final_access(job)
    dest = folder(job)
    with FileLock(dest / "freeze.lock", timeout=10):
        if (dest / "freeze.json").exists():
            frozen = store.read(dest / "freeze.json")
            if frozen["candidate"] != candidate:
                raise ValueError("Конфигурация уже зафиксирована")
            return frozen
        state = store.read(dest / "progress.json")
        if state["stages"].get("report", {}).get("status") != "completed":
            raise ValueError("Дождитесь итогового отчёта")
        if not any(
            r["candidate"] == candidate and r["folds"] == 3 for r in state["ranking"]
        ):
            raise ValueError("Нужны три завершённых внешних фолда")
        row = next(
            r
            for r in state["results"]
            if r["candidate"] == candidate and r["fold"] == 3 and r["seed"] == 42
        )
        trial = dest / "trials" / row["task"]
        files = ["preprocess.json"]
        if row["model"].startswith("HALL"):
            files.append("weights.pt")
        elif row["model"] in ("Ridge", "LightGBM"):
            files.append("model.joblib")
        hashes = {}
        for name in files:
            raw = (trial / name).read_bytes()
            hashes[name] = store.digest(raw)
            store.atomic(dest / "frozen" / name, raw)
        frozen = {
            "candidate": candidate,
            "model": row["model"],
            "task": row["task"],
            "hashes": hashes,
            "at": time.time(),
            "snapshot": state["snapshot"],
            "code": state.get("resumed_code", [state["code"]])[-1],
            "seed": 42,
            "fold": 3,
            "config": state["config"],
        }
        store.save(dest / "freeze.json", frozen)
        store.emit(job, "freeze", frozen)
        return frozen


def request_reveal(job):
    require_final_access(job)
    frozen = store.read(folder(job) / "freeze.json")
    key = "campaign-holdout-" + frozen["snapshot"]
    child = uuid.uuid4().hex[:16]
    now = time.time()
    with store.db() as con:
        con.execute("BEGIN IMMEDIATE")
        if con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone():
            raise ValueError("Раскрытие данного снимка уже зарегистрировано")
        con.execute(
            "INSERT INTO jobs VALUES(?,?,?,?,?,?,NULL,NULL,0)",
            (
                child,
                "campaign-holdout",
                "queued",
                json.dumps({"campaign": job}),
                now,
                now,
            ),
        )
        con.execute(
            "INSERT INTO meta VALUES(?,?)",
            (key, json.dumps({"job": job, "child": child, "at": now})),
        )
        con.execute(
            "INSERT INTO events(job,created,kind,body) VALUES(?,?,?,?)",
            (
                job,
                now,
                "holdout-request",
                json.dumps({"child": child, "snapshot": frozen["snapshot"]}),
            ),
        )
    return {"id": child, "state": "queued"}


def predictor(frozen, pre, artifact):
    import joblib
    import numpy as np
    import torch

    from . import campaign_trials as ct
    from . import neural, research

    c = ct.CampaignTrain.model_validate(pre["config"])
    tag = frozen["model"]

    def predict(b, raw, indices):
        start = max(0, int(indices[0]) - c.window + 1)
        local = indices - start
        x = np.clip(
            (
                raw[start : int(indices[-1]) + 1]
                - np.asarray(pre["mean"], dtype="float32")
            )
            / np.asarray(pre["scale"], dtype="float32"),
            -12,
            12,
        )
        if tag.startswith("HALL"):
            return neural.predict_net(model, x, local, c.window, c.batch)[0][0]
        if tag == "Zero":
            return np.zeros(len(indices))
        if tag == "Momentum":
            return np.log(b["close"][indices] / b["close"][indices - 5]) * 10000
        return research.linear_predict(model, x[local])[0][0]

    if tag.startswith("HALL"):
        model = neural.Network(c, len(pre["features"])).to(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        model.load_state_dict(
            torch.load(artifact / "weights.pt", weights_only=True, map_location="cpu")
        )
    elif tag in ("LightGBM", "Ridge"):
        model = joblib.load(artifact / "model.joblib")
    return predict


def reveal(job, boundary):
    require_final_access(job)
    import numpy as np

    from . import campaign_data as cd
    from . import campaign_trials as ct

    dest = folder(job)
    frozen = store.read(dest / "freeze.json")
    artifact = dest / "frozen"
    if any(futures.filehash(artifact / k) != h for k, h in frozen["hashes"].items()):
        raise ValueError("Изменились замороженные артефакты")
    m = store.read(futures.root() / "snapshots" / frozen["snapshot"] / "manifest.json")
    pre = store.read(artifact / "preprocess.json")
    if pre["version"] != cd.FEATURE_VERSION:
        raise ValueError("Несовместимая версия признаков")
    boundary()
    b, x, y, names = cd.build(m, holdout=True)
    if names != pre["features"]:
        raise ValueError("Изменился порядок признаков")
    ix = cd.indices(b["time"], b["split"], len(x), len(x), True)
    predict = predictor(frozen, pre, artifact)
    parts = []
    for i in range(0, len(ix), 8192):
        boundary()
        parts.append(predict(b, x, ix[i : i + 8192]))
    from types import SimpleNamespace

    result = dict(
        scope="holdout",
        frozen=frozen,
        **ct.score(
            b, SimpleNamespace(y=y), ix, np.concatenate(parts), frozen["config"]
        ),
    )
    store.save(dest / "holdout.json", result)
    return {"campaign": job, "rows": len(ix), "mae": result["mae"]}
