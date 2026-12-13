"""Historical analogues, point-in-time event studies and bounded validation tuning."""

import json
import time
from datetime import datetime
from urllib.parse import urlparse

import numpy as np
from sklearn.linear_model import Ridge

from . import data, research, store
from .config import Search


def analogues(cfg):
    c = Search.model_validate(cfg)
    b = data.bars(c.dataset)
    m = data.manifest(c.dataset)
    times = np.array(b["available_at"])
    last = int(np.searchsorted(times, c.cutoff, side="right")) - 1
    w, h = c.window, c.horizon
    if last < 2 * w + h or times[last] - times[last - w] != w * m["step"]:
        raise ValueError("Недостаточно непрерывного контекста")
    p = np.log(np.asarray(b["close"][: last + 1], float))
    volume = np.log1p(np.asarray(b["volume"][: last + 1], float))
    r = np.diff(p, prepend=p[0])

    def shape(i):
        seq = r[i - w + 1 : i + 1]
        return (
            (seq - seq.mean()) / max(seq.std(), 1e-8),
            seq.std(),
            volume[i - w + 1 : i + 1].mean(),
        )

    target, vol, v = shape(last)
    ranked = []
    for end in range(w, last - w - h + 1, max(1, w // 8)):
        if times[end + h] - times[end - w] != (h + w) * m["step"]:
            continue
        vector, s, a = shape(end)
        distance = (
            np.sqrt(np.mean((vector - target) ** 2))
            + 0.1 * abs(np.log((vol + 1e-8) / (s + 1e-8)))
            + 0.05 * abs(a - v)
        )
        ranked.append((float(distance), end))
    selected = []
    for d, i in sorted(ranked):
        if all(abs(i - j) > w + h for _, j in selected):
            selected.append((d, i))
            if len(selected) >= c.k:
                break

    def series(i, end):
        return ((p[i - w : i + end + 1] - p[i - w]) * 10000).tolist()

    matches = [
        {
            "start": int(times[i - w]),
            "end": int(times[i]),
            "outcome_at": int(times[i + h]),
            "distance": d,
            "return_bps": float(10000 * (p[i + h] - p[i])),
            "series": series(i, h),
        }
        for d, i in selected
    ]
    vals = [m["return_bps"] for m in matches]
    base = [10000 * (p[i + h] - p[i]) for _, i in ranked]
    # Non-overlapping windows are ordered chronologically for a moving-block interval.
    ordered = np.array(
        [v["return_bps"] for v in sorted(matches, key=lambda v: v["end"])]
    )
    interval = None
    if len(ordered) >= 8:
        rng = np.random.default_rng(42)
        picks = rng.integers(0, len(ordered) - 1, size=(500, (len(ordered) + 1) // 2))
        blocks = (picks[:, :, None] + np.arange(2)).reshape(500, -1)[:, : len(ordered)]
        interval = np.quantile(
            np.median(ordered[blocks], axis=1), [0.025, 0.975]
        ).tolist()
    return {
        "median_ci95": interval,
        "ci_block": 2,
        "cutoff": int(times[last]),
        "dataset": m["id"],
        "metric": "RMS стандартизованных returns + расстояния volatility и log-volume",
        "query": series(last, 0),
        "matches": matches,
        "n": len(vals),
        "median": float(np.median(vals)) if vals else None,
        "baseline_median": float(np.median(base)) if base else None,
        "quantiles": np.quantile(vals, [0.1, 0.5, 0.9]).tolist() if vals else [],
        "small_sample": len(vals) < 20,
    }


def event_time(value):
    dt = datetime.fromisoformat(str(value))
    if dt.tzinfo is None:
        raise ValueError("Время события требует UTC offset")
    return dt.timestamp()


def add_events(rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 2000:
        raise ValueError("Ожидается от 1 до 2000 событий")
    cleaned = []
    for r in rows:
        rec = {
            k: (None if r.get(k) == "" else r.get(k))
            for k in (
                "event_id",
                "category",
                "scheduled_at",
                "published_at",
                "first_seen_at",
                "actual",
                "consensus",
                "previous",
                "revision",
                "source_url",
            )
        }
        if (
            not rec["event_id"]
            or not rec["category"]
            or urlparse(str(rec["source_url"])).scheme not in ("http", "https")
        ):
            raise ValueError("Нужны event_id, category и URL источника")
        for field in ("scheduled_at", "published_at", "first_seen_at"):
            if rec[field]:
                event_time(rec[field])
        if not rec["first_seen_at"]:
            raise ValueError("Отсутствует first_seen_at")
        if rec["actual"] is not None and not rec["published_at"]:
            raise ValueError("Для actual требуется published_at")
        cleaned.append(rec)
    with store.db() as con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT value FROM meta WHERE key='events'").fetchone()
        items = json.loads(row[0]) if row else {}
        for r in cleaned:
            key = json.dumps([r["event_id"], r["first_seen_at"], r["revision"]])
            if key in items and items[key] != r:
                raise ValueError("Конфликт версии события")
            items[key] = r
        if len(items) > 10000:
            raise ValueError("Превышен лимит событий")
        con.execute(
            "INSERT OR REPLACE INTO meta VALUES('events',?)", (json.dumps(items),)
        )
    return len(cleaned)


def events_at(cutoff):
    with store.db() as c:
        row = c.execute("SELECT value FROM meta WHERE key='events'").fetchone()
    items = list(json.loads(row[0]).values()) if row else []
    latest = {}
    for r in sorted(items, key=lambda r: event_time(r["first_seen_at"])):
        if event_time(r["first_seen_at"]) > cutoff:
            continue
        if not r["published_at"] or event_time(r["published_at"]) > cutoff:
            r.update(actual=None, previous=None, revision=None, published_at=None)
        latest[r["event_id"]] = r
    return list(latest.values())


def event_study(dataset, category, w=10):
    m = data.manifest(dataset)
    b = data.bars(dataset)
    t = np.asarray(b["available_at"])
    p = np.log(np.asarray(b["close"], float))
    items = events_at(float(t[-1]))
    centers = sorted(
        {
            int(np.searchsorted(t, event_time(r["published_at"])))
            for r in items
            if r["published_at"] and r["category"] == category
        }
    )
    all_centers = [
        int(np.searchsorted(t, event_time(r["published_at"])))
        for r in items
        if r["published_at"]
    ]
    occupied = set()
    obs = []
    controls = []
    for i in centers:
        if (
            i < w
            or i + w >= len(p)
            or t[i + w] - t[i - w] != 2 * w * m["step"]
            or any(abs(i - j) <= 2 * w for j in occupied)
        ):
            continue
        if sum(abs(i - j) <= 2 * w for j in all_centers) > 1:
            continue
        candidates = [
            j
            for j in range(w, i - 2 * w, w)
            if t[j + w] - t[j - w] == 2 * w * m["step"]
            and all(abs(j - k) > 2 * w for k in [*all_centers, *occupied])
        ]
        if not candidates:
            continue
        volatility = lambda j: np.std(np.diff(p[j - w : j]))
        control = min(candidates, key=lambda j: abs(volatility(i) - volatility(j)))
        occupied.update([i, control])
        obs.append((p[i - w : i + w + 1] - p[i - 1]) * 10000)
        controls.append((p[control - w : control + w + 1] - p[control - 1]) * 10000)
    ci = None
    if len(obs) >= 8:
        rng = np.random.default_rng(42)
        sample = np.array(obs) - np.array(controls)
        starts = rng.integers(0, len(obs) - 1, size=(300, (len(obs) + 1) // 2))
        picks = (starts[:, :, None] + np.arange(2)).reshape(300, -1)[:, : len(obs)]
        ci = np.quantile(sample[picks].mean(1), [0.025, 0.975], axis=0).tolist()
    return {
        "paired_ci95": ci,
        "block_size": 2,
        "n": len(obs),
        "offset_s": (np.arange(-w, w + 1) * m["step"]).tolist(),
        "mean": np.mean(obs, axis=0).tolist() if obs else [],
        "control": np.mean(controls, axis=0).tolist() if controls else [],
        "note": "Сопоставление по предшествующей волатильности; описательное исследование.",
    }


def tune(job, cfg, log, boundary):
    import optuna

    m = data.manifest(cfg["dataset"])
    if m["source"] == "collector":
        raise ValueError("Для поиска нужен исторический снимок с регулярной сеткой")
    b = data.bars(m["id"])
    sets = [
        research.prepare(b, m["step"], cfg["horizons"], cfg["window"], f)
        for f in (2, 1, 0)
    ]
    dest = store.RUNS / job
    dest.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=job,
        direction="minimize",
        storage="sqlite:///" + (dest / "optuna.sqlite").as_posix(),
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=cfg["seed"]),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3),
    )

    def objective(trial):
        boundary()
        alpha = trial.suggest_float("alpha", 0.01, 1000, log=True)
        scores = []
        for i, s in enumerate(sets):
            tr, va = s.splits["train"], s.splits["validation"]
            reg = Ridge(alpha=alpha).fit(s.x[tr], s.y[tr])
            scores.append(float(abs(reg.predict(s.x[va]) - s.y[va]).mean()))
            trial.report(np.mean(scores), i)
            if trial.should_prune():
                raise optuna.TrialPruned("median validation MAE")
        return float(np.mean(scores))

    def callback(study, trial):
        log(
            "trial",
            {
                "number": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "params": trial.params,
            },
        )

    done = sum(x.state.is_finished() for x in study.trials)
    study.optimize(
        objective,
        n_trials=max(0, cfg["trials"] - done),
        timeout=cfg["max_seconds"],
        callbacks=[callback],
    )
    report = {
        "id": job,
        "kind": "search",
        "created": time.time(),
        "config": cfg,
        "dataset": m,
        "best": study.best_params,
        "validation_mae": study.best_value,
        "trials": [
            {"n": t.number, "state": t.state.name, "params": t.params, "mae": t.value}
            for t in study.trials
        ],
    }
    store.save(dest / "report.json", report)
    return {
        "run": job,
        "alpha": study.best_params["alpha"],
        "validation_mae": study.best_value,
    }
