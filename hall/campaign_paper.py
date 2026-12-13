"""Forward-only observation of a frozen USD-M model, with finite paper sessions."""

import json
import time
from urllib.parse import urlencode

import numpy as np

from . import campaign_data as cd
from . import futures, store
from .campaign import folder
from .campaign_final import predictor
from .config import Scenario
from .sim import Ledger, dec, export_result
from .sources import fetch


def observe(symbol, tick):
    if symbol not in ("BTCUSDT", "ETHUSDT"):
        raise ValueError("Неизвестный контракт")

    def get(path, params):
        return json.loads(
            fetch(
                "https://fapi.binance.com/" + path + "?" + urlencode(params),
                lambda *_: None,
                tick,
            )
        )

    result = {}
    for kind in ("klines", "markPriceKlines", "indexPriceKlines"):
        params = {
            "pair" if kind == "indexPriceKlines" else "symbol": symbol,
            "interval": "1m",
            "limit": 180,
        }
        result[kind] = get("fapi/v1/" + kind, params)
    result["fundingRate"] = get("fapi/v1/fundingRate", {"symbol": symbol, "limit": 8})
    result["metrics"] = get(
        "futures/data/openInterestHist", {"symbol": symbol, "period": "5m", "limit": 48}
    )
    return {"received": time.time(), "rows": result}


def unpack(tape):
    received = tape["received"]
    raw = tape["rows"]
    aux = {}
    for kind in ("klines", "markPriceKlines", "indexPriceKlines"):
        rows = [r for r in raw[kind] if len(r) == 12 and int(r[6]) / 1000 < received]
        t = np.array([int(r[0]) // 1000 for r in rows], dtype="int64")
        if (
            len(t) < 130
            or np.any(np.diff(t) != 60)
            or not 0 <= received - (t[-1] + 60) < 120
        ):
            raise ValueError("Пропуск или устаревшие закрытые свечи USD-M")
        values = {
            k: np.array([float(r[i]) for r in rows])
            for i, k in enumerate(("open", "high", "low", "close", "volume"), 1)
        }
        if not all(np.isfinite(v).all() for v in values.values()) or np.any(
            values["low"] <= 0
        ):
            raise ValueError("Недопустимый поток цен")
        aux[kind] = dict(time=t, available_at=t + 60, **values)
    funding = raw["fundingRate"]
    t = np.array([int(r["fundingTime"]) for r in funding], dtype="int64")
    aux["fundingRate"] = {
        "time": t // 1000,
        "available_at": (t + 999) // 1000,
        "rate": np.array([float(r["fundingRate"]) for r in funding]),
        "mark": np.array([float(r["markPrice"]) for r in funding]),
    }
    oi = raw["metrics"]
    t = np.array([int(r["timestamp"]) // 1000 for r in oi], dtype="int64")
    aux["metrics"] = {
        "time": t,
        "available_at": t + 300,
        "oi": np.array([float(r["sumOpenInterest"]) for r in oi]),
    }
    return aux["klines"], aux


def run(job, cfg, log, boundary):
    dest = store.RUNS / job
    dest.mkdir(parents=True, exist_ok=True)
    source = folder(cfg["campaign"])
    frozen = store.read(source / "freeze.json")
    holdout = store.read(source / "holdout.json")
    artifact = source / "frozen"
    if any(futures.filehash(artifact / k) != h for k, h in frozen["hashes"].items()):
        raise ValueError("Изменились веса")
    pre = store.read(artifact / "preprocess.json")
    predict = predictor(frozen, pre, artifact)
    config = frozen["config"]
    c = Scenario(
        run=cfg["campaign"],
        horizon=300,
        gas_quote=0,
        **{k: config[k] for k in ("fee_bps", "spread_bps", "delay_s", "threshold_bps")},
    )
    first = time.monotonic()
    # Persist observations before processing. A resumed session replays its own tape.
    ledger = Ledger(c, 60)
    observations = []

    def consume(tape):
        b, aux = unpack(tape)
        f = aux["fundingRate"]

        def settlement(pos, t):
            use = (f["available_at"] > pos["fill"]) & (f["available_at"] <= t)
            return (
                dec(pos["sign"])
                * pos["quantity"]
                * dec(float(np.sum(f["mark"][use] * f["rate"][use])))
            )

        ledger.settlement = settlement
        i = len(b["time"]) - 1
        t = int(b["time"][i])
        if ledger.last is not None and t <= ledger.last:
            return
        ledger.quote(
            t, float(b["open"][i]), float(b["high"][i - 1]), float(b["low"][i - 1])
        )
        features, names = cd.feature_matrix(b, lambda kind, key: aux[kind])
        if names != pre["features"] or pre["version"] != cd.FEATURE_VERSION:
            raise ValueError("Версия признаков изменилась")
        p = float(predict(b, features, np.array([i]))[0])
        ledger.signal(t + 60, p, observed=tape["received"])
        for obs in observations[-6:]:
            if obs["origin"] + 300 == t + 60:
                obs["actual"] = 10000 * np.log(b["close"][i] / obs["price"])
        observations.append(
            {
                "origin": t + 60,
                "received": tape["received"],
                "price": float(b["close"][i]),
                "prediction": p,
            }
        )

    path = dest / "tape.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            consume(json.loads(line))
    elapsed = (
        (observations[-1]["received"] - observations[0]["received"])
        if observations
        else 0
    )
    while time.monotonic() - first + elapsed < cfg["seconds"]:
        boundary()
        tape = observe(config["symbol"], boundary)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(tape) + "\n")
        consume(tape)
        log("paper_tick", {"bars": len(observations), "model": frozen["candidate"]})
        if ledger.interrupted:
            break
        for _ in range(60):
            if time.monotonic() - first + elapsed >= cfg["seconds"]:
                break
            boundary()
            time.sleep(1)
    result = export_result(
        dest, ledger, c, "campaign-paper", job, {"dataset": frozen["snapshot"]}
    )
    report = store.read(dest / "report.json")
    errors = [abs(o["prediction"] - o["actual"]) for o in observations if "actual" in o]
    report.update(
        frozen=frozen,
        holdout_mae=holdout["mae"],
        forward_mae=float(np.mean(errors)) if errors else None,
        realized=len(errors),
        forecasts=observations,
        assumptions="Binance USD-M, закрытые бары по публичному GET. Следующий доступный open после решения и задержки. Funding по расчётной ставке и опубликованному mark. Фиксированные веса.",
    )
    store.save(dest / "report.json", report)
    return result
