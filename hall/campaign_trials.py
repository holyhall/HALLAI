"""Measured model comparisons on disjoint inner and outer validation periods."""

import time
from dataclasses import replace
from datetime import UTC, datetime
from typing import Literal

import numpy as np
from pydantic import Field

from . import campaign_data as cd
from . import research, resources, store
from .config import Scenario, Train
from .decision import choose, entry_funnel, net_interval
from .sim import Ledger, dec


class CampaignTrain(Train):
    width: int = Field(64, ge=8, le=704)
    fold: int = Field(0, ge=0, le=5)


class AdaptiveTrain(CampaignTrain):
    horizons: list[Literal[300, 900, 1800, 3600]] = Field(
        default_factory=lambda: [300], min_length=1, max_length=1
    )
    weight_decay: float = Field(0.01, ge=0, le=1)
    dropout: float = Field(0.1, ge=0, le=0.7)
    min_delta: float = Field(0.0001, ge=0, le=0.1)
    leaves: int = Field(15, ge=3, le=63)
    min_child: int = Field(20, ge=5, le=1000)


def candidates(cfg):
    small = cfg["profile"] == "Smoke"
    grid = [
        ("HALL-TCN", 64, 0.001),
        ("HALL-TCN", 144, 0.0006),
        ("HALL-TCN", 200, 0.0004),
        ("HALL-GRU", 96, 0.001),
        ("HALL-Transformer", 80, 0.0006),
    ]
    if not small:
        grid += [(m, w, lr / 3) for m, w, lr in grid]
    return [
        {"model": m, "width": w, "lr": lr, "key": f"{m}-{w}-{lr:.6f}"}
        for m, w, lr in grid
        if m in cfg["models"]
    ]


def config(m, c, seed, small, batch):
    return CampaignTrain(
        dataset=m["id"],
        model=c["model"],
        width=c.get("width", 64),
        lr=c.get("lr", 0.001),
        horizons=[300],
        window=cd.WINDOW,
        epochs=1 if small else 8,
        patience=1 if small else 3,
        max_seconds=28800,
        batch=batch,
        seed=seed,
        device="auto",
    )


def benchmark(s, m, tick, grid=None, dest=None, *, adaptive=False):
    import torch

    from .neural import Network, objective

    limit = resources.budget()
    torch.set_num_threads(limit.cpu_threads)
    devices = ["cpu"]
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(limit.vram_fraction)
        devices.append("cuda")
    probes = []
    verified = {}
    for device in devices:
        configurations = (
            [{"model": "HALL-TCN", "width": 64}]
            if device == "cpu"
            else list(
                {
                    (c["model"], c["width"]): c
                    for c in (grid or [{"model": "HALL-TCN", "width": 64}])
                }.values()
            )
        )
        for candidate, batch in [
            (c, b)
            for c in configurations
            for b in ([16] if device == "cpu" else [32, 64, 128])
        ]:
            tick()
            try:
                torch.manual_seed(42)
                c = config(m, candidate, 42, True, batch)
                if adaptive:
                    c = AdaptiveTrain(**c.model_dump())
                net = Network(c, s.x.shape[1]).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=c.lr)
                scaler = torch.amp.GradScaler(
                    "cuda", enabled=device == "cuda", init_scale=512.0
                )
                ix = np.resize(s.splits["train"], batch)
                xb = torch.from_numpy(s.x[ix[:, None] + np.arange(1 - c.window, 1)]).to(
                    device
                )
                yb = torch.from_numpy(s.y[ix]).to(device)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                for step in range(5):
                    if step == 1:
                        if device == "cuda":
                            torch.cuda.synchronize()
                        start = time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device, enabled=device == "cuda"):
                        loss = objective(net(xb), yb)
                    if not torch.isfinite(loss):
                        raise ValueError("Benchmark loss NaN/Inf")
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                if device == "cuda":
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                if dest and device not in verified:
                    from .neural import checkpoint

                    path = dest / f"benchmark-{device}.pt"
                    checkpoint(
                        path,
                        {
                            "model": net.state_dict(),
                            "optimizer": opt.state_dict(),
                            "scaler": scaler.state_dict(),
                            "config": c.model_dump(),
                        },
                    )
                    restored = torch.load(path, map_location=device, weights_only=True)
                    if not all(
                        torch.equal(value, restored["model"][key])
                        for key, value in net.state_dict().items()
                    ):
                        raise ValueError("Не прошла контрольная загрузка benchmark")
                    verified[device] = path.name
                probes.append(
                    {
                        "device": device,
                        "model": c.model,
                        "width": c.width,
                        "batch": batch,
                        "samples_s": 4 * batch / seconds,
                        "epoch_s": len(s.splits["train"]) * seconds / (4 * batch),
                        "vram_mib": torch.cuda.max_memory_reserved() / 2**20
                        if device == "cuda"
                        else 0,
                    }
                )
            except torch.OutOfMemoryError:
                probes.append(
                    {
                        "device": device,
                        "model": c.model,
                        "width": c.width,
                        "batch": batch,
                        "error": "OOM",
                    }
                )
            finally:
                if device == "cuda":
                    torch.cuda.empty_cache()
    valid = [p for p in probes if "samples_s" in p and p["device"] == devices[-1]]
    per_model = {}
    for p in valid:
        key = f"{p['model']}-{p['width']}"
        if p["samples_s"] > per_model.get(key, {}).get("samples_s", 0):
            per_model[key] = p
    best = per_model.get("HALL-TCN-64") or valid[0]
    return {
        "probes": probes,
        "verified_checkpoints": verified,
        "by_model": per_model,
        "device": best["device"],
        "batch": best["batch"],
        "epoch_s": best["epoch_s"],
        "hardware": resources.probe(),
        "gpu": torch.cuda.get_device_name(0) if "cuda" in devices else None,
    }


def evaluate(b, ix, pred, cfg, mult, tick=lambda: None, *, rule=None, probability=None):
    from functools import lru_cache

    scenario = Scenario(
        run="campaign",
        fee_bps=cfg["fee_bps"] * mult,
        spread_bps=cfg["spread_bps"] * mult,
        delay_s=cfg["delay_s"],
        threshold_bps=cfg["threshold_bps"],
        horizon=cfg.get("horizon", 300),
        balance=cfg.get("virtual_balance", 10000),
        collateral=cfg.get("position_size", 100),
        max_exposure=cfg.get("max_exposure"),
        max_drawdown=cfg.get("max_drawdown"),
        max_loss=cfg.get("max_loss"),
        slippage_bps=cfg.get("slippage_bps", 0) * mult,
        funding_bps_day=cfg.get("funding_bps_day") or 0,
        gas_quote=0,
    )
    funding = b["funding"]
    mark = b["mark"]
    ftime = funding["available_at"]
    # Mark of the last fully closed bar at settlement.
    mx = np.searchsorted(mark["time"] + 60, ftime, side="right") - 1
    marks = np.full(len(ftime), np.nan)
    ok = mx >= 0
    marks[ok] = mark["close"][mx[ok]]
    if np.any(ok):
        marks[ok & (ftime - (np.r_[mark["time"], 0][mx] + 60) > 60)] = np.nan
    amounts = marks * funding["rate"]
    cum = np.r_[0, np.cumsum(np.nan_to_num(amounts))]
    unknown = np.r_[0, np.cumsum(~np.isfinite(amounts))]
    complete = True

    @lru_cache(maxsize=256)
    def covered(day):
        return (
            datetime.fromtimestamp(day * 86400, UTC).strftime("%Y-%m")
            in b["funded_months"]
        )

    def settlement(pos, t):
        nonlocal complete
        l, r = np.searchsorted(ftime, [pos["fill"], t], side="right")
        if (
            unknown[r] != unknown[l]
            or not covered(t // 86400)
            or not covered(pos["fill"] // 86400)
        ):
            complete = False
        return dec(pos["sign"]) * pos["quantity"] * dec(float(cum[r] - cum[l]))

    ledger = Ledger(
        scenario,
        60,
        settlement if cfg.get("funding_bps_day") is None else None,
        rule,
    )
    end = int(ix[-1]) + 1 + scenario.horizon // 60
    if end >= b["split"] and rule is not None:
        raise ValueError("Исполнение достигает закрытой границы")
    if end >= len(b["time"]):
        raise ValueError("Недостаточно котировок для закрытия позиции")
    if rule is not None and rule.volatility_multiple:
        past_indices = np.maximum(ix[:, None] + np.arange(-16, 1), 0)
        volatility = (
            np.std(np.diff(np.log(b["close"][past_indices]), axis=1), axis=1) * 10000
        )
    else:
        volatility = np.zeros(len(ix))
    j = 0
    start = int(ix[0]) + 1
    no_trade = rule is not None and not rule.active
    if no_trade:
        ledger.holds = len(ix)
    for i in (start, end) if no_trade else range(start, end + 1):
        if i % 1024 == 0:
            tick()
        t = int(b["time"][i])
        ledger.quote(
            t, float(b["open"][i]), float(b["high"][i - 1]), float(b["low"][i - 1])
        )
        if not no_trade and j < len(ix) and ix[j] + 1 == i:
            ledger.signal(
                t,
                float(pred[j]),
                volatility=float(volatility[j]),
                probability=None if probability is None else float(probability[j]),
            )
            j += 1
    out = ledger.result()
    curve = np.array([v["value"] for v in ledger.curve])
    times = np.array([v["time"] for v in ledger.curve])
    # Daily close-to-close equity returns in UTC, only complete days.
    days = np.where((times % 86400) == 0)[0]
    ret = (
        np.diff(np.log(curve[days]))
        if len(days) > 1
        and (curve[days] > 0).all()
        and np.all(np.diff(times[days]) == 86400)
        else []
    )
    sharpe = (
        float(np.mean(ret) / np.std(ret, ddof=1) * np.sqrt(365))
        if len(ret) >= 20 and np.std(ret) > 1e-12
        else None
    )
    half = (scenario.spread_bps / 2 + scenario.slippage_bps) / 10000
    costs = 0.0
    for trade in ledger.ledger:
        sign = 1 if trade["side"] == "LONG" else -1
        mid_entry = float(trade["entry"]) / (1 + sign * half)
        mid_exit = float(trade["exit"]) / (1 - sign * half)
        costs += float(trade["quantity"]) * (mid_entry + mid_exit) * half
    duration = times[-1] - times[0]
    ref = (
        scenario.collateral
        * out["exposure"]
        * (b["open"][end] / b["open"][int(ix[0]) + 1] - 1)
    )
    reliable = complete and not out["interrupted"] and not out["open_position"]
    correction = (
        0.05
        / (
            cfg.get("deep_candidates", 2)
            + 4 * len(cfg.get("horizons", [scenario.horizon]))
        )
        if cfg.get("research_mode") in ("intelligence", "ensemble")
        else None
    )
    interval = (
        net_interval(ledger.ledger, int(times[0]), int(times[-1]), correction)
        if reliable and rule is not None
        else None
    )
    return {
        "trades": out["closed"],
        "win_rate": out["hit_rate"],
        "profitable_trades": sum(float(r["net"]) > 0 for r in ledger.ledger),
        "losing_trades": sum(float(r["net"]) < 0 for r in ledger.ledger),
        "rejects": out["rejects"],
        "holds": out["holds"],
        "risk_locked": out["risk_locked"],
        "mean_net": out["mean_net"] if reliable else None,
        "net_return": float(out["closed_pnl"]) / scenario.balance if reliable else None,
        "net_ci": interval[:2] if interval is not None else None,
        **(
            {
                "adjusted_net_lower": interval[2] if interval is not None else None,
                "adjusted_alpha": correction,
                "entry_funnel": entry_funnel(
                    np.asarray(pred), volatility, probability, rule
                )
                if rule is not None
                else None,
                "engine_blocks": out["engine_blocks"],
                "reject_reasons": out["reject_reasons"],
                "closed_by_side": out["closed_by_side"],
            }
            if correction is not None
            else {}
        ),
        "gross": float(out["gross"]) + costs,
        "net": float(out["closed_pnl"]) if reliable else None,
        "drawdown": out["max_drawdown"] if reliable else None,
        "turnover": float(out["turnover"]),
        "profit_factor": out["profit_factor"] if reliable else None,
        "sharpe": sharpe if reliable else None,
        "fees": float(out["closed_fees"]),
        "funding": float(out["funding"]) if complete else None,
        "execution_cost": costs,
        "exposure": out["exposure"],
        "buy_hold_gross_equal_exposure": float(ref),
        "no_trade_net": 0,
        "seconds": int(duration),
        "complete": reliable,
        "curve": [
            [int(times[k]), round(float(curve[k]), 5)]
            for k in np.unique(
                np.linspace(0, len(times) - 1, min(90, len(times)), dtype=int)
            )
        ]
        if reliable
        else [],
    }


def score(b, s, ix, pred, cfg, tick=lambda: None, *, rule=None, probability=None):
    from .trial_metrics import paired_stats

    if not np.isfinite(pred).all():
        raise ValueError("Прогноз NaN/Inf")
    actual = np.asarray(s.y[ix, 0], dtype=np.float64)
    mae = float(np.abs(pred - actual).mean())
    zero = float(np.abs(actual).mean())
    base = evaluate(b, ix, pred, cfg, 1, tick, rule=rule, probability=probability)
    stress = evaluate(b, ix, pred, cfg, 2, tick, rule=rule, probability=probability)
    return {
        **paired_stats(actual, pred),
        "rows": len(ix),
        "start": int(b["available_at"][ix[0]]),
        "end": int(b["available_at"][ix[-1]]),
        "mae": mae,
        "zero_mae": zero,
        "delta": mae - zero,
        "finance": base,
        "stress_net": stress["net"],
        "stress_finance": {k: v for k, v in stress.items() if k != "curve"},
    }


def trial(
    dest,
    m,
    b,
    s,
    names,
    cand,
    fold,
    seed,
    cfg,
    batch,
    log,
    tick,
    *,
    training=None,
    phase=None,
    begin=None,
    on_eval=None,
):
    from . import trial_metrics

    start = time.monotonic()
    import joblib
    from threadpoolctl import threadpool_limits

    from . import neural

    dest.mkdir(parents=True, exist_ok=True)
    tag = cand["model"]
    profit = cfg.get("research_mode", "prediction") != "prediction"
    intelligence = cfg.get("research_mode") in ("intelligence", "ensemble")
    c = training or config(
        m,
        cand if tag != "Momentum" else {"model": "Zero"},
        seed,
        cfg["profile"] == "Smoke",
        batch,
    )
    c = c.model_copy(update={"fold": fold})
    scope = phase or ("screening" if fold == 0 else "walk-forward")
    meta = trial_metrics.context(dest, m, b, s, c, fold, scope)
    meta["architecture"] = tag
    if not tag.startswith("HALL"):
        meta["objective_version"] = {
            "Zero": "constant-zero/1",
            "Momentum": "lagged-return-5m/1",
            "Ridge": "ridge-l2+logit+empirical-quantiles/1",
            "LightGBM": "boosting-l2+multiclass+empirical-quantiles/1",
        }[tag]
    if begin:
        begin(meta)

    def metric(kind, body):
        log(kind, trial_metrics.event(meta, body))

    prefile = dest / "preprocess.json"
    legacy_resume = (
        (dest / "checkpoint.pt").exists()
        and prefile.exists()
        and "context" not in store.read(prefile)
    )
    if legacy_resume:
        old = store.read(prefile)
        if {**old["bounds"], "fold_id": fold} != s.bounds or old["snapshot"] != m["id"]:
            raise ValueError("Несовместимый старый checkpoint")
        c = CampaignTrain.model_validate(old["config"])
    else:
        store.save(
            prefile,
            {
                "version": cd.FEATURE_VERSION,
                "snapshot": m["id"],
                "features": names,
                "context": meta,
                "mean": s.mean.tolist(),
                "scale": s.scale.tolist(),
                "bounds": s.bounds,
                "config": c.model_dump(),
            },
        )
    if (
        training is not None
        and np.max(s.splits["evaluation"]) + c.horizons[0] // 60 + 2 >= b["split"]
    ):
        raise ValueError("Закрытая граница evaluation")
    ix = s.splits["evaluation"]
    info = {}
    logits = quantiles = None
    calibration_windows = cfg.get("calibration_windows", 8192) if intelligence else 2048
    inner = s.splits["validation"][-calibration_windows:]
    if cfg.get("research_mode") == "ensemble":
        validation = s.splits["validation"]
        end_fit = len(validation) // 5
        purge = c.horizons[0] // 60 + 2
        start_inner = np.searchsorted(
            validation, validation[end_fit - 1] + purge, side="right"
        )
        inner = validation[start_inner:][-calibration_windows:]
        s = replace(s, splits={**s.splits, "validation": validation[:end_fit]})
        info["stack_fit_boundary"] = (
            int(b["available_at"][validation[end_fit - 1]]) + c.horizons[0]
        )

    def baseline(indices):
        return (
            (
                np.zeros(len(indices))
                if tag == "Zero"
                else np.log(b["close"][indices] / b["close"][indices - 5]) * 10000
            ),
            None,
            None,
        )

    if tag.startswith("HALL"):
        net, trained = neural.train_net(c, s, dest, metric, tick)
        info.update(trained)

        def predict(indices):
            return neural.predict_net(net, s.x, indices, c.window, batch, tick)[0]
    elif tag in ("Zero", "Momentum"):
        predict = baseline
    else:
        with threadpool_limits(limits=resources.budget().cpu_threads):
            if tag == "Ridge":
                models = research.linear_fit(s, "Ridge", c.alpha)
            else:
                from .trees import fit_trees

                models = fit_trees(c, s, threads=resources.budget().cpu_threads)
            joblib.dump(models, dest / "model.joblib")
            if training is not None:
                reg, clf, _, _ = models[0]
                info["fitted_settings"] = {
                    "regressor": reg.get_params(),
                    "classifier": clf.get_params() if clf is not None else None,
                    "best_iteration": getattr(reg, "best_iteration_", None),
                }

        def predict(indices):
            return research.linear_predict(models, s.x[indices])[0]

    temperature = 1.0

    def confidence(prediction, scores):
        if scores is None:
            return None
        probabilities = research.softmax(scores.astype(float) / temperature)
        return np.where(prediction > 0, probabilities[:, 2], probabilities[:, 0])

    fitted = time.monotonic()
    rule = None
    execution = {**cfg, "horizon": c.horizons[0]}
    if profit:
        inner_pred, inner_logits, inner_quantiles = predict(inner)
        if inner_logits is not None:
            prefix = len(inner) // 4
            temperature = research.temperature(
                inner_logits[:prefix].astype(float),
                research.classes(s.y[inner[:prefix], 0]),
            )
        inner_probability = confidence(inner_pred, inner_logits)
        rule, calibration = choose(
            inner,
            inner_pred,
            s.y[inner, 0],
            inner_probability,
            execution,
            ix,
            lambda j, p, prob, action, multiple: evaluate(
                b, j, p, execution, multiple, tick, rule=action, probability=prob
            ),
        )
        info["decision"] = {
            **calibration,
            "inner_start": int(b["available_at"][inner[0]]),
            "inner_end": int(b["available_at"][inner[-1]]),
            "direction_temperature": temperature if inner_logits is not None else None,
        }
    if on_eval:
        on_eval(meta)
    pred, logits, quantiles = predict(ix)
    if training is not None and logits is not None:
        actual = s.y[ix, 0].astype(float)
        stats = research.metrics(
            actual, pred, research.softmax(logits.astype(float)), quantiles
        )
        err = actual[:, None] - quantiles
        tau = np.array([0.1, 0.5, 0.9])
        info["probabilistic"] = {
            **stats,
            "pinball": float(np.maximum(tau * err, (tau - 1) * err).mean()),
            "quantile_coverage": (actual[:, None] <= quantiles).mean(0).tolist(),
        }
        if profit:
            calibrated = research.metrics(
                actual,
                pred,
                research.softmax(logits.astype(float) / temperature),
                quantiles,
            )
            info["probabilistic"]["calibrated"] = {
                k: calibrated[k] for k in ("ece", "brier", "log_loss", "reliability")
            }
    replay_start = time.monotonic()
    if training is not None:
        from io import BytesIO

        buffer = BytesIO()
        arrays = {"available_at": b["available_at"][ix], "forecast_bps": pred}
        if logits is not None:
            arrays.update(logits=logits, quantiles=quantiles)
        if profit:
            arrays.update(
                inner_available_at=b["available_at"][inner],
                inner_forecast_bps=inner_pred,
            )
            if inner_logits is not None:
                arrays["inner_logits"] = inner_logits
                if intelligence:
                    arrays["inner_quantiles"] = inner_quantiles
        np.savez_compressed(buffer, **arrays)
        artifact = buffer.getvalue()
        store.atomic(dest / "predictions.npz", artifact)
        info["predictions_sha256"] = store.digest(artifact)
    scored = score(
        b,
        s,
        ix,
        pred,
        execution,
        tick,
        rule=rule,
        probability=confidence(pred, logits) if profit else None,
    )
    if intelligence:
        from .judge import evidence
        from .shadow import diagnostics

        if cfg.get("shadow", True):
            info["shadow"] = diagnostics(
                b, inner, inner_pred, ix, pred, execution, tick
            )
        if (
            cfg.get("meta", True)
            and tag == "Ridge"
            and cand["key"].startswith("Ridge/base")
        ):
            from .meta import experiment

            with threadpool_limits(limits=resources.budget().cpu_threads):
                info["meta"] = experiment(b, s, inner, ix, execution, tick, dest)
        info["judge"] = evidence({**scored, **info, "timings": {"fit": fitted - start}})
        info["research_fingerprints"] = {
            "fit": trial_metrics.fingerprint(
                [meta["split_hash"], c.model_dump(), names]
            ),
            "predictions": info.get("predictions_sha256"),
            "economics": trial_metrics.fingerprint(
                [
                    {
                        k: execution.get(k)
                        for k in (
                            "horizon",
                            "fee_bps",
                            "spread_bps",
                            "slippage_bps",
                            "delay_s",
                            "funding_bps_day",
                            "virtual_balance",
                            "position_size",
                            "max_exposure",
                            "max_drawdown",
                            "max_loss",
                        )
                    },
                    meta["evaluation_protocol"],
                ]
            ),
            "selection": trial_metrics.fingerprint(
                [info["decision"], cfg.get("research_mode")]
            ),
        }
    return dict(
        **scored,
        context=meta,
        hyperparameters=c.model_dump(),
        timings={
            "fit": fitted - start,
            "predict": replay_start - fitted,
            "replay": time.monotonic() - replay_start,
        },
        **info,
        model=tag,
        candidate=cand["key"],
        fold=fold,
        seed=seed,
        scope=scope,
        width=cand.get("width"),
        lr=cand.get("lr"),
    )


def ranking(rows):
    groups = {}
    for row in rows:
        if row["fold"] > 0:
            groups.setdefault(row["candidate"], []).append(row)
    result = []
    for candidate, items in groups.items():
        folds = {
            f: np.mean([r["delta"] for r in items if r["fold"] == f])
            for f in {r["fold"] for r in items}
        }
        result.append(
            {
                "candidate": candidate,
                "folds": len(folds),
                "trials": len(items),
                "delta": float(np.mean(list(folds.values()))),
                "all_better": bool(len(folds) == 3 and max(folds.values()) < 0),
            }
        )
    return sorted(result, key=lambda r: (-r["folds"], r["delta"], r["candidate"]))
