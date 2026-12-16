"""Ансамбли на совпадающих development-окнах и виртуальная оценка решений."""

import time
from itertools import combinations

import numpy as np
from sklearn.linear_model import Ridge

from . import store
from .decision import Rule, choose
from .prediction_artifacts import indices, read_prediction
from .trial_metrics import paired_stats

METHODS = ("mean", "vote", "quality", "stack", "regime")


def weights(pred, actual):
    error = pred - actual[:, None]
    scale = np.maximum(1, np.mean(abs(error), axis=0))
    corr = correlation(error)
    redundancy = 1 + np.maximum(corr - np.eye(len(scale)), 0).sum(axis=1)
    raw = 1 / (scale * redundancy)
    return raw / raw.sum()


def correlation(values):
    centered = values - values.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    normalized = centered / np.where(norms > 0, norms, 1)
    return normalized.T @ normalized


def combine(method, fit, actual, predict, fit_regime, regime):
    if method == "vote":
        return np.sign(np.sign(predict).sum(axis=1)) * np.median(
            abs(predict), axis=1
        ), {}
    if method == "stack":
        model = Ridge(alpha=100).fit(fit, actual)
        return model.predict(predict), {
            "coefficients": model.coef_.tolist(),
            "intercept": float(model.intercept_),
        }
    base = (
        np.full(fit.shape[1], 1 / fit.shape[1])
        if method == "mean"
        else weights(fit, actual)
    )
    result = predict @ base
    details = {"weights": base.tolist()}
    if method == "regime":
        details["regime_weights"] = {}
        for group in (False, True):
            mask = fit_regime == group
            if mask.sum() < 128:
                continue
            local = weights(fit[mask], actual[mask])
            result[regime == group] = predict[regime == group] @ local
            details["regime_weights"][str(group)] = local.tolist()
    return result, details


def accumulate(times, point, disagreement, vol, regime, cost, tau):
    result = np.zeros(len(point))
    state = 0.0
    for i, current in enumerate(point):
        direction = np.sign(current)
        evidence = (
            direction
            * max(0, abs(current) - cost)
            / (1 + disagreement[i] + 0.1 * vol[i])
        )
        if i and times[i] - times[i - 1] == 60 and regime[i] == regime[i - 1]:
            scaled_tau = abs(tau) / (1 + vol[i] / 10) if tau < 0 else tau
            decay = np.exp(-60 / abs(scaled_tau))
            if state * direction < 0:
                decay *= 0.25
            state = decay * state + (1 - decay) * evidence
        else:
            state = evidence
        # Старый сигнал не может в одиночку инициировать вход.
        if evidence * state > 0:
            result[i] = direction * min(abs(state), abs(evidence))
    return result


def sources(rows):
    groups = {}
    for row in rows:
        if row.get("spec", {}).get("variant") != "base" or row["model"] in (
            "Zero",
            "Momentum",
        ):
            continue
        context = row["context"]
        key = (row["fold"], context["horizon"], context["evaluation_protocol"])
        groups.setdefault(key, {}).setdefault(row["model"], row)
    return groups


def run(root, market, target, key, members, cfg, tick, *, accumulator=False):
    from .campaign import folder
    from .campaign_trials import evaluate

    start = time.monotonic()
    fold, horizon, protocol = key
    cfg = {**cfg, "horizon": horizon}
    loaded = [
        read_prediction(folder(r["campaign"]) if r.get("campaign") else root, r)[1]
        for r in members
    ]
    inner_time, eval_time = (
        loaded[0][name] for name in ("inner_available_at", "available_at")
    )
    if any(
        not np.array_equal(a["inner_available_at"], inner_time)
        or not np.array_equal(a["available_at"], eval_time)
        for a in loaded
    ):
        raise ValueError("Разные окна участников ансамбля")
    inner = indices(market, inner_time)
    external = indices(market, eval_time)
    cap = cfg.get("shadow_windows", 1024)
    external = external[-cap:]
    point = np.column_stack([a["inner_forecast_bps"] for a in loaded])
    out = np.column_stack([a["forecast_bps"][-cap:] for a in loaded])
    forward = horizon // 60 + 2
    cut = len(inner) // 2
    later = np.searchsorted(inner, inner[cut - 1] + forward, side="right")
    if len(inner) - later < 32 or inner[-1] + forward >= external[0]:
        return {
            "status": "insufficient_evidence",
            "reason": "Недостаточно разнесённых окон",
            "fold": fold,
            "horizon": horizon,
        }
    fit = point[:cut]
    actual = target[inner[:cut], 0]
    independent_base = all(
        (r.get("stack_fit_boundary") or int(inner_time[0])) < int(inner_time[0])
        for r in members
    )
    all_ix = np.r_[inner[later:], external]
    inputs = np.vstack((point[later:], out))
    past = np.maximum(all_ix[:, None] + np.arange(-16, 1), 0)
    vol = np.std(np.diff(np.log(market["close"][past]), axis=1), axis=1) * 10000
    fit_past = np.maximum(inner[:cut, None] + np.arange(-16, 1), 0)
    fit_vol = np.std(np.diff(np.log(market["close"][fit_past]), axis=1), axis=1) * 10000
    regime_threshold = float(np.median(fit_vol))
    regime = vol > regime_threshold
    split = len(inner) - later
    results = []
    methods = (
        cfg.get("ensemble_methods", list(METHODS)) if not accumulator else ["mean"]
    )
    for method in methods:
        tick()
        forecast, details = combine(
            method, fit, actual, inputs, fit_vol > regime_threshold, regime
        )
        if accumulator:
            cost = (
                2 * cfg["fee_bps"] + cfg["spread_bps"] + 2 * cfg.get("slippage_bps", 0)
            )
            policies = [
                ("point", np.sign(forecast) * np.maximum(0, abs(forecast) - cost))
            ]
            for tau in cfg.get("accumulator_memory", [120, 600, 1800, -600]):
                policies.append(
                    (
                        f"tau-{tau}",
                        accumulate(
                            market["available_at"][all_ix],
                            forecast,
                            inputs.std(axis=1),
                            vol,
                            regime,
                            cost,
                            tau,
                        ),
                    )
                )
        else:
            policies = [(method, forecast)]
        for label, signal in policies:
            inn, pred = signal[:split], signal[split:]
            if accumulator:
                rule = Rule(0, 0)
                calibration = {"diagnostic_fixed": True}
            else:
                rule, calibration = choose(
                    inner[later:],
                    inn,
                    target[inner[later:], 0],
                    None,
                    cfg,
                    external,
                    lambda j, p, prob, rule, m: evaluate(
                        market, j, p, cfg, m, tick, rule=rule
                    ),
                )
            metrics = {
                k: evaluate(market, external, pred, cfg, m, tick, rule=rule)
                for k, m in (("normal", 1), ("stress", 2))
            }
            # Фиксированный контроль даёт диагностические сделки даже при HOLD основной политики.
            if not accumulator:
                metrics["shadow"] = evaluate(
                    market, external, pred, cfg, 1, tick, rule=Rule(1, 1)
                )
            results.append(
                {
                    "method": label,
                    **details,
                    **metrics,
                    "admitted": rule.active and not accumulator,
                    "calibration": calibration,
                    **(
                        paired_stats(target[external, 0], pred)
                        if not accumulator
                        else {}
                    ),
                }
            )
    return {
        "status": "diagnostic_only",
        "fold": fold,
        "horizon": horizon,
        "protocol": protocol,
        "rows": len(external),
        "fit_rows": cut,
        "fit_end": int(inner_time[cut - 1]),
        "evaluation_start": int(market["available_at"][external[0]]),
        "evaluation_end": int(market["available_at"][external[-1]]),
        "source": [
            {"task": r["task"], "model": r["model"], "sha256": r["predictions_sha256"]}
            for r in members
        ],
        "correlation": correlation(fit).tolist(),
        "volatility_cut_bps": regime_threshold,
        "stack_base_validation_disjoint": independent_base,
        "results": results,
        "seconds": time.monotonic() - start,
    }


def advance(root, state, market, targets, cfg, remaining, tick, save, remembered=()):
    mode = cfg["ensemble_mode"]
    if mode == "single":
        return
    record = state.setdefault("ensemble_results", {})
    shares = cfg["research_budget"]
    limit = cfg["total_seconds"]
    for category, share in (("ensemble", shares[1]), ("accumulator", shares[2])):
        if not share or (category == "accumulator" and not cfg.get("accumulator")):
            continue
        spent = sum(
            r.get("seconds", 0) for r in record.values() if r["category"] == category
        )
        if spent + 2 > limit * share / 100 or remaining() < max(
            10, limit * shares[3] / 100
        ):
            continue
        for key, group in sorted(
            sources([*state["results"], *remembered]).items(),
            key=lambda item: (-item[0][0], item[0][1]),
        ):
            size = cfg["ensemble_size"]
            if len(group) < size:
                continue
            # Зарегистрированный порядок, без ранжирования по PnL этого окна.
            families = sorted(group)
            for names in combinations(families, size):
                identity = store.digest(repr((category, key, names)).encode())[:24]
                if identity in record:
                    continue
                tick()
                begun = time.monotonic()
                try:
                    item = run(
                        root,
                        market,
                        targets(key[1]),
                        key,
                        [group[n] for n in names],
                        cfg,
                        tick,
                        accumulator=category == "accumulator",
                    )
                except (FileNotFoundError, KeyError, ValueError) as exc:
                    item = {
                        "status": "invalid_data",
                        "fold": key[0],
                        "horizon": key[1],
                        "reason": type(exc).__name__,
                        "seconds": time.monotonic() - begun,
                    }
                record[identity] = {**item, "category": category}
                save()
                break
            else:
                continue
            break
