"""Небольшой экономический эксперимент с хронологическим Ridge cross-fit."""

from io import BytesIO
from itertools import pairwise

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import store
from .decision import Rule
from .shadow import Funding, opportunities
from .trial_metrics import stamps_hash

VERSION = "ridge-oof-net/1"
FEATURES = (
    "log_return_1",
    "log_return_5",
    "range",
    "log_volume",
    "volatility_16",
    "base_oof_bps",
)


def inputs(market, ix):
    close = market["close"]
    return np.column_stack(
        (
            10000 * np.log(close[ix] / close[ix - 1]),
            10000 * np.log(close[ix] / close[ix - 5]),
            10000 * np.log(market["high"][ix] / market["low"][ix]),
            np.log1p(market["volume"][ix]),
            np.std(
                np.diff(np.log(close[ix[:, None] + np.arange(-16, 1)]), axis=1), axis=1
            )
            * 10000,
        )
    )


def blocks(train, forward):
    edges = np.linspace(len(train) // 3, len(train), 4, dtype=int)
    for a, z in pairwise(edges):
        target = train[a:z]
        if len(target) == 0:
            continue
        past = train[train + forward < target[0]]
        if len(past) >= 32:
            yield past, target


def experiment(market, sample, inner, external, cfg, tick, destination=None):
    from .campaign_trials import evaluate

    horizon = cfg["horizon"]
    forward = horizon // 60 + 2
    train = sample.splits["train"]
    budget = min(len(train), 8192)
    train = train[np.linspace(0, len(train) - 1, budget, dtype=int)]
    if len(train) < 256:
        return {
            "version": VERSION,
            "status": "insufficient_evidence",
            "reason": "train_too_short",
        }

    def base(past):
        reg = make_pipeline(StandardScaler(), Ridge(alpha=10))
        return reg.fit(inputs(market, past), sample.y[past, 0])

    parts, provenance = [], []
    for past, target in blocks(train, forward):
        tick()
        prediction = base(past).predict(inputs(market, target))
        parts.append((target, prediction))
        provenance.append(
            {
                "fit_rows": len(past),
                "fit_index_sha": stamps_hash(past),
                "fit_label_end_bound": int(market["available_at"][past[-1]] + horizon),
                "prediction_start": int(market["available_at"][target[0]]),
                "prediction_end": int(market["available_at"][target[-1]]),
                "prediction_index_sha": stamps_hash(target),
                "rows": len(target),
            }
        )
    if len(parts) != 3:
        return {
            "version": VERSION,
            "status": "insufficient_evidence",
            "reason": "oof_blocks_unavailable",
        }
    ix, pred = (np.concatenate([p[j] for p in parts]) for j in (0, 1))
    fill = Funding(market)
    actual, finished = opportunities(market, ix, cfg, funding=fill)
    nominal = cfg["position_size"]
    y = actual * 10000 / nominal
    x = np.column_stack((inputs(market, ix), pred))
    cut = len(ix) * 3 // 4
    cal_time = market["available_at"][ix[cut]]
    boundary = market["available_at"][inner[0]]
    regressors, classifiers, economics_only, lower_q, stats = [], [], [], [], []
    for j in range(2):
        valid = np.isfinite(y[:, j])
        past = valid & (np.arange(len(ix)) < cut) & (finished[:, j] < cal_time)
        cal = valid & (np.arange(len(ix)) >= cut) & (finished[:, j] < boundary)
        if past.sum() < 32 or cal.sum() < 16:
            return {
                "version": VERSION,
                "status": "insufficient_evidence",
                "reason": "labels_or_funding_unavailable",
                "oof": provenance,
                "complete_labels": np.isfinite(y).sum(0).tolist(),
            }
        reg = make_pipeline(StandardScaler(), Ridge(alpha=25)).fit(x[past], y[past, j])
        direct = make_pipeline(StandardScaler(), Ridge(alpha=25)).fit(
            x[past, :-1], y[past, j]
        )
        probability = y[past, j] > 0
        classifier = None
        calibrator = None
        if probability.any() and not probability.all():
            classifier = make_pipeline(StandardScaler(), LogisticRegression(C=0.1)).fit(
                x[past], probability
            )
            observed = y[cal, j] > 0
            if observed.any() and not observed.all():
                logits = classifier.decision_function(x[cal]).reshape(-1, 1)
                calibrator = LogisticRegression(C=1).fit(logits, observed)
        prior = float(probability.mean())
        prior_mean = float(y[past, j].mean())
        q10 = float(np.quantile(y[cal, j] - reg.predict(x[cal]), 0.1))
        regressors.append(reg)
        classifiers.append((classifier, calibrator, prior, prior_mean))
        economics_only.append(direct)
        lower_q.append(q10)
        stats.append(
            {
                "meta_train": int(past.sum()),
                "meta_calibration": int(cal.sum()),
                "residual_q10_bps": q10,
                "constant_positive_prior": prior,
                "ridge_coefficients_scaled": reg[-1].coef_.tolist(),
                "probability_calibrated": calibrator is not None,
            }
        )
    base_fit = base(train)

    def score(indices):
        features = inputs(market, indices)
        point = base_fit.predict(features)
        enriched = np.column_stack((features, point))
        net = np.column_stack([reg.predict(enriched) for reg in regressors])
        probabilities = []
        for model, calibration, prior, _ in classifiers:
            if calibration is not None:
                probabilities.append(
                    calibration.predict_proba(
                        model.decision_function(enriched).reshape(-1, 1)
                    )[:, 1]
                )
            elif model is not None:
                probabilities.append(model.predict_proba(enriched)[:, 1])
            else:
                probabilities.append(np.full(len(point), prior))
        probs = np.column_stack(probabilities)
        bound = net + np.asarray(lower_q)
        winner = bound.argmax(axis=1)
        direction = np.where(
            bound[np.arange(len(winner)), winner] > 0, 1 - 2 * winner, 0
        )
        return net, probs, direction

    inner = inner[-cfg.get("shadow_windows", 1024) :]
    external = external[-cfg.get("shadow_windows", 1024) :]
    _, _, actions = score(inner)
    rule = Rule(0, 0)
    base_inner = evaluate(market, inner, actions, cfg, 1, tick, rule=rule)
    stress_inner = evaluate(market, inner, actions, cfg, 2, tick, rule=rule)
    eligible = all(
        (v["net"] or 0) > 0
        and v["trades"] >= cfg["min_trades"]
        and not v["risk_locked"]
        for v in (base_inner, stress_inner)
    )
    pred_net, probability, proposals = score(external)
    labels, _ = opportunities(market, external, cfg, funding=fill)
    labels = labels * 10000 / nominal
    for j, item in enumerate(stats):
        valid = np.isfinite(labels[:, j])
        estimate = pred_net[valid, j]
        target = labels[valid, j]
        item["evaluation_known"] = int(valid.sum())
        if not valid.any():
            continue
        positive = target > 0
        pr = np.clip(probability[valid, j], 1e-9, 1 - 1e-9)
        item.update(
            mae_bps=float(np.abs(estimate - target).mean()),
            baseline_mae_bps=float(np.abs(classifiers[j][3] - target).mean()),
            cost_aware_direct_mae_bps=float(
                np.abs(
                    economics_only[j].predict(inputs(market, external[valid])) - target
                ).mean()
            ),
            brier=float(np.mean((pr - positive) ** 2)),
            baseline_brier=float(np.mean((classifiers[j][2] - positive) ** 2)),
            log_loss=float(-np.mean(np.where(positive, np.log(pr), np.log1p(-pr)))),
            mean_expected_bps=float(estimate.mean()),
            mean_realized_bps=float(target.mean()),
            reliability=[
                {
                    "n": len(chunk),
                    "confidence": float(pr[chunk].mean()),
                    "frequency": float(positive[chunk].mean()),
                }
                for chunk in np.array_split(np.argsort(pr), min(5, len(pr)))
            ],
        )
    artifacts = {}
    if destination is not None:
        bundles = {
            "meta_oof.npz": {
                "available_at": market["available_at"][ix],
                "base_forecast_bps": pred,
                "fit_block": np.concatenate(
                    [
                        np.full(len(part[0]), k, dtype=np.int8)
                        for k, part in enumerate(parts)
                    ]
                ),
            },
            "meta_oof_labels.npz": {
                "available_at": market["available_at"][ix],
                "net_bps": y,
                "label_end": finished,
                "known": np.isfinite(y),
            },
            "meta_eval.npz": {
                "available_at": market["available_at"][external],
                "expected_net_bps": pred_net,
                "probability_positive_net": probability,
                "diagnostic_action": proposals,
            },
        }
        for name, arrays in bundles.items():
            buf = BytesIO()
            np.savez_compressed(buf, **arrays)
            raw = buf.getvalue()
            store.atomic(destination / name, raw)
            artifacts[name] = store.digest(raw)
    return {
        "version": VERSION,
        "features": list(FEATURES),
        "scope": "diagnostic_only",
        "status": "economic_candidate" if eligible else "rejected_on_inner",
        "oof": provenance,
        "artifacts": artifacts,
        "sides": stats,
        "portfolio": {
            "normal": evaluate(market, external, proposals, cfg, 1, tick, rule=rule),
            "stress": evaluate(market, external, proposals, cfg, 2, tick, rule=rule),
        },
        "base_positions_unchanged": True,
    }
