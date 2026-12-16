"""Правила PAPER-входа, калибруемые до внешней оценки."""

from dataclasses import asdict, dataclass
from enum import IntEnum
from math import isfinite

import numpy as np


class Action(IntEnum):
    SHORT = -1
    HOLD = 0
    LONG = 1


@dataclass(frozen=True)
class Rule:
    long_bps: float
    short_bps: float
    volatility_multiple: float = 0
    confidence: float = 0
    cooldown_s: int = 0
    cost_bps: float = 0
    bias_bps: float = 0
    active: bool = True

    def decide(self, forecast, volatility=0, probability=None):
        if not self.active or not isfinite(forecast) or not isfinite(volatility):
            return Action.HOLD
        direction = Action.LONG if forecast > 0 else Action.SHORT
        threshold = self.long_bps if direction == Action.LONG else self.short_bps
        expected_net = direction * (forecast + self.bias_bps) - self.cost_bps
        if (
            abs(forecast) <= max(threshold, self.volatility_multiple * volatility)
            or expected_net <= 0
            or (
                self.confidence
                and (probability is None or not self.confidence <= probability <= 1)
            )
        ):
            return Action.HOLD
        return direction


def entry_funnel(pred, volatility, probability, rule):
    side = np.sign(pred)
    threshold = np.where(side > 0, rule.long_bps, rule.short_bps)
    failed = {
        "policy_hold": np.full(len(pred), not rule.active),
        "amplitude": np.abs(pred) <= threshold,
        "volatility": (np.abs(pred) <= rule.volatility_multiple * volatility)
        & (rule.volatility_multiple > 0),
        "cost": side * (pred + rule.bias_bps) <= rule.cost_bps,
        "confidence": np.zeros(len(pred), dtype=bool)
        if not rule.confidence
        else np.ones(len(pred), dtype=bool)
        if probability is None
        else (probability < rule.confidence) | (probability > 1),
    }
    keep = np.ones(len(pred), dtype=bool)
    first = {}
    for name, rejected in failed.items():
        first[name] = int((keep & rejected).sum())
        keep &= ~rejected
    return {
        "opportunities": len(pred),
        "first_failure": first,
        "all_failures": {k: int(v.sum()) for k, v in failed.items()},
        "eligible_long": int((keep & (side > 0)).sum()),
        "eligible_short": int((keep & (side < 0)).sum()),
    }


def grid(cost, minimum, residual_mean, probabilities):
    """Заранее заданная небольшая сетка в bps и секундах."""
    edge = max(minimum, cost)

    def rule(long, short, vol=0, confidence=0, cooldown=0):
        return Rule(long, short, vol, confidence, cooldown, cost, residual_mean)

    return [
        Rule(0, 0, active=False),
        rule(edge, edge),
        rule(edge + 4, edge + 4),
        rule(edge + 10, edge + 10),
        rule(edge, edge + 6),
        rule(edge + 6, edge),
        rule(edge, edge, vol=1.5, cooldown=300),
        rule(edge, edge, confidence=0.60, cooldown=300)
        if probabilities
        else rule(edge + 16, edge + 16, cooldown=300),
    ]


def choose(ix, pred, actual, probability, cfg, evaluation, replay):
    """Выбор по раннему массиву. Внешний индекс служит только для проверки границы."""
    horizon = cfg.get("horizon", 300)
    embargo = (horizon + 59) // 60 + 2
    if len(ix) < 32 or ix[-1] + embargo >= evaluation[0]:
        raise ValueError("Калибровка должна завершиться до внешнего блока")
    # Поправка среднего остатка оценивается на первой четверти.
    # Сетка проверяется на оставшихся наблюдениях после разрыва.
    cut = len(ix) // 4
    start = int(np.searchsorted(ix, ix[cut - 1] + embargo, side="right"))
    bias = float(np.mean(actual[:cut] - pred[:cut]))
    cost = 2 * cfg["fee_bps"] + cfg["spread_bps"] + 2 * cfg.get("slippage_bps", 0)
    candidates = []
    strict_risk = cfg.get("research_mode") in ("intelligence", "ensemble")
    parts = [slice(start, None)]
    if strict_risk:
        middle = (start + len(ix)) // 2
        later = int(np.searchsorted(ix, ix[middle - 1] + embargo, side="right"))
        if middle - start >= 16 and len(ix) - later >= 16:
            parts = [slice(start, middle), slice(later, None)]

    def measure(rule, multiple):
        blocks = [
            replay(
                ix[p],
                pred[p],
                None if probability is None else probability[p],
                rule,
                multiple,
            )
            for p in parts
        ]
        if len(blocks) == 1:
            return blocks[0]
        valid = all(b["net"] is not None for b in blocks)
        return {
            "net": sum(b["net"] for b in blocks) if valid else None,
            "trades": sum(b["trades"] for b in blocks),
            "drawdown": max(b["drawdown"] for b in blocks) if valid else None,
            "turnover": sum(b["turnover"] for b in blocks),
            "risk_locked": any(b["risk_locked"] for b in blocks),
            "net_ci": None,
            "block_net": [b["net"] for b in blocks],
            "blocks": [
                {
                    k: b[k]
                    for k in (
                        "trades",
                        "net",
                        "drawdown",
                        "entry_funnel",
                        "engine_blocks",
                    )
                    if k in b
                }
                for b in blocks
            ],
        }

    def acceptable(metrics):
        return (
            (metrics["net"] or 0) > 0
            and metrics["trades"] >= cfg.get("min_trades", 10)
            and metrics["drawdown"] <= (cfg.get("max_drawdown") or 0.1)
            and not (strict_risk and metrics.get("risk_locked"))
            and all((v or 0) > 0 for v in metrics.get("block_net", []))
        )

    rules = grid(cost, cfg["threshold_bps"], bias, probability is not None)
    if not cfg.get("auto_thresholds", True):
        threshold = cfg["threshold_bps"]
        rules = [rules[0], Rule(threshold, threshold, cost_bps=cost, bias_bps=bias)]
    for rule in rules:
        base = measure(rule, 1)
        stress = measure(rule, 2) if acceptable(base) else None
        candidates.append((rule, base, stress))
    qualifying = [
        (rule, base, stress)
        for rule, base, stress in candidates
        if stress is not None and acceptable(stress)
    ]
    selected = max(
        qualifying,
        key=lambda item: (
            (item[2].get("net_ci") or [0])[0],
            item[2]["net"],
            -item[1]["turnover"],
        ),
        default=candidates[0],
    )
    return selected[0], {
        "rule": asdict(selected[0]),
        "grid": [
            {
                "rule": asdict(rule),
                **{k: v for k, v in metrics.items() if k != "curve"},
                "stress_net": None if stress is None else stress["net"],
                **(
                    {
                        "stress": None
                        if stress is None
                        else {
                            k: stress[k]
                            for k in (
                                "trades",
                                "net",
                                "drawdown",
                                "risk_locked",
                                "net_ci",
                            )
                        }
                    }
                    if strict_risk
                    else {}
                ),
            }
            for rule, metrics, stress in candidates
        ],
        "calibration_rows": sum(len(ix[p]) for p in parts),
        **(
            {
                "policy_blocks": [
                    {
                        "first_index": int(ix[p][0]),
                        "last_index": int(ix[p][-1]),
                        "rows": len(ix[p]),
                    }
                    for p in parts
                ],
                "sample_status": "multiple_blocks"
                if len(parts) > 1
                else "insufficient_evidence",
            }
            if strict_risk
            else {}
        ),
    }


def net_interval(trades, start, end, lower_alpha=None):
    """95% bootstrap по фиксированным 120-минутным блокам, включая пустые."""
    width = 7200
    blocks = (end - start) // width
    if blocks < 10 or len(trades) < 10:
        return None
    totals = np.zeros(blocks)
    for trade in trades:
        # Последний неполный блок исключён из интервала.
        i = (trade["close"] - start) // width
        if 0 <= i < blocks:
            totals[i] += float(trade["net"])
    draws = np.random.default_rng(812).integers(blocks, size=(400, blocks))
    percentiles = [0.025, 0.975] if lower_alpha is None else [0.025, 0.975, lower_alpha]
    return np.quantile(totals[draws].sum(axis=1), percentiles).tolist()
