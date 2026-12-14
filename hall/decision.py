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
    rules = grid(cost, cfg["threshold_bps"], bias, probability is not None)
    if not cfg.get("auto_thresholds", True):
        threshold = cfg["threshold_bps"]
        rules = [rules[0], Rule(threshold, threshold, cost_bps=cost, bias_bps=bias)]
    for rule in rules:
        base = replay(
            ix[start:],
            pred[start:],
            None if probability is None else probability[start:],
            rule,
            1,
        )
        stress = None
        if (
            base["net"] is not None
            and base["net"] > 0
            and base["trades"] >= cfg.get("min_trades", 10)
            and base["drawdown"] <= (cfg.get("max_drawdown") or 0.1)
        ):
            stress = replay(
                ix[start:],
                pred[start:],
                None if probability is None else probability[start:],
                rule,
                2,
            )
        candidates.append((rule, base, stress))
    qualifying = [
        (rule, base, stress)
        for rule, base, stress in candidates
        if stress is not None
        and (stress["net"] or 0) > 0
        and stress["trades"] >= cfg.get("min_trades", 10)
        and stress["drawdown"] <= (cfg.get("max_drawdown") or 0.1)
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
            }
            for rule, metrics, stress in candidates
        ],
        "calibration_rows": len(ix) - start,
    }


def net_interval(trades, start, end):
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
    return np.quantile(totals[draws].sum(axis=1), [0.025, 0.975]).tolist()
