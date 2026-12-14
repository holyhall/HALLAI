"""Причинные диагностические политики и отдельные метки виртуальных сделок."""

from datetime import UTC, datetime

import numpy as np

from .decision import Rule

VERSION = "shadow-paper/1"


class Funding:
    def __init__(self, market):
        self.months = market["funded_months"]
        self.coverage = {}
        self.times = market["funding"]["available_at"]
        mark = market["mark"]
        closed = mark["time"] + 60
        pos = np.searchsorted(closed, self.times, side="right") - 1
        amounts = np.full(len(pos), np.nan)
        valid = pos >= 0
        valid[valid] &= self.times[valid] - closed[pos[valid]] <= 60
        amounts[valid] = mark["close"][pos[valid]] * market["funding"]["rate"][valid]
        self.cumulative = np.r_[0, np.cumsum(np.nan_to_num(amounts))]
        self.unknown = np.r_[0, np.cumsum(~np.isfinite(amounts))]

    def covered(self, day):
        if day not in self.coverage:
            self.coverage[day] = (
                datetime.fromtimestamp(int(day) * 86400, UTC).strftime("%Y-%m")
                in self.months
            )
        return self.coverage[day]

    def between(self, fill, close):
        left = np.searchsorted(self.times, fill, side="right")
        right = np.searchsorted(self.times, close, side="right")
        return self.cumulative[right] - self.cumulative[left], self.unknown[
            right
        ] == self.unknown[left]


def opportunities(market, ix, cfg, multiplier=1, funding=None):
    """Изолированные сделки. Порядок сторон LONG, SHORT, пересечения допустимы."""
    ix = np.asarray(ix, dtype=np.int64)
    t = market["time"]
    horizon = cfg["horizon"]
    fill = ix + 1 + (cfg["delay_s"] + 59) // 60
    end = ix + 1 + horizon // 60
    net = np.full((len(ix), 2), np.nan)
    finished = np.zeros_like(net, dtype=np.int64)
    limit = min(market["split"], len(t))
    valid = (ix >= 0) & (fill < end) & (end < limit)
    nominal = cfg.get("position_size", 100)
    balance = cfg.get("virtual_balance", 10000)
    fee = multiplier * cfg["fee_bps"] / 10000
    half = multiplier * (cfg["spread_bps"] / 2 + cfg.get("slippage_bps", 0)) / 10000
    if (
        nominal + nominal * fee > balance
        or nominal > (cfg.get("max_exposure") or float("inf"))
        or not valid.any()
    ):
        return net, finished
    positions = np.flatnonzero(valid)
    # Исторический funding остаётся одинаковым при изменении комиссии.
    funding = funding or Funding(market)
    opens = market["open"]
    for start in range(0, len(positions), 2048):
        k = positions[start : start + 2048]
        f, z = fill[k], end[k]
        ftime = t[f]
        path = f[:, None] + np.arange(1, z[0] - f[0] + 1)
        current = t[path]
        uninterrupted = np.logical_and.accumulate(
            current - ftime[:, None] == 60 * np.arange(1, path.shape[1] + 1), axis=1
        )
        if cfg.get("funding_bps_day") is None:
            payments, known = funding.between(ftime[:, None], current)
            days, inverse = np.unique(
                np.r_[ftime, current.ravel()] // 86400, return_inverse=True
            )
            coverage = np.array([funding.covered(day) for day in days])[inverse]
            known &= coverage[: len(k), None] & coverage[len(k) :].reshape(
                current.shape
            )
        else:
            payments = (
                nominal
                * cfg["funding_bps_day"]
                / 10000
                * (current - ftime[:, None])
                / 86400
            )
            known = np.ones_like(uninterrupted)
        for col, sign in enumerate((1, -1)):
            entry = opens[f] * (1 + sign * half)
            qty = (nominal / entry)[:, None]
            price = opens[path] * (1 - sign * half)
            adverse = market["low" if sign == 1 else "high"][path - 1] * (
                1 - sign * half
            )
            ambiguous = sign * qty * (adverse - entry[:, None]) <= -nominal
            price = np.where(ambiguous, adverse, price)
            carry = sign * payments * (qty if cfg.get("funding_bps_day") is None else 1)
            pnl = (
                sign * qty * (price - entry[:, None])
                - carry
                - fee * (nominal + qty * price)
            )
            equity = balance + pnl
            peak = np.maximum.accumulate(
                np.column_stack((np.full(len(k), balance), equity)), axis=1
            )[:, :-1]
            exit_now = (
                ambiguous
                | ~uninterrupted
                | (pnl <= -(cfg.get("max_loss") or float("inf")))
                | (peak - equity >= peak * (cfg.get("max_drawdown") or float("inf")))
            )
            exit_now[:, -1] = True
            order = np.arange(len(k))
            end_col = exit_now.argmax(axis=1)
            observed = (
                uninterrupted[order, end_col]
                & np.logical_and.accumulate(known, axis=1)[order, end_col]
            )
            net[k[observed], col] = np.round(pnl[order[observed], end_col[observed]], 8)
            finished[k[observed], col] = current[order[observed], end_col[observed]]
    # Разрыв от сигнала до входа делает заявку неисполненной.
    good = t[fill[valid]] - t[ix[valid] + 1] == (fill[valid] - ix[valid] - 1) * 60
    net[positions[~good]] = np.nan
    finished[positions[~good]] = 0
    return net, finished


def accumulated(times, scores, tau=300, clip=30):
    value = weight = 0.0
    out = np.zeros(len(scores))
    previous = None
    for i, (timestamp, score) in enumerate(zip(times, scores, strict=True)):
        dt = timestamp - previous if previous is not None else 0
        decay = float(np.exp(-dt / tau)) if 0 < dt <= 60 else 0
        value = decay * value + float(np.clip(score, -clip, clip))
        weight = decay * weight + 1
        out[i] = value / weight
        previous = timestamp
    return out


def diagnostics(market, inner_ix, inner_pred, ix, pred, cfg, tick):
    """Заранее фиксированные портфельные контроли и непортфельные возможности."""
    from .campaign_trials import evaluate

    cap = cfg.get("shadow_windows", 1024)
    ix, pred = ix[-cap:], pred[-cap:]
    point = np.sign(pred)
    cutoff = 2 * cfg["fee_bps"] + cfg["spread_bps"] + 2 * cfg.get("slippage_bps", 0)
    momentum = np.sign(market["close"][ix] - market["close"][ix - 5])
    rng = np.random.default_rng(712)
    policies = {
        "hold": (np.zeros(len(ix)), None),
        "point": (point, 0),
        "threshold-1": (np.where(np.abs(pred) > 1, point, 0), 1),
        "cost-cover": (np.where(np.abs(pred) > cutoff, point, 0), cutoff),
        "double-cost": (np.where(np.abs(pred) > 2 * cutoff, point, 0), 2 * cutoff),
        "momentum-5": (momentum, None),
        "mean-reversion-5": (-momentum, None),
        "random-712": (
            np.where(np.arange(len(ix)) % 10 == 0, rng.choice([-1, 1], len(ix)), 0),
            None,
        ),
    }
    calibration = np.abs(inner_pred)
    for pct in (50, 20, 10, 5, 1):
        cut = float(np.quantile(calibration, 1 - pct / 100))
        policies[f"top-{pct}"] = (np.where(np.abs(pred) > cut, point, 0), cut)
    if cfg.get("accumulator"):
        inner = accumulated(market["available_at"][inner_ix], inner_pred)
        score = accumulated(market["available_at"][ix], pred)
        cut = float(np.quantile(np.abs(inner), 0.90))
        policies["accumulator-top-10"] = (
            np.where(np.abs(score) > cut, np.sign(score), 0),
            cut,
        )
    portfolios = []
    for name, (proposal, cut) in policies.items():
        rule = Rule(0, 0, active=bool(proposal.any()))
        normal = evaluate(market, ix, proposal, cfg, 1, tick, rule=rule)
        stress = evaluate(market, ix, proposal, cfg, 2, tick, rule=rule)
        for result in (normal, stress):
            curve = result["curve"]
            result["curve"] = curve[::8] + curve[-1:] if len(curve) > 8 else curve
        portfolios.append(
            {
                "strategy": name,
                "threshold_bps": cut,
                "status": "diagnostic_only",
                "signaled_long": int((proposal > 0).sum()),
                "signaled_short": int((proposal < 0).sum()),
                "normal": normal,
                "stress": stress,
            }
        )
    funding = Funding(market)
    opportunities_net, _ = opportunities(market, ix, cfg, funding=funding)
    stress_net, _ = opportunities(market, ix, cfg, 2, funding=funding)
    sides = []
    for j, name in enumerate(("LONG", "SHORT")):
        side = opportunities_net[:, j]
        known = np.isfinite(side)
        sides.append(
            {
                "side": name,
                "known": int(known.sum()),
                "missing": int((~known).sum()),
                "positive": int((side > 0).sum()),
                "negative": int((side < 0).sum()),
                "mean_net": float(side[known].mean()) if known.any() else None,
                "stress_positive": int((stress_net[:, j] > 0).sum()),
            }
        )
    alternative = np.where(point > 0, opportunities_net[:, 0], opportunities_net[:, 1])
    known = np.isfinite(alternative) & (point != 0)
    return {
        "version": VERSION,
        "scope": "diagnostic_only",
        "rows": len(ix),
        "start": int(market["available_at"][ix[0]]),
        "end": int(market["available_at"][ix[-1]]),
        "portfolios": portfolios,
        "opportunities": sides,
        "hold_vs_point": {
            "known": int(known.sum()),
            "avoided_losses": int((known & (alternative < 0)).sum()),
            "missed_gains": int((known & (alternative > 0)).sum()),
            "mean_regret_usdt": float(alternative[known].mean())
            if known.any()
            else None,
        },
    }
