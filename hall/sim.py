"""Deterministic single-position linear PAPER account in quote currency."""

import csv
import io
import time
from collections import Counter
from decimal import ROUND_HALF_EVEN
from decimal import Decimal as D

import numpy as np

from . import data, store
from .config import Scenario
from .decision import Action, Rule

UNIT = D(".00000001")
BP = D(10000)


def dec(v):
    return D(str(v))


def money(v):
    return v.quantize(UNIT, rounding=ROUND_HALF_EVEN)


def render(v):
    return format(money(v), "f")


class Ledger:
    def __init__(self, c, step, settlement=None, rule=None):
        self.settlement = settlement
        self.c = c
        self.step = step
        self.balance = money(dec(c.balance))
        self.initial = self.balance
        self.last_equity = self.balance
        self.peak = self.balance
        self.dd = D(0)
        self.pending = None
        self.position = None
        self.ledger = []
        self.decisions = []
        self.curve = []
        self.last = None
        self.interrupted = False
        self.rule = rule or Rule(c.threshold_bps, c.threshold_bps)
        self.last_close = None
        self.risk_locked = False
        self.holds = 0
        self.engine_blocks = Counter()

    def reject(self, t, reason):
        self.decisions.append({"time": t, "reason": reason})

    def spread_price(self, p, sign):
        return p * (
            1 + sign * (dec(self.c.spread_bps) / 2 + dec(self.c.slippage_bps)) / BP
        )

    def expense(self, notional):
        network = (
            dec(self.c.gas_quote)
            if self.c.gas_ton is None
            else dec(self.c.gas_ton) * dec(self.c.ton_quote_rate)
        )
        return abs(notional) * dec(self.c.fee_bps) / BP + network

    def signal(
        self, t, pred, decision=None, observed=None, *, volatility=0, probability=None
    ):
        if self.interrupted or self.pending or self.position or self.risk_locked:
            blocker = (
                "interrupted"
                if self.interrupted
                else "risk_locked"
                if self.risk_locked
                else "pending"
                if self.pending
                else "position"
            )
            self.engine_blocks[blocker] += 1
            self.holds += 1
            return
        action = self.rule.decide(pred, volatility, probability)
        if action == Action.HOLD:
            self.reject(t, "Ниже порога")
            self.holds += 1
            return
        if self.last_close is not None and t - self.last_close < self.rule.cooldown_s:
            self.reject(t, "Интервал после закрытия")
            self.holds += 1
            return
        observed = t if observed is None else observed
        decision = (
            observed + self.c.inference_ms / 1000 if decision is None else decision
        )
        if decision + self.c.delay_s >= t + self.c.horizon:
            self.reject(t, "Задержка достигает горизонта")
            return
        self.pending = {
            "origin": t,
            "observed": observed,
            "decision": decision,
            "submit": decision,
            "due": decision + self.c.delay_s,
            "end": t + self.c.horizon,
            "sign": int(action),
            "prediction": float(pred),
        }

    def mark(self, t, value):
        self.last_equity = money(value)
        self.peak = max(value, self.peak)
        self.dd = max(self.dd, (self.peak - value) / self.peak)
        self.curve.append({"time": t, "value": float(money(value))})

    def quote(self, t, price, hi, lo):
        if self.interrupted:
            return
        price, hi, lo = map(dec, (price, hi, lo))
        if self.last is not None and t - self.last != self.step:
            if self.pending:
                self.reject(t, "Разрыв до исполнения")
            self.pending = None
            if self.position:
                self.interrupted = True
                self.reject(t, "Разрыв при открытой позиции · исход неизвестен")
                return
        self.last = t
        if self.position:
            p = self.position
            sign = p["sign"]
            exit_price = self.spread_price(price, -sign)
            # Worst intrabar loss crossing collateral is an illustrative stress bound.
            adverse = self.spread_price(lo if sign == 1 else hi, -sign)
            ambiguous = sign * p["quantity"] * (adverse - p["entry"]) <= -dec(
                self.c.collateral
            )
            if ambiguous:
                exit_price = adverse
            gross = sign * p["quantity"] * (exit_price - p["entry"])
            funding = (
                p["notional"]
                * sign
                * dec(self.c.funding_bps_day)
                / BP
                * dec(t - p["fill"])
                / 86400
            )
            if self.settlement is not None:
                funding = self.settlement(p, t)
            expense = self.expense(p["quantity"] * exit_price)
            borrow = (
                p["notional"]
                * dec(self.c.borrow_bps_day)
                / BP
                * dec(t - p["fill"])
                / 86400
            )
            value = self.balance + gross - funding - borrow - expense
            risk = (
                self.c.max_loss is not None
                and self.initial - value >= dec(self.c.max_loss)
                or self.c.max_drawdown is not None
                and self.peak - value >= self.peak * dec(self.c.max_drawdown)
            )
            if t >= p["end"] or ambiguous or risk:
                self.balance = money(value)
                self.risk_locked |= risk
                self.last_close = t
                self.ledger.append(
                    {
                        "origin": p["origin"],
                        "observed": p["observed"],
                        "decision": p["decision"],
                        "submit": p["submit"],
                        "due": p["due"],
                        "borrow": render(borrow),
                        "fill": p["fill"],
                        "close": t,
                        "side": "LONG" if sign == 1 else "SHORT",
                        "entry": str(p["entry"]),
                        "exit": str(exit_price),
                        "quantity": str(p["quantity"]),
                        "prediction": p["prediction"],
                        "notional": render(p["notional"]),
                        "gross": render(gross),
                        "fees": render(p["open_cost"] + expense),
                        "funding": render(funding),
                        "net": render(self.balance - p["before"]),
                        "balance": render(self.balance),
                        "held_seconds": t - p["fill"],
                        "close_notional": render(p["quantity"] * exit_price),
                        "reason": "Стресс-граница внутри свечи"
                        if ambiguous
                        else "Лимит риска"
                        if risk
                        else "Горизонт",
                    }
                )
                self.position = None
            self.mark(t, value)
            return
        if self.pending and t >= self.pending["due"]:
            p = self.pending
            self.pending = None
            notional = dec(self.c.collateral) * dec(self.c.leverage)
            opening = self.expense(notional)
            if t >= p["end"]:
                self.reject(t, "Поздняя котировка")
            elif self.c.max_exposure is not None and notional > dec(
                self.c.max_exposure
            ):
                self.reject(t, "Лимит экспозиции")
            elif self.balance < dec(self.c.collateral) + opening:
                self.reject(t, "Недостаточно виртуального остатка")
            else:
                entry = self.spread_price(price, p["sign"])
                self.position = dict(
                    p,
                    fill=t,
                    entry=entry,
                    quantity=notional / entry,
                    open_cost=opening,
                    before=self.balance,
                    notional=notional,
                )
                self.balance -= opening
        self.mark(t, self.balance)

    def result(self):
        net = np.array([float(x["net"]) for x in self.ledger])
        losses = -net[net < 0].sum()
        return {
            "closed": len(net),
            "closed_pnl": render(sum((dec(x["net"]) for x in self.ledger), D(0))),
            "balance": render(self.balance),
            "closed_fees": render(sum((dec(x["fees"]) for x in self.ledger), D(0))),
            "max_drawdown": float(self.dd),
            "rejects": len(self.decisions),
            "holds": self.holds,
            "engine_blocks": dict(self.engine_blocks),
            "reject_reasons": dict(Counter(item["reason"] for item in self.decisions)),
            "closed_by_side": dict(Counter(item["side"] for item in self.ledger)),
            "risk_locked": self.risk_locked,
            "open_position": self.position is not None,
            "interrupted": self.interrupted,
            "profit_factor": float(net[net > 0].sum() / losses) if losses > 0 else None,
            "tail_5pct": float(np.quantile(net, 0.05)) if len(net) else None,
            "gross": render(sum((dec(x["gross"]) for x in self.ledger), D(0))),
            "funding": render(sum((dec(x["funding"]) for x in self.ledger), D(0))),
            "turnover": render(
                sum(
                    (
                        dec(x["notional"]) + dec(x["close_notional"])
                        for x in self.ledger
                    ),
                    D(0),
                )
            ),
            "locked_collateral": render(
                dec(self.c.collateral) if self.position else D(0)
            ),
            "available_balance": render(
                self.balance - (dec(self.c.collateral) if self.position else D(0))
            ),
            "marked_equity": render(self.last_equity),
            "exposure": (
                sum(x["held_seconds"] for x in self.ledger)
                + (self.last - self.position["fill"] if self.position else 0)
            )
            / max(
                1, (self.curve[-1]["time"] - self.curve[0]["time"]) if self.curve else 1
            ),
            "stress_exits": sum(x["reason"].startswith("Стресс") for x in self.ledger),
            "mean_net": float(net.mean()) if len(net) else None,
            "median_net": float(np.median(net)) if len(net) else None,
            "hit_rate": float((net > 0).mean()) if len(net) else None,
            "no_position_pnl": "0.00000000",
        }


def export_result(dest, engine, c, kind, job, card):
    with io.StringIO(newline="") as out:
        cols = (
            list(engine.ledger[0])
            if engine.ledger
            else [
                "origin",
                "fill",
                "close",
                "side",
                "gross",
                "fees",
                "funding",
                "net",
                "balance",
            ]
        )
        w = csv.DictWriter(out, fieldnames=cols)
        w.writeheader()
        w.writerows(engine.ledger)
        store.atomic(dest / "ledger.csv", out.getvalue().encode("utf-8-sig"))
    report = {
        "id": job,
        "kind": kind,
        "created": time.time(),
        "config": c.model_dump(),
        "dataset": card["dataset"],
        "metrics": engine.result(),
        "assumptions": "Сценарные расходы в валюте котировки. Модель линейного контракта; reference close, половина спреда с каждой стороны. Исторический oracle и maintenance Storm неизвестны.",
        "mode": "PAPER",
        "scenario_version": 2,
        "ledger": engine.ledger,
        "decisions": engine.decisions,
        "equity": engine.curve,
        "account_snapshot": {
            "balance": render(engine.balance),
            "pending": engine.pending,
            "position": {
                k: str(v) if isinstance(v, D) else v
                for k, v in (engine.position or {}).items()
            },
        },
    }
    store.save(dest / "report.json", report)
    return report["metrics"]


def replay(job, cfg, log, boundary, kind):
    c = Scenario.model_validate(
        {k: v for k, v in cfg.items() if k not in ("speed", "live_seconds")}
    )
    run = store.RUNS / store.safe_id(c.run)
    card = store.read(run / "report.json")
    if card.get("kind") != "train" or c.horizon not in card["config"]["horizons"]:
        raise ValueError("Горизонт отсутствует в модели")
    if cfg.get("live_seconds"):
        from .live import live_paper

        return live_paper(job, c, card, cfg["live_seconds"], log, boundary)
    m = card["dataset"]
    b = data.bars(m["id"])
    by_index = {
        v["index"]: v["prediction"]
        for v in store.read(run / "forecast.json")
        if v["horizon"] == c.horizon
    }
    engine = Ledger(c, m["step"])
    start = min(by_index)
    stop = max(by_index) + c.horizon // m["step"] + 1
    dest = store.RUNS / job
    dest.mkdir(parents=True, exist_ok=True)
    cursor_file = dest / "cursor.json"
    previous = store.read(cursor_file)["i"] if cursor_file.exists() else start - 1
    for i in range(start, stop):
        t = b["available_at"][i]
        engine.quote(t, b["close"][i], b["high"][i], b["low"][i])
        if i in by_index:
            engine.signal(t, by_index[i])
        if engine.interrupted:
            break
        if i <= previous:
            continue
        if (i - start) % 32 == 0 or kind == "paper":
            store.save(
                cursor_file,
                {
                    "i": i,
                    "t": t,
                    "closed": len(engine.ledger),
                    "balance": render(engine.balance),
                },
            )
            log(
                "replay",
                {
                    "at": t,
                    "progress": (i - start + 1) / (stop - start),
                    "closed": len(engine.ledger),
                    "balance": render(engine.balance),
                },
            )
            boundary()
        if kind == "paper" and i < stop - 1:
            until = time.monotonic() + m["step"] / cfg.get("speed", 600)
            while time.monotonic() < until:
                boundary()
                time.sleep(min(0.2, max(0, until - time.monotonic())))
    result = export_result(dest, engine, c, kind, job, card)
    if engine.interrupted:
        raise ValueError(
            "Replay остановлен на разрыве при открытой позиции; сохранён отчёт"
        )
    return {"run": job, **result}
