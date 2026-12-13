"""Receive-only Binance diff-depth stream reconciled against an HTTPS snapshot."""

import json
import time
from decimal import Decimal

from . import sources, store

SNAPSHOT = "https://data-api.binance.vision/api/v3/depth"
STREAM = "wss://data-stream.binance.vision/ws/"


class Gap(ValueError):
    pass


class Book:
    def __init__(self, snapshot):
        self.seq = int(snapshot["lastUpdateId"])
        self.bids = {Decimal(p): Decimal(q) for p, q in snapshot["bids"]}
        self.asks = {Decimal(p): Decimal(q) for p, q in snapshot["asks"]}

    def update(self, msg):
        if msg["u"] <= self.seq:
            return False
        if not msg["U"] <= self.seq + 1 <= msg["u"]:
            raise Gap("Разрыв sequence")
        for side, key in ((self.bids, "b"), (self.asks, "a")):
            for price, qty in msg[key]:
                p, q = Decimal(price), Decimal(qty)
                if q == 0:
                    side.pop(p, None)
                else:
                    side[p] = q
        self.seq = msg["u"]
        if not self.bids or not self.asks or max(self.bids) >= min(self.asks):
            raise Gap("Требуется новый snapshot")
        return True

    def summary(self):
        bid, ask = max(self.bids), min(self.asks)
        bv, av = self.bids[bid], self.asks[ask]
        return {
            "seq": self.seq,
            "bid": str(bid),
            "ask": str(ask),
            "top_imbalance": float((bv - av) / (bv + av)),
            "microprice": str((ask * bv + bid * av) / (av + bv)),
        }


def collect(job, cfg, log, boundary):
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect

    symbol = cfg["symbol"]
    deadline = time.monotonic() + cfg["seconds"]
    dest = store.RUNS / job
    dest.mkdir(parents=True, exist_ok=True)
    messages = reconnects = 0
    with (dest / "depth.jsonl").open("a", encoding="utf-8") as f:
        while time.monotonic() < deadline:
            boundary()
            try:
                with connect(
                    STREAM + symbol.lower() + "@depth@100ms",
                    open_timeout=6,
                    close_timeout=2,
                    max_size=1024**2,
                    max_queue=128,
                ) as ws:
                    # websockets queues deltas while obtaining the snapshot.
                    snap = json.loads(
                        sources.fetch(
                            SNAPSHOT + "?symbol=" + symbol + "&limit=1000",
                            lambda *_: None,
                            boundary,
                        )
                    )
                    book = Book(snap)
                    f.write(
                        json.dumps({"received": time.time(), "snapshot": snap}) + "\n"
                    )
                    while time.monotonic() < deadline:
                        boundary()
                        try:
                            msg = json.loads(ws.recv(timeout=3))
                        except TimeoutError:
                            raise Gap("Стакан устарел")
                        if msg.get("s") != symbol or msg.get("e") != "depthUpdate":
                            raise ValueError("Схема diff depth")
                        received = time.time()
                        if book.update(msg):
                            messages += 1
                            f.write(
                                json.dumps({"received": received, "delta": msg}) + "\n"
                            )
                            if messages == 1 or messages % 10 == 0:
                                log(
                                    "book",
                                    dict(
                                        **book.summary(),
                                        lag_s=received - msg["E"] / 1000,
                                        messages=messages,
                                        reconnects=reconnects,
                                    ),
                                )
                    f.flush()
            except (Gap, OSError, TimeoutError, ConnectionClosed) as exc:
                reconnects += 1
                log("reconnect", {"reason": str(exc), "count": reconnects})
                if reconnects >= 3:
                    raise
                time.sleep(min(2**reconnects, 4))
    if messages == 0:
        raise ValueError("Отсутствуют согласованные события стакана")
    return {"messages": messages, "reconnects": reconnects, "stream": symbol}
