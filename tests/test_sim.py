from hall import sim
from hall.config import Scenario


def ledger(**kw):
    d = {
        "run": "test",
        "horizon": 300,
        "delay_s": 10,
        "fee_bps": 0,
        "spread_bps": 0,
        "gas_quote": 0,
    }
    return sim.Ledger(Scenario(**dict(d, **kw)), 60)


def replay(sign=1, change=0, **kw):
    e = ledger(**kw)
    e.quote(0, 100, 100, 100)
    e.signal(0, sign * 10)
    for t in (60, 120, 180, 240, 300):
        p = 100 if t < 300 else 100 + change
        e.quote(t, p, p, p)
    return e


def test_costs_and_timing():
    e = replay(fee_bps=5, gas_quote=0.1)
    assert e.ledger[0]["fill"] == 60
    assert e.ledger[0]["fees"] == "0.30000000"
    assert e.result()["closed_pnl"] == "-0.30000000"
    assert e.balance == sim.dec("9999.7")
    assert replay(1, 1).balance == replay(-1, -1).balance
    assert (
        replay(1, funding_bps_day=8).balance
        < 10000
        < replay(-1, funding_bps_day=8).balance
    )
    assert replay(spread_bps=10).balance < 10000
    assert replay().ledger == replay().ledger


def test_gap_and_ambiguous():
    e = ledger(leverage=10)
    e.quote(0, 100, 100, 100)
    e.signal(0, 2)
    e.quote(60, 100, 100, 100)
    e.quote(120, 105, 110, 80)
    assert e.ledger[0]["net"] == "-200.00000000"
    e = ledger()
    e.quote(0, 100, 100, 100)
    e.signal(0, 2)
    e.quote(120, 100, 100, 100)
    assert not e.position and e.decisions
    e = ledger()
    e.quote(0, 100, 100, 100)
    e.signal(0, 2)
    e.quote(60, 100, 100, 100)
    e.quote(180, 100, 100, 100)
    assert e.interrupted and not e.ledger
