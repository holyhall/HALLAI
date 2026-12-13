from decimal import Decimal

import pytest
from pydantic import ValidationError

from hall.config import Scenario
from hall.sim import Ledger


def test_native_cost_and_borrowing():
    c = Scenario(
        run="a",
        gas_ton=0.2,
        ton_quote_rate=3,
        gas_quote=15,
        fee_bps=1,
        borrow_bps_day=2,
    )
    s = Ledger(c, 60)
    assert s.expense(Decimal(1000)) == Decimal(".7")
    with pytest.raises(ValidationError):
        Scenario(run="a", gas_ton=1)
    s.quote(0, 100, 100, 100)
    s.signal(0, 2, decision=2.1, observed=1.5)
    for t in (60, 120, 180, 240, 300):
        s.quote(t, 100, 100, 100)
    v = s.ledger[0]
    assert v["observed"] < v["decision"] < v["due"] <= v["fill"]
    assert Decimal(v["borrow"]) > 0
    assert abs(
        Decimal(v["gross"])
        - Decimal(v["fees"])
        - Decimal(v["borrow"])
        - Decimal(v["net"])
    ) <= Decimal(".00000002")
