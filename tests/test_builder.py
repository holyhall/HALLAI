import pytest

from hall import builder, data, store
from hall.book import Book, Gap


def test_trades_and_merge(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DATA", tmp_path)
    csv = b"time,trade_id,price,quantity\n1704067200999,2,12,2\n1704067200000001,1,10,1\n1704067200999,2,12,2\n1704067205000,3,14,1\n"
    m = builder.import_trades(csv, "TEST", 5, {}, "csv")
    b = data.bars(m["id"])
    assert (
        b["open"] == ["10", "14"]
        and b["close"] == ["12", "14"]
        and b["volume"] == ["3", "1"]
    )
    a = data.ingest(data.synthetic(), source="fixture", symbol="TEST", step=60)
    c = builder.combine([a["id"]], 300)
    assert c["rows"] == 360 and c["origin"].endswith(a["id"])
    with pytest.raises(ValueError):
        builder.combine([m["id"], a["id"]], 300)


def test_book_gap_and_deletion():
    b = Book(
        {"lastUpdateId": 10, "bids": [["10", "2"], ["9", "4"]], "asks": [["11", "3"]]}
    )
    assert b.update({"U": 9, "u": 11, "b": [["10", "0"]], "a": []})
    assert b.summary()["bid"] == "9"
    assert not b.update({"U": 9, "u": 11})
    with pytest.raises(Gap):
        b.update({"U": 13, "u": 16})
