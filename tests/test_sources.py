import hashlib
import io
import zipfile

import pytest

from hall import data, sources


def test_archive_schema_and_checksum(monkeypatch, tmp_path):
    t = 1704067200000
    row = [t, "10", "12", "9", "11", "3", t + 59999, "33", "2", "1", "11", "0"]
    assert b"1704067200" in sources.normalize_klines([row], 60)
    with pytest.raises(ValueError):
        sources.normalize_klines([[*row[:6], t, *row[7:]]], 60)

    def zipped(name):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            z.writestr(name, ",".join(map(str, row)))
        return out.getvalue()

    raw = zipped("../test")
    monkeypatch.setattr(
        sources,
        "fetch",
        lambda url, *_: (
            hashlib.sha256(raw).hexdigest().encode()
            if url.endswith("CHECKSUM")
            else raw
        ),
    )
    with pytest.raises(ValueError, match="Неожиданный"):
        sources.archive_day({}, lambda *_: None, lambda: None)
    monkeypatch.setattr(
        sources, "fetch", lambda url, *_: b"0" * 64 if url.endswith("CHECKSUM") else raw
    )
    with pytest.raises(ValueError, match="сумма"):
        sources.archive_day({}, lambda *_: None, lambda: None)


def test_coarse_candles_omit_gaps():
    vals = {
        "time": [0, 60, 180, 240, 300],
        "open": [1] * 5,
        "high": [1] * 5,
        "low": [1] * 5,
        "close": [1] * 5,
        "volume": [1] * 5,
    }
    assert list(data.aggregate(vals, 60, 300)) == []
