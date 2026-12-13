"""Bounded dataset assembly and exact UTC trade-to-OHLCV aggregation."""

import csv
from datetime import datetime
from decimal import Decimal
import io
import json
import pyarrow.parquet as pq
from . import data


def combine(ids, target, start=None, end=None):
    ids = sorted(set(ids))
    if not ids:
        raise ValueError("Выберите снимки")
    manifests = [data.manifest(i) for i in ids]
    m = manifests[0]
    if m["source"] == "collector":
        raise ValueError(
            "Нерегулярные arrival timestamps требуют отдельного as-of выравнивания"
        )
    if any(
        (v["source"], v["symbol"], v["step"]) != (m["source"], m["symbol"], m["step"])
        for v in manifests
    ):
        raise ValueError("Совместимы только одинаковый источник, инструмент и интервал")
    if target < m["step"] or target % m["step"]:
        raise ValueError("Неверный интервал агрегации")
    if sum(v["rows"] for v in manifests) > data.MAX_ROWS:
        raise ValueError("Лимит конструктора 150 000 исходных строк")
    if start is not None and end is not None and start >= end:
        raise ValueError("Начало должно предшествовать концу")
    if len(ids) == 1 and target == m["step"] and start is None and end is None:
        return m
    merged = {}
    for v in manifests:
        b = data.bars(v["id"])
        for i, t in enumerate(b["time"]):
            if (start is not None and t < start) or (
                end is not None and t + m["step"] > end
            ):
                continue
            row = tuple(b[k][i] for k in data.COLUMNS[1:])
            if t in merged and row != merged[t]:
                raise ValueError("Конфликт пересекающихся снимков")
            merged[t] = row
    output = io.StringIO()
    w = csv.writer(output, lineterminator="\n")
    w.writerow(data.COLUMNS)
    buckets = {}
    for t in sorted(merged):
        buckets.setdefault(t // target * target, []).append(merged[t])
    for t, rows in buckets.items():
        if len(rows) != target // m["step"]:
            continue
        w.writerow(
            [
                t,
                rows[0][0],
                max(Decimal(r[1]) for r in rows),
                min(Decimal(r[2]) for r in rows),
                rows[-1][3],
                sum(Decimal(r[4]) for r in rows),
            ]
        )
    recipe = json.dumps(
        {
            "parents": ids,
            "output_interval": target,
            "start": start,
            "end": end,
            "recipe": "merge-ohlcv-v1",
        },
        sort_keys=True,
    ).encode()
    return data.ingest(
        output.getvalue().encode(),
        source=m["source"],
        symbol=m["symbol"],
        step=target,
        origin="Сборка: " + ", ".join(ids),
        raw=recipe,
    )


def microseconds(value):
    s = str(value)
    if s.isdecimal():
        n = int(s)
        if 946684800 <= n <= 4102444800:
            return n * 1000000
        if 946684800000 <= n <= 4102444800000:
            return n * 1000
        if 946684800000000 <= n <= 4102444800000000:
            return n
        raise ValueError("Неподдерживаемая точность времени сделки")
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Нужен timezone")
    return int(dt.timestamp()) * 1000000 + dt.microsecond


def import_trades(content, symbol, step, mapping, fmt, synthetic=False):
    fields = ["time", "trade_id", "price", "quantity"]
    keys = [mapping.get(k, k) for k in fields]
    if fmt == "parquet":
        f = pq.ParquetFile(io.BytesIO(content))
        if (
            f.metadata.num_rows > data.MAX_ROWS
            or sum(
                f.metadata.row_group(i).total_byte_size for i in range(f.num_row_groups)
            )
            > 64 * 1024**2
        ):
            raise ValueError("Превышен бюджет Parquet")
        rows = (
            r
            for batch in f.iter_batches(columns=keys, batch_size=2048)
            for r in batch.to_pylist()
        )
    else:
        rows = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    trades = {}
    for i, r in enumerate(rows):
        if i >= data.MAX_ROWS:
            raise ValueError("Лимит импорта сделок")
        t, tid, p, q = (r[k] for k in keys)
        item = (microseconds(t), Decimal(str(p)), Decimal(str(q)))
        if not tid or any(not v.is_finite() or v <= 0 for v in item[1:]):
            raise ValueError("Некорректная сделка")
        if tid in trades and trades[tid] != item:
            raise ValueError("Конфликт trade_id")
        trades[tid] = item
    order = sorted(
        trades.items(),
        key=lambda x: (
            x[1][0],
            (0, int(x[0])) if str(x[0]).isdecimal() else (1, str(x[0])),
        ),
    )
    buckets = {}
    for _, (t, p, q) in order:
        buckets.setdefault(t // 1000000 // step * step, []).append((p, q))
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(data.COLUMNS)
    for t, items in buckets.items():
        prices = [a for a, _ in items]
        w.writerow(
            [
                t,
                prices[0],
                max(prices),
                min(prices),
                prices[-1],
                sum(q for _, q in items),
            ]
        )
    # Distinct recipe even when multiple mappings use exactly the same raw file.
    metadata = {"kind": "trades", "format": fmt, "mapping": mapping}
    return data.ingest(
        out.getvalue().encode(),
        source="fixture-trades" if synthetic else "trades",
        symbol=symbol,
        step=step,
        raw=content,
        origin=json.dumps(metadata, sort_keys=True),
        recipe_extra=metadata,
    )
