from datetime import datetime, timezone
from html import escape
import json


def cells(values, tag):
    return (
        "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values) + "</tr>"
    )


def table(head, rows):
    return (
        "<table><thead>"
        + cells(head, "th")
        + "</thead><tbody>"
        + "".join(cells(r, "td") for r in rows)
        + "</tbody></table>"
    )


def curve(points):
    if not points:
        return ""
    t0, t1 = points[0]["time"], points[-1]["time"]
    low = min(p["value"] for p in points)
    high = max(p["value"] for p in points)
    coordinates = " ".join(
        f"{12 + 776 * (p['time'] - t0) / max(t1 - t0, 1):.2f},{149 - 126 * (p['value'] - low) / max(high - low, 1e-8):.2f}"
        for p in points
    )
    return f'<figure><figcaption>Виртуальная equity · диапазон {low:.8f} – {high:.8f}</figcaption><svg viewBox="0 0 800 164" aria-label="Equity по времени"><polyline points="{coordinates}" fill="none" stroke="#8061be" stroke-width="2"/></svg></figure>'


def html_report(r):
    rid = escape(r["id"])
    utc = datetime.fromtimestamp(r["created"], timezone.utc).isoformat()
    title = {
        "train": "Оценка модели",
        "holdout": "Итоговый holdout",
        "backtest": "Сценарный бэктест",
        "paper": "Виртуальный replay",
        "live": "Публичный поток · paper",
        "search": "Поиск параметров",
        "stress": "Сценарии издержек",
    }.get(r["kind"], "Исследование")
    m = r["dataset"]
    lines = [
        f"<p>{escape(m['symbol'])} · {escape(m['source'])} · {m['rows']} свечей · {m['step']} с</p>"
    ]
    if r["kind"] in ("train", "holdout"):
        rows = [
            (
                h,
                v["n"],
                round(v["mae_bps"], 5),
                round(v["zero_mae_bps"], 5),
                round(v["brier"], 5),
                round(v["coverage"], 4),
            )
            for h, v in r["metrics"].items()
        ]
        lines += [
            "<h2>Метрики по горизонту</h2>",
            table(
                [
                    "Секунды",
                    "Окна",
                    "MAE, б.п.",
                    "Нулевой MAE",
                    "Brier",
                    "Покрытие 10–90%",
                ],
                rows,
            ),
            "<p>Калибровка вероятностей выполнена на отдельном хронологическом окне. Сопоставляйте модели с одинаковыми данными и границами.</p>",
        ]
    elif "equity" in r:
        v = r["metrics"]
        lines += [
            "<h2>Виртуальный результат</h2>",
            table(
                ["Закрытия", "Чистый PnL", "Расходы", "Макс. просадка"],
                [
                    [
                        v["closed"],
                        v["closed_pnl"],
                        v["closed_fees"],
                        f"{v['max_drawdown']:.3%}",
                    ]
                ],
            ),
            curve(r["equity"]),
            "<p>" + escape(r["assumptions"]) + "</p>",
        ]
    elif r["kind"] == "search":
        lines.append(
            table(
                ["Trial", "Состояние", "Alpha", "MAE"],
                [
                    (x["n"], x["state"], x["params"].get("alpha"), x["mae"])
                    for x in r["trials"]
                ],
            )
        )
    elif r["kind"] == "stress":
        lines.append(
            table(
                ["Fee, б.п.", "Задержка, с", "Плечо", "PnL"],
                [
                    (x["fee_bps"], x["delay_s"], x["leverage"], x["closed_pnl"])
                    for x in r["cases"]
                ],
            )
        )
    appendix = escape(json.dumps(r, ensure_ascii=False, indent=2))
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>{title} · HALL · {rid}</title>
    <style>body{{max-width:1000px;margin:40px auto;padding:0 24px;color:#242331;font:15px/1.5 system-ui}}
    header{{border-bottom:2px solid #8061be}}small,figcaption{{color:#59536a}}table{{border-collapse:collapse;width:100%}}
    th,td{{text-align:left;padding:9px;border-bottom:1px solid #ddd}}th{{background:#f3f1f7}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}
    figure{{margin:20px 0}}svg{{width:100%}}summary{{cursor:pointer}}</style>
    <header><small>HALL QUANT LAB · PAPER</small><h1>{title}</h1><p>{rid} · {utc}</p></header>
    {"".join(lines)}<details><summary>Конфигурация, происхождение и полный результат</summary><pre>{appendix}</pre></details></html>"""
