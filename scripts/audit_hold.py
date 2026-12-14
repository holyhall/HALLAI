"""Локальный аудит неизменных прогнозов и отбора HOLD."""

import argparse
import csv
import io
import time
from collections import Counter
from pathlib import Path

import numpy as np

from hall import campaign_trials, research, store
from hall.adaptive import market_view
from hall.adaptive_policy import SEALED_AT, SNAPSHOT
from hall.campaign import folder
from hall.decision import Rule, choose, entry_funnel
from hall.prediction_artifacts import indices, read_prediction

QUANTILES = [0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1]
THRESHOLDS = [1, 4, 8, 12, 24]


def distribution(values):
    if not len(values):
        return None
    magnitude = np.abs(values)
    return {
        "n": len(values),
        "signed": np.quantile(values, QUANTILES).tolist(),
        "absolute": np.quantile(magnitude, QUANTILES).tolist(),
        "above_abs": {str(k): int(np.count_nonzero(magnitude > k)) for k in THRESHOLDS},
    }


def selection_reasons(item, cfg):
    if not item["rule"]["active"]:
        return ["no_trade_control"]
    net, stress = item["net"], item["stress_net"]
    reasons = []
    if net is None:
        reasons.append("unknown_normal_outcome")
    elif net <= 0:
        reasons.append("nonpositive_normal")
    if item["trades"] < cfg["min_trades"]:
        reasons.append("insufficient_normal_trades")
    if (item["drawdown"] or 0) > cfg["max_drawdown"]:
        reasons.append("normal_drawdown")
    if stress is not None and stress <= 0:
        reasons.append("nonpositive_stress")
    if stress is None and not reasons:
        reasons.append("stress_missing_or_incomplete")
    if not reasons:
        reasons.append("stress_gate_or_rank_details_unavailable_in_v2")
    return reasons


def forecast_probability(arrays, prefix, temperature):
    logits = arrays.get(prefix + "logits")
    if logits is None:
        return None
    p = research.softmax(logits.astype(float) / (temperature or 1))
    return np.where(arrays[prefix + "forecast_bps"] > 0, p[:, 2], p[:, 0])


def audit(campaign, output):
    started = time.monotonic()
    source = folder(campaign)
    state = store.read(source / "progress.json")
    if state["holdout"] != "locked" or state["snapshot"] != SNAPSHOT:
        raise ValueError("Ожидается закреплённый development")
    plan = store.read(source / "plan.json")
    if plan["version"] != "adaptive-profit/1":
        raise ValueError("Этот аудит относится к Profit First 2.0")
    cfg = {**state["config"], **plan["execution"]}
    _, market, _, _, _ = market_view(False)
    rows = []
    missing = []
    exact = []
    # Предопределённые контроли всех горизонтов плюс зарегистрированный GRU.
    exact_cases = {("Zero/base", h) for h in plan["horizons"]} | {
        ("Momentum/base", 300),
        ("GRU96/search-3", 1800),
    }
    for trial in state["results"]:
        try:
            _, arrays = read_prediction(source, trial, SEALED_AT)
        except (OSError, ValueError, KeyError) as exc:
            missing.append({"task": trial["task"], "reason": str(exc)})
            continue
        spec = trial["spec"]
        h = trial["context"]["horizon"]
        decision = trial["decision"]
        row = {
            "task": trial["task"],
            "candidate": trial["candidate"],
            "family": spec["family"],
            "horizon": h,
            "fold": trial["fold"],
            "seed": trial["seed"],
            "level": spec["level"],
            "sha256": trial["predictions_sha256"],
            "rule": decision["rule"],
            "temperature": decision["direction_temperature"],
            "skill": trial["skill"],
            "trades": trial["finance"]["trades"],
            "holds": trial["finance"]["holds"],
            "rejects": trial["finance"]["rejects"],
            "net": trial["finance"]["net"],
        }
        for part, prefix in (("evaluation", ""), ("inner", "inner_")):
            times = arrays.get(prefix + "available_at")
            if times is None:
                row[part] = None
                continue
            ix = indices(market, times)
            pred = arrays[prefix + "forecast_bps"]
            actual = (
                10000 * np.log(market["close"][ix + h // 60] / market["close"][ix])
            ).astype("float32")
            prob = forecast_probability(arrays, prefix, row["temperature"])
            quantiles = arrays.get(prefix + "quantiles")
            row[part] = {
                "start": int(times[0]),
                "end": int(times[-1]),
                "forecast_bps": distribution(pred),
                "residual_mean_bps": float(np.mean(actual - pred)),
                "mae_bps": float(np.abs(pred - actual.astype(float)).mean()),
                "coverage_q10_q90": float(
                    ((quantiles[:, 0] <= actual) & (actual <= quantiles[:, 2])).mean()
                )
                if quantiles is not None
                else None,
                "direction_reliability": [
                    {
                        "n": int(mask.sum()),
                        "mean_probability": float(prob[mask].mean()),
                        "frequency": float(
                            (np.sign(pred[mask]) * actual[mask] > 1).mean()
                        ),
                    }
                    for lo in (0, 0.2, 0.4, 0.6, 0.8)
                    if (mask := (prob >= lo) & (prob < lo + 0.2 + 1e-12)).any()
                ]
                if prob is not None
                else None,
            }
            if not prefix:
                if not np.isclose(
                    row[part]["mae_bps"], trial["mae"], atol=1e-6, rtol=1e-7
                ):
                    raise ValueError(f"MAE не воспроизводится для {trial['task']}")
                continue
            n = decision["calibration_rows"]
            vol = (
                np.std(
                    np.diff(
                        np.log(market["close"][ix[-n:, None] + np.arange(-16, 1)]),
                        axis=1,
                    ),
                    axis=1,
                )
                * 10000
            )
            row["grid"] = [
                {
                    **entry_funnel(
                        pred[-n:],
                        vol,
                        None if prob is None else prob[-n:],
                        Rule(**item["rule"]),
                    ),
                    "rule": item["rule"],
                    "reasons": selection_reasons(item, cfg),
                    **{
                        k: item[k]
                        for k in (
                            "trades",
                            "holds",
                            "rejects",
                            "net",
                            "stress_net",
                            "drawdown",
                        )
                    },
                }
                for item in decision["grid"]
            ]
            if (spec["family"] + "/" + spec["variant"], h) in exact_cases:
                external = indices(market, arrays["available_at"])
                execution = {**cfg, "horizon": h}
                _, replay = choose(
                    ix,
                    pred,
                    actual,
                    prob,
                    execution,
                    external,
                    lambda j, p, pr, r, m, execution=execution: (
                        campaign_trials.evaluate(
                            market, j, p, execution, m, rule=r, probability=pr
                        )
                    ),
                )
                selected = campaign_trials.evaluate(
                    market,
                    external,
                    arrays["forecast_bps"],
                    execution,
                    1,
                    rule=Rule(**decision["rule"]),
                )
                match = replay["rule"] == decision["rule"] and all(
                    selected[k] == trial["finance"][k]
                    for k in ("trades", "holds", "net")
                )
                if not match:
                    raise ValueError(f"Replay не воспроизводится для {trial['task']}")
                exact.append(
                    {
                        "task": trial["task"],
                        "candidate": trial["candidate"],
                        "horizon": h,
                        "match": match,
                    }
                )
        rows.append(row)
    reasons = Counter(
        reason for r in rows for grid in r.get("grid", []) for reason in grid["reasons"]
    )
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "hallai-hold-audit/1",
        "campaign": campaign,
        "snapshot": SNAPSHOT,
        "holdout": "locked",
        "thresholds_bps": THRESHOLDS,
        "quantiles": QUANTILES,
        "trials_expected": len(state["results"]),
        "trials_covered": len(rows),
        "missing": missing,
        "stored_holds": sum(r["holds"] for r in rows),
        "stored_closed": sum(r["trades"] for r in rows),
        "inactive_rules": sum(not r["rule"]["active"] for r in rows),
        "grid_selection_reason_counts": dict(reasons),
        "exact_replays": exact,
        "elapsed_s": round(time.monotonic() - started, 3),
        "trials": rows,
    }
    store.save(output / "hold_audit.json", report)
    csv_out = io.StringIO(newline="")
    fields = (
        "task",
        "candidate",
        "family",
        "horizon",
        "fold",
        "skill",
        "trades",
        "holds",
        "rejects",
        "net",
    )
    writer = csv.DictWriter(csv_out, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    store.atomic(output / "hold_audit.csv", csv_out.getvalue().encode("utf-8-sig"))
    markdown = f"""# Аудит HOLD · {campaign}

Покрыто {len(rows)} из {len(state["results"])} испытаний. Точных повторов калибровки и результата {len(exact)}.
Неактивных правил {report["inactive_rules"]}, закрытых сделок {report["stored_closed"]}, HOLD {report["stored_holds"]}.
HOLD суммируется по испытаниям. Причины допуска проверяются отдельно от числа возможностей и отказов Ledger.
Оценочный отрезок уже использовался в отборе. Результаты описательные.

| Причина | Число правил |
|---|---:|
""" + "".join(f"| {k} | {v} |\n" for k, v in sorted(reasons.items()))
    store.atomic(output / "hold_audit.md", markdown.encode())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.campaign, args.output)
    print(
        f"{result['trials_covered']}/{result['trials_expected']} · {result['elapsed_s']} s"
    )


if __name__ == "__main__":
    main()
