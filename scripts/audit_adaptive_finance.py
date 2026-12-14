"""Сводка виртуальной экономики по сохранённому отчёту Night Adaptive."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def summarize(report):
    if report["holdout"] != "locked":
        raise ValueError("Ожидается development-отчёт с закрытым holdout")

    plan = report["plan"]
    folds = set(plan["confirm_folds"])
    if not folds:
        raise ValueError("В плане отсутствуют подтверждающие фолды")
    grouped = defaultdict(dict)
    screening_positive = 0
    confirmation_trials = 0
    protocols = defaultdict(set)
    for row in report["results"]:
        if (
            row["scope"] == "screening"
            and row["finance"]["net"] is not None
            and row["stress_net"] is not None
        ):
            screening_positive += min(row["finance"]["net"], row["stress_net"]) > 0
        if row["scope"] != "confirmation":
            continue
        confirmation_trials += 1
        spec = row["spec"]
        key = (row["candidate"], spec["level"], spec["model"])
        fold, seed = row["fold"], row["seed"]
        if fold not in folds or (fold, seed) in grouped[key]:
            raise ValueError("Неожиданный фолд или повтор trial в подтверждении")
        grouped[key][fold, seed] = row
        protocols[fold].add(row["context"]["evaluation_protocol"])
    if any(len(values) != 1 for values in protocols.values()):
        raise ValueError("В пределах фолда использованы разные окна оценки")

    candidates = []
    for (candidate, level, model), rows in sorted(grouped.items()):
        seeds = plan["seeds"] if model.startswith("HALL-") else [42]
        expected = {(fold, seed) for fold in folds for seed in seeds}
        if rows.keys() - expected:
            raise ValueError("Неожиданный seed в подтверждении")

        def known(row):
            finance = row["finance"]
            return finance["complete"] and all(
                v is not None and math.isfinite(v)
                for v in (finance["net"], row["stress_net"], finance["drawdown"])
            )

        usable = {key: row for key, row in rows.items() if known(row)}
        fold_rows = []
        for fold in sorted(folds):
            batch = [usable[fold, seed] for seed in seeds if (fold, seed) in usable]
            if not batch:
                continue
            fold_rows.append(
                {
                    "fold": fold,
                    "usable_trials": len(batch),
                    "planned_trials": len(seeds),
                    "mean_net_usdt": fmean(r["finance"]["net"] for r in batch),
                    "mean_stress_net_usdt": fmean(r["stress_net"] for r in batch),
                    "worst_stress_net_usdt": min(r["stress_net"] for r in batch),
                    "max_drawdown_fraction": max(
                        r["finance"]["drawdown"] for r in batch
                    ),
                    "min_trades": min(r["finance"]["trades"] for r in batch),
                }
            )
        complete = usable.keys() == expected
        positive = complete and all(
            r["finance"]["trades"] > 0 and min(r["finance"]["net"], r["stress_net"]) > 0
            for r in usable.values()
        )
        candidates.append(
            {
                "candidate": candidate,
                "level": level,
                "missing": sorted(expected - rows.keys()),
                "unavailable": sorted(rows.keys() - usable.keys()),
                "folds": fold_rows,
                "positive_on_all_confirmation_trials": positive,
            }
        )
    return {
        "campaign": report["id"],
        "snapshot": report["snapshot"],
        "holdout": report["holdout"],
        "stop_reason": report.get("reason"),
        "execution": plan["execution"],
        "trials": len(report["results"]),
        "confirmation_trials": confirmation_trials,
        "screening_positive_at_both_costs": screening_positive,
        "no_trade_net_usdt": 0,
        "candidates": candidates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Сохранённый reports/report.json")
    args = parser.parse_args()
    raw = args.report.read_bytes()
    result = summarize(json.loads(raw))
    result["report_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
