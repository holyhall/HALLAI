"""Сравнение фиксированных диагностических политик на сохранённых прогнозах."""

import argparse
import time
from pathlib import Path

from hall import store
from hall.adaptive import market_view
from hall.adaptive_policy import SNAPSHOT
from hall.campaign import folder
from hall.prediction_artifacts import indices, read_prediction
from hall.shadow import diagnostics


def run(campaign, output):
    start = time.monotonic()
    root = folder(campaign)
    state = store.read(root / "progress.json")
    if state.get("holdout") != "locked" or state.get("snapshot") != SNAPSHOT:
        raise ValueError("Ожидается закреплённый development")
    _, market, _, _, _ = market_view(False)
    selected = [
        r
        for r in state["results"]
        if (
            r["spec"]["family"] == "LightGBM"
            and r["spec"]["variant"] == "base"
            or r["spec"]["family"] == "GRU96"
            and r["spec"]["variant"] == "search-3"
            and r["context"]["horizon"] == 1800
        )
        and r["fold"] == 0
    ]
    outcomes = []
    for row in selected:
        _, ar = read_prediction(root, row)
        cfg = {
            **state["config"],
            "horizon": row["context"]["horizon"],
            "shadow_windows": 2048,
            "accumulator": True,
        }
        result = diagnostics(
            market,
            indices(market, ar["inner_available_at"]),
            ar["inner_forecast_bps"],
            indices(market, ar["available_at"]),
            ar["forecast_bps"],
            cfg,
            lambda: None,
        )
        outcomes.append(
            {
                "task": row["task"],
                "candidate": row["candidate"],
                "legacy_net": row["finance"]["net"],
                "legacy_stress": row["stress_net"],
                "legacy_trades": row["finance"]["trades"],
                "legacy_skill": row["skill"],
                "legacy_skill_ci": row["skill_ci"],
                "prediction_sha256": row["predictions_sha256"],
                **result,
            }
        )
    store.save(
        output,
        {
            "campaign": campaign,
            "snapshot": SNAPSHOT,
            "holdout": "locked",
            "scope": "historical_development_diagnostic",
            "seconds": round(time.monotonic() - start, 3),
            "coverage": len(outcomes),
            "results": outcomes,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.campaign, args.output)


if __name__ == "__main__":
    main()
