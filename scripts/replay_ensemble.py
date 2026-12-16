"""Повтор ансамбля на совместимых завершённых прогнозах development."""

import argparse
from pathlib import Path

from hall import store
from hall.adaptive import market_view
from hall.adaptive_policy import SNAPSHOT
from hall.campaign import folder
from hall.campaign_data import target
from hall.ensemble import run, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign")
    parser.add_argument("--size", type=int, choices=(2, 3, 4), default=3)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument(
        "--horizon", type=int, choices=(300, 900, 1800, 3600), default=300
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = folder(args.campaign)
    saved = store.read(root / "progress.json")
    plan = store.read(root / "plan.json")
    if saved.get("holdout") != "locked" or saved["snapshot"] != SNAPSHOT:
        raise ValueError("Нужна кампания на закреплённом development")
    groups = sources(saved["results"])
    matching = [
        (key, group)
        for key, group in sorted(groups.items())
        if key[:2] == (args.fold, args.horizon) and len(group) >= args.size
    ]
    if not matching:
        raise ValueError("Для этого фолда и горизонта не хватает совпадающих семейств")
    key, group = matching[0]
    members = [group[name] for name in sorted(group)[: args.size]]
    _, market, _, _, _ = market_view(plan.get("short", False))
    y = target(market, args.horizon)
    cfg = {**saved["config"], "research_mode": "ensemble"}
    store.save(
        args.output,
        {
            "campaign": args.campaign,
            "snapshot": SNAPSHOT,
            "holdout": "locked",
            "ensemble": run(root, market, y, key, members, cfg, lambda: None),
            "accumulator": run(
                root, market, y, key, members, cfg, lambda: None, accumulator=True
            ),
        },
    )


if __name__ == "__main__":
    main()
