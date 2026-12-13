"""Пересчитать виртуальное исполнение по сохранённому прогнозу без обучения."""

import argparse
import json

import numpy as np

from hall import adaptive, store
from hall.campaign import folder
from hall.campaign_trials import evaluate


def replay(campaign, task):
    dest = folder(campaign)
    trial = dest / "trials" / store.safe_id(task)
    result = store.read(trial / "result.json")
    plan = store.read(dest / "plan.json")
    archive = trial / "predictions.npz"
    if store.digest(archive.read_bytes()) != result["predictions_sha256"]:
        raise ValueError("Контрольная сумма прогнозов изменилась")
    m, b, _, _, _names = adaptive.market_view(plan["short"])
    if m["id"] != result["context"]["dataset_hash"]:
        raise ValueError("Версия данных отличается")
    with np.load(archive, allow_pickle=False) as arrays:
        t = arrays["available_at"]
        ix = np.searchsorted(b["available_at"], t)
        if (
            not len(t)
            or ix[-1] + 6 >= b["split"]
            or not np.array_equal(b["available_at"][ix], t)
        ):
            raise ValueError("Недопустимый интервал проверки")
        base = evaluate(b, ix, arrays["forecast_bps"], plan["execution"], 1)
        stress = evaluate(b, ix, arrays["forecast_bps"], plan["execution"], 2)
    if base != result["finance"] or stress["net"] != result["stress_net"]:
        raise ValueError("Пересчёт исполнения расходится с сохранённым отчётом")
    return {"trades": base["trades"], "net": base["net"], "stress_net": stress["net"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign")
    parser.add_argument("task")
    args = parser.parse_args()
    print(json.dumps(replay(args.campaign, args.task)))
