"""Ретроспективная оценка сохранённых прогнозов без обучения."""

import argparse
import json
from pathlib import Path

import numpy as np

from hall import campaign_data as cd
from hall import campaign_trials as ct
from hall import futures, research, store
from hall.adaptive import market_view
from hall.adaptive_policy import SEALED_AT, SNAPSHOT
from hall.campaign import folder
from hall.decision import choose
from hall.trial_metrics import fingerprint, stamps_hash

FAMILIES = ("LightGBM", "GRU96", "Transformer80", "TCN64", "TCN144")
VERSION = "retrospective-profit/1"


def account(plan, threshold, balance, position, slippage):
    if not 0 < position <= balance or threshold < 0 or slippage < 0:
        raise ValueError("Проверьте параметры виртуального счёта")
    return {
        **plan["execution"],
        "threshold_bps": threshold,
        "virtual_balance": balance,
        "position_size": position,
        "max_exposure": position,
        "max_drawdown": 0.1,
        "min_trades": 10,
        "horizon": 300,
        "slippage_bps": slippage,
    }


def archived_lightgbm(campaign, threshold, balance, position, slippage):
    import joblib
    from threadpoolctl import threadpool_limits

    root = folder(campaign)
    state = store.read(root / "progress.json")
    plan = store.read(root / "plan.json")
    if state.get("holdout") != "locked" or state["snapshot"] != SNAPSHOT:
        raise ValueError("Ожидается закреплённый development без раскрытия holdout")
    cfg = account(plan, threshold, balance, position, slippage)
    rows = [
        r
        for r in state["results"]
        if r["scope"] == "confirmation"
        and r["seed"] == 42
        and r["spec"]["family"] == "LightGBM"
        and r["spec"]["variant"] == "base"
        and r["context"]["horizon"] == 300
    ]
    if not rows:
        raise ValueError("Нет архивного LightGBM/base на подтверждающих фолдах")
    _, market, raw, y, names = market_view(False)
    result = []
    for row in rows:
        artifact = root / "trials" / store.safe_id(row["task"])
        pre = store.read(artifact / "preprocess.json")
        if pre["snapshot"] != SNAPSHOT or pre["version"] != cd.FEATURE_VERSION:
            raise ValueError("Несовместимый preprocessing LightGBM")
        model = artifact / "model.joblib"
        times = market["available_at"]
        ix = np.arange(
            np.searchsorted(times, row["start"]),
            np.searchsorted(times, row["end"], side="right"),
        )
        protocol = fingerprint([SNAPSHOT, stamps_hash(times[ix]), [300], "MAE-bps/1"])
        if len(ix) != row["rows"] or protocol != row["context"]["evaluation_protocol"]:
            raise ValueError("Не воспроизведены исходные окна LightGBM")
        left, right = pre["bounds"]["inner"]
        inner = cd.indices(
            market["time"], left, right, row["context"]["inner_windows"], True, 64
        )[-2048:]
        columns = [names.index(name) for name in pre["features"]]
        with threadpool_limits(limits=4):
            models = joblib.load(model)

            def predict(indices, columns=columns, pre=pre, models=models):
                x = raw[np.ix_(indices, columns)]
                x = np.clip(
                    (x - np.asarray(pre["mean"], dtype="float32"))
                    / np.asarray(pre["scale"], dtype="float32"),
                    -12,
                    12,
                )
                point, logits, _ = research.linear_predict(models, x)[0]
                return point, logits

            pred_inner, logits_inner = predict(inner)
            cut = len(inner) // 4
            temperature = research.temperature(
                logits_inner[:cut].astype(float), research.classes(y[inner[:cut], 0])
            )

            def confidence(pred, logits, temperature=temperature):
                p = research.softmax(logits.astype(float) / temperature)
                return np.where(pred > 0, p[:, 2], p[:, 0])

            rule, decision = choose(
                inner,
                pred_inner,
                y[inner, 0],
                confidence(pred_inner, logits_inner),
                cfg,
                ix,
                lambda j, p, pr, action, multiple: ct.evaluate(
                    market, j, p, cfg, multiple, rule=action, probability=pr
                ),
            )
            pred, logits = predict(ix)
        mae = float(np.abs(pred - y[ix, 0]).mean())
        if not np.isclose(mae, row["mae"], atol=1e-6):
            raise ValueError("Архивный прогноз не совпал с исходным MAE")
        result.append(
            {
                "fold": row["fold"],
                "task": row["task"],
                "model_sha256": futures.filehash(model),
                "evaluation_protocol": protocol,
                "mae_bps": mae,
                "selection": decision,
                "prior_net": row["finance"]["net"],
                "prior_stress_net": row["stress_net"],
                **{
                    name: {
                        k: v
                        for k, v in ct.evaluate(
                            market,
                            ix,
                            pred,
                            cfg,
                            multiple,
                            rule=rule,
                            probability=confidence(pred, logits),
                        ).items()
                        if k != "curve"
                    }
                    for name, multiple in (("base", 1), ("stress", 2))
                },
            }
        )
    return {
        "version": VERSION,
        "campaign": campaign,
        "snapshot": SNAPSHOT,
        "holdout": "locked",
        "evidence": "Архивный inference на трёх ранее наблюдавшихся development-фолдах",
        "execution": cfg,
        "results": result,
    }


def stored(path, row):
    if futures.filehash(path) != row.get("predictions_sha256"):
        raise ValueError(f"SHA-256 прогноза не соответствует результату {row['task']}")
    with np.load(path, allow_pickle=False) as z:
        times, pred = z["available_at"], z["forecast_bps"]
        logits = z.get("logits")
    if (
        times.ndim != 1
        or not np.issubdtype(times.dtype, np.integer)
        or len(times) != row["rows"]
        or len(times) < 256
        or times[0] != row["start"]
        or times[-1] != row["end"]
        or times[-1] + row["context"]["horizon"] + 120 >= SEALED_AT
        or np.any(np.diff(times) <= 0)
        or pred.shape != times.shape
        or not np.isfinite(pred).all()
        or (
            logits is not None
            and (logits.shape != (len(times), 3) or not np.isfinite(logits).all())
        )
    ):
        raise ValueError(f"Несовместимый прогноз {row['task']}")
    probability = None
    if logits is not None:
        probs = research.softmax(logits.astype(float))
        probability = np.where(pred > 0, probs[:, 2], probs[:, 0])
    return times, pred, probability


def run(campaign, threshold, balance, position, slippage):
    root = folder(campaign)
    state = store.read(root / "progress.json")
    if state.get("holdout") != "locked" or state["snapshot"] != SNAPSHOT:
        raise ValueError("Ожидается закреплённый development без раскрытия holdout")
    plan = store.read(root / "plan.json")
    chosen = {}
    missing = []
    for family in FAMILIES:
        row = next(
            (
                r
                for r in state["results"]
                if r["spec"]["family"] == family
                and r["spec"]["variant"] == "base"
                and r["fold"] == 0
                and r["seed"] == 42
                and r["context"]["horizon"] == 300
            ),
            None,
        )
        path = root / "trials" / row["task"] / "predictions.npz" if row else None
        if path is None or not path.is_file():
            missing.append(family)
        else:
            chosen[family] = row, stored(path, row)
    result = {
        "version": VERSION,
        "campaign": campaign,
        "source_protocol": plan["version"],
        "snapshot": state["snapshot"],
        "holdout": "locked",
        "missing": missing,
        "evidence": "Ретроспектива на ранее просмотренном фолде 0",
        "candidate_selection": "Предопределённые base/seed 42 пяти семейств",
        "results": {},
    }
    if not chosen:
        return result
    end = max(int(times[-1]) for _, (times, _, _) in chosen.values()) + 480
    _, market, _, y, _ = market_view(False, end)
    cfg = account(plan, threshold, balance, position, slippage)
    result["execution"] = cfg
    for family, (row, (times, pred, prob)) in chosen.items():
        ix = np.searchsorted(market["available_at"], times)
        if not np.array_equal(market["available_at"][ix], times):
            raise ValueError("Времена прогноза отсутствуют в снимке рынка")
        half, later = len(ix) // 2, 3 * len(ix) // 4
        calibration = slice(max(0, half - 2048), half - 7)
        rule, decision = choose(
            ix[calibration],
            pred[calibration],
            y[ix[calibration], 0],
            None if prob is None else prob[calibration],
            cfg,
            ix[half:],
            lambda j, p, pr, action, multiple: ct.evaluate(
                market,
                j,
                p,
                cfg,
                multiple,
                rule=action,
                probability=pr,
            ),
        )
        checks = []
        for part in (slice(half, later - 7), slice(later, len(ix))):
            checks.append(
                {
                    "start": int(times[part][0]),
                    "end": int(times[part][-1]),
                    **{
                        name: {
                            k: v
                            for k, v in ct.evaluate(
                                market,
                                ix[part],
                                pred[part],
                                cfg,
                                multiple,
                                rule=rule,
                                probability=None if prob is None else prob[part],
                            ).items()
                            if k != "curve"
                        }
                        for name, multiple in (("base", 1), ("stress", 2))
                    },
                }
            )
        result["results"][family] = {
            "task": row["task"],
            "predictions_sha256": row["predictions_sha256"],
            "calibration_end": int(times[calibration][-1]),
            "selection": decision,
            "later_blocks": checks,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign")
    parser.add_argument("--threshold-bps", type=float, default=1)
    parser.add_argument("--balance", type=float, default=200)
    parser.add_argument("--position", type=float, default=100)
    parser.add_argument("--slippage-bps", type=float, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--archived-lightgbm",
        action="store_true",
        help="Восстановить прогнозы из локальных LightGBM/base на подтверждающих фолдах",
    )
    args = parser.parse_args()
    replay = archived_lightgbm if args.archived_lightgbm else run
    text = json.dumps(
        replay(
            args.campaign,
            args.threshold_bps,
            args.balance,
            args.position,
            args.slippage_bps,
        ),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    if args.output:
        store.atomic(args.output, text.encode("utf-8"))
    else:
        print(text)


if __name__ == "__main__":
    main()
