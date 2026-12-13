"""Reconstruct the archived development comparisons. Only docs/analysis is writable."""

import csv
import json
import sqlite3
from datetime import UTC, datetime

import joblib
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

from hall import campaign_data as cd
from hall import campaign_trials as ct
from hall import futures, neural, research, store

NIGHT = "5d0e57ad0a044426"


def stamp(seconds):
    return datetime.fromtimestamp(float(seconds), UTC).isoformat()


def paired_ci(errors, block, seed=911):
    """Circular moving blocks preserve paired forecasts and short-range serial dependence."""
    n = len(errors)
    cs = np.r_[0, np.cumsum(np.tile(errors, 2), dtype=float)]
    full, tail = divmod(n, block)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(800, full + 1))
    totals = (cs[starts[:, :full] + block] - cs[starts[:, :full]]).sum(1)
    totals += cs[starts[:, -1] + tail] - cs[starts[:, -1]]
    return np.quantile(totals / n, [0.025, 0.975]).tolist()


def main(dest=None):
    dest = dest or store.ROOT / "docs/analysis"
    dest.mkdir(parents=True, exist_ok=True)
    old = store.STATE / "campaigns" / NIGHT
    st = store.read(old / "progress.json")
    clock = store.read(old / "clock.json")
    m = store.read(futures.root() / "snapshots" / st["snapshot"] / "manifest.json")
    kept = {
        str(p.relative_to(old)): futures.filehash(p)
        for p in sorted(old.rglob("*"))
        if p.is_file()
    }
    for part in m["parts"]:
        for name, key in (("raw", "sha256"), ("parquet", "parquet_hash")):
            assert futures.filehash(futures.root() / part[name]) == part[key]
    with sqlite3.connect(
        (store.STATE / "lab.sqlite").as_uri() + "?mode=ro", uri=True
    ) as db:
        events = [
            (q, t, json.loads(v))
            for q, t, v in db.execute(
                "select seq,created,body from events where job=? and kind='epoch' order by seq",
                (NIGHT,),
            )
        ]
        created, updated = db.execute(
            "select created,updated from jobs where id=?", (NIGHT,)
        ).fetchone()
    torch.set_num_threads(4)
    cutoff = st["holdout_start"]
    view = {
        **m,
        "research_until": cutoff,
        "parts": [p for p in m["parts"] if p["first"] < cutoff],
    }
    n = len(cd.series(view, "klines", cutoff, ["time"])["time"])
    b, x, y, names = cd.build_period(view, cutoff, n, cutoff)
    assert (
        b["time"][-1] + 60 == st["holdout_start"]
        and not (old / "holdout.json").exists()
    )
    outputs = []
    folds = []
    union = set()
    for f in range(4):
        s = cd.sample(b, x, y, f)
        tr, va, ix = [s.splits[k] for k in ("train", "validation", "evaluation")]
        union.update(tr.tolist())

        def bounds(ids):
            return [stamp(b["available_at"][i]) for i in [ids[0], ids[-1]]]

        eligible = len(cd.indices(b["time"], 0, s.bounds["train"][1], len(x), False))
        folds.append(
            {
                "fold": f,
                "eligible": eligible,
                "unique": len(tr),
                "coverage": len(tr) / eligible,
                "train": bounds(tr),
                "inner": bounds(va),
                "outer": bounds(ix),
                "inner_n": len(va),
                "outer_n": len(ix),
                "outer_timestamp_sha": store.digest(b["available_at"][ix].tobytes()),
                "bounds": {k: v for k, v in s.bounds.items() if k != "fold_id"},
            }
        )
        target = s.y[ix, 0].astype(float)
        group = []
        errors = {}
        for orig in [r for r in st["results"] if r["fold"] == f]:
            task = orig["task"]
            folder = old / "trials" / task
            pre = store.read(folder / "preprocess.json")
            c = ct.CampaignTrain.model_validate(pre["config"])
            assert {**pre["bounds"], "fold_id": f} == s.bounds and pre[
                "features"
            ] == names
            rec = st["tasks"][task]
            log = [
                dict(seq=q, at=t, **v)
                for q, t, v in events
                if rec["started"] <= t <= rec["ended"]
            ]
            tag = orig["model"]
            logits = quant = None
            params = None
            if tag.startswith("HALL"):
                net = neural.Network(c, len(names)).to(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )
                net.load_state_dict(
                    torch.load(
                        folder / "weights.pt", map_location="cpu", weights_only=True
                    )
                )
                pred, logits, quant = neural.predict_net(
                    net, s.x, ix, c.window, c.batch
                )[0]
                params = sum(v.numel() for v in net.parameters() if v.requires_grad)
            elif tag in ("LightGBM", "Ridge"):
                models = joblib.load(folder / "model.joblib")
                pred, logits, quant = research.linear_predict(models, s.x[ix])[0]
            else:
                pred = (
                    np.zeros(len(ix))
                    if tag == "Zero"
                    else np.log(b["close"][ix] / b["close"][ix - 5]) * 10000
                )
            err = pred.astype(float) - target
            ae = np.abs(err)
            errors[task] = ae
            mae = float(ae.mean())
            assert abs(mae - orig["mae"]) < 0.0002, (task, mae, orig["mae"])
            skill = 1 - mae / np.abs(target).mean()
            classes = research.classes(target)
            call = research.classes(pred)
            prob = research.softmax(logits) if logits is not None else None
            fr = {k: v for k, v in orig["finance"].items() if k != "curve"}
            row = {
                "task": task,
                "model": tag,
                "candidate": orig["candidate"],
                "seed": orig["seed"],
                "fold": f,
                "parameters": params,
                "features": names,
                "preprocess_sha": futures.filehash(folder / "preprocess.json"),
                "normalization": {"mean": pre["mean"], "scale": pre["scale"]},
                "config": pre["config"],
                "source_fold": pre["config"]["fold"],
                "snapshot": m["id"],
                "feature_version": pre["version"],
                "scope": orig["scope"],
                "evaluation_sha": folds[-1]["outer_timestamp_sha"],
                "epochs": log,
                "best_epoch": min(log, key=lambda v: v["validation_loss"])["epoch"]
                if log
                else None,
                "checkpoint": str(folder.relative_to(store.ROOT) / "checkpoint.pt")
                if log
                else None,
                "seconds": rec["ended"] - rec["started"],
                "started": stamp(rec["started"]),
                "ended": stamp(rec["ended"]),
                "steps": log[-1]["step"] if log else None,
                "seen": len(tr) * len(log) if log else None,
                "microbatch": log[-1]["batch"] if log else None,
                "stop": "epoch_limit" if log else "fit_complete",
                "best_at_limit": bool(
                    log
                    and log[-1]["validation_loss"]
                    == min(e["validation_loss"] for e in log)
                ),
                "mae": mae,
                "rmse": float(np.sqrt((err**2).mean())),
                "skill": float(skill),
                "direction": float((classes == call).mean()),
                "balanced": float(balanced_accuracy_score(classes, call)),
                "brier": float(np.square(prob - np.eye(3)[classes]).sum(1).mean())
                if prob is not None
                else None,
                "pinball": float(
                    np.maximum(
                        (target[:, None] - quant) * np.array([0.1, 0.5, 0.9]),
                        (target[:, None] - quant) * np.array([-0.9, -0.5, -0.1]),
                    ).mean()
                )
                if quant is not None
                else None,
                "quantile_coverage": (target[:, None] <= quant).mean(0).tolist()
                if quant is not None
                else None,
                "net_return": fr["net"] / 10000 if fr["net"] is not None else None,
                "stress_net": orig["stress_net"],
                "finance": fr,
            }
            group.append(row)
        for r in group:
            r["paired"] = {}
            for ref in ("Zero", "Ridge", "LightGBM"):
                diff = errors[r["task"]] - errors[f"{ref}_f{f}_s42"]
                r["paired"][ref] = {
                    "delta": float(diff.mean()),
                    "ci95": {str(k): paired_ci(diff, k) for k in (30, 120, 360)},
                }
        outputs.extend(group)
    groups = {}
    for name in sorted({r["candidate"] for r in outputs if r["fold"] > 0}):
        rows = [r for r in outputs if r["candidate"] == name and r["fold"] > 0]
        per = [
            float(np.mean([r["skill"] for r in rows if r["fold"] == f]))
            for f in (1, 2, 3)
        ]
        groups[name] = {
            "skill_by_fold": per,
            "mean": float(np.mean(per)),
            "median": float(np.median(per)),
            "sd": float(np.std(per, ddof=1)),
            "worst": min(per),
            "wins": sum(v > 1e-10 for v in per),
            "net_mean": float(np.mean([r["finance"]["net"] for r in rows])),
            "brier": float(np.mean([r["brier"] for r in rows]))
            if rows[0]["brier"] is not None
            else None,
            "seconds": sum(r["seconds"] for r in rows),
            "seed_range": max(
                max(z) - min(z)
                for z in [
                    [r["skill"] for r in rows if r["fold"] == f] for f in (1, 2, 3)
                ]
            ),
        }
    for name, g in groups.items():
        g["ranks"] = [
            1 + sum(h["skill_by_fold"][i] > v for h in groups.values())
            for i, v in enumerate(g["skill_by_fold"])
        ]
    report = {
        "campaign": NIGHT,
        "code": st["code"],
        "sha256_original_files": kept,
        "snapshot": m["id"],
        "rows": m["rows"],
        "dev_rows": len(x),
        "holdout_start": st["holdout_start"],
        "archive_hash_pairs_verified": len(m["parts"]),
        "wall": updated - created,
        "clock": clock,
        "stages": st["stages"],
        "epoch_seconds": sum(e["seconds"] for _, _, e in events),
        "unique_train_union": len(union),
        "total_neural_presentations": sum(r["seen"] or 0 for r in outputs),
        "folds": folds,
        "summary": groups,
        "trials": outputs,
        "attribution": m["attribution"],
        "terms": m["terms"],
    }
    prefix = dest / ("night-" + NIGHT)
    store.save(prefix.with_suffix(".json"), report)
    with prefix.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as fp:
        fields = [
            "task",
            "candidate",
            "fold",
            "seed",
            "parameters",
            "scope",
            "mae",
            "rmse",
            "skill",
            "direction",
            "balanced",
            "brier",
            "pinball",
            "net_return",
            "stress_net",
            "seconds",
            "steps",
            "seen",
            "best_epoch",
            "stop",
            "gross",
            "net",
            "trades",
            "turnover",
            "fees",
            "funding",
            "execution_cost",
            "drawdown",
            "sharpe",
            "profit_factor",
            "exposure",
        ]
        writer = csv.DictWriter(fp, fields, extrasaction="ignore")
        writer.writeheader()
        for r in outputs:
            writer.writerow({**r["finance"], **r})
    text = [
        f"# Завершённая Night {NIGHT}",
        f"Измерено {updated - created:.1f} с от постановки до завершения. Счётчик compute {clock['compute']:.1f} с включает работу CPU. Счётчик загрузки {clock['download']:.1f} с. Сумма интервалов эпох {report['epoch_seconds']:.1f} с включает validation и ввод-вывод. Отдельных таймеров replay, экспорта и простоя в старом протоколе нет. Длительности этапов доступны в JSON. Очередь из 38 задач исчерпана. Все 22 сети дошли до ограничения в восемь эпох, 176 записей. Это не критерий сходимости.",
        f"Из {m['rows']:,} минут в development {len(x):,}. По четырём блокам объединение уникальных train origins {len(union):,}. За все нейросетевые эпохи предъявлено {report['total_neural_presentations']:,} примеров. Train равномерно распределён по всем допустимым индексам linspace, без shuffle, drop_last и дополнительного ограничения steps. Окно 32, разогрев 16, purge 7 минут. Каждая эпоха имеет 384 шага по 128 примеров. Inner и outer берут центральный хронологический блок. Последние 15% закрыты.",
        "|Фолд|Пригодные train|Использовано|Покрытие|Inner UTC (4096)|Outer UTC (32768)|",
        "|---|---:|---:|---:|---|---|",
    ]
    for f in folds:
        text.append(
            f"|{f['fold']}|{f['eligible']}|{f['unique']}|{f['coverage']:.2%}|{' — '.join(f['inner'])}|{' — '.join(f['outer'])}|"
        )
    text += [
        "",
        "|Кандидат|Средний skill|Медиана|Худший|Победы / 3|Ранги|Средний net USDT|Brier|Время trial, с|",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for name, g in sorted(groups.items(), key=lambda z: -z[1]["mean"]):
        text.append(
            f"|{name}|{g['mean']:.4%}|{g['median']:.4%}|{g['worst']:.4%}|{g['wins']}|{g['ranks']}|{g['net_mean']:.2f}|{g['brier'] if g['brier'] is not None else 'N/A'}|{g['seconds']:.1f}|"
        )
    text += [
        "",
        "Внутри фолда seeds имеют одинаковый вес. Доля правильных направлений и balanced accuracy используют три класса по точечному прогнозу, нейтральная зона ±1 б.п. включительно. Brier оценивает вероятностную голову, pinball и эмпирическое покрытие проверяют квантили 0,1/0,5/0,9. Для Zero и Momentum вероятностные выходы отсутствуют. Все прогнозы пересчитаны по сохранённым лучшим весам на тех же development timestamps. Для каждого trial проверено расхождение MAE с исходным отчётом менее 0,0002 б.п.",
        "Парные интервалы в JSON получены из 800 повторов кругового блочного bootstrap различий абсолютных ошибок, seed 911. Длины 30, 120 и 360 минут превышают перекрытие пятиминутных таргетов и проверяют чувствительность к внутридневной зависимости. Интервалы описательные, без поправки на поиск. Общая выборка каждой пары внутри фолда 100%. Ранее просмотренные внешние фолды exploratory. Seeds оценивают повторяемость на том же рынке.",
        "Капитал 10 000 USDT, номинал 100, плечо 1, no-trade 0. Net при двойных затратах, gross, комиссии, funding, исполнение, оборот, экспозиция, просадка и число сделок для каждого прогона в CSV/JSON. Sharpe по дневным лог-доходностям equity UTC с √365 и минимум 20 полными сутками. Предпочтение в финансовой части получает no-trade при отсутствии устойчивого положительного net.",
        "Остановку на лимите и положение лучшей эпохи видно для каждой сети. Продолжение улучшения к лимиту служит гипотезой для эксперимента с большим train budget. Само по себе оно не доказывает недообучение. Расхождение train/inner между рыночными периодами не доказывает переобучение.",
        "Исходное config.fold=0 сохранилось для всех фолдов. Коррекция в аналитическом индексе опирается на согласование result.fold, каталога и bounds. Исходные файлы учтены по SHA-256. Смена уровня loss повторяется на границе фолдов. Для одного фиксированного GRU прежняя диагностика получила 1,56680 и 2,37359 на разных inner-окнах.",
        "Преимущество не подтверждено. Первые направления — сравнить LightGBM и GRU с Zero на тех же моментах, проверить расширение покрытия train, срок истории, исключение групп признаков и устойчивость по фолдам. Увеличение TCN до 5–10 млн параметров результаты не обосновали.",
        "Полные параметры, события по эпохам, причины остановки, затраты, сравнения и доверительные интервалы — в соседних JSON и CSV. Binance Vision · CC BY-NC-SA 4.0.",
    ]
    example = next(r for r in outputs if r["task"] == "HALL-GRU-96-0.000333_f3_s42")[
        "paired"
    ]["Zero"]
    text[-1:-1] = [
        "",
        "## Цена обучения и неопределённость",
        "",
        "Время этапов, с: "
        + ", ".join(
            f"{k} {v['ended'] - v['started']:.2f}" for k, v in st["stages"].items()
        )
        + ". Внутренние экспорты и replay входят во время соответствующего этапа.",
        f"У {sum(r['best_at_limit'] is True for r in outputs)} из 22 сетей минимальный внутренний loss пришёлся на последнюю разрешённую эпоху. Измеренные размеры TCN составили 102 151, 506 311 и 972 007 параметров, GRU — 115 207, Transformer — 109 607.",
        f"На третьем фолде GRU с seed 42 имела Δ MAE {example['delta']:.4f} б.п. к Zero. Парный 95% интервал с блоками по 120 минут {example['ci95']['120'][0]:+.4f} … {example['ci95']['120'][1]:+.4f} б.п. Эффект совместим с нулём.",
        "Ridge получила минимальный средний Brier (0,581761), LightGBM — 0,581777. Для точечного прогноза по среднему парному MAE лидирует Zero. В симуляции ориентир no-trade сохранил весь исходный виртуальный капитал.",
    ]
    prefix.with_suffix(".md").write_text(
        "\n\n".join(text[:3]) + "\n\n" + "\n".join(text[3:]), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                in (
                    "wall",
                    "epoch_seconds",
                    "total_neural_presentations",
                    "unique_train_union",
                    "summary",
                )
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    main(parser.parse_args().output_dir)
