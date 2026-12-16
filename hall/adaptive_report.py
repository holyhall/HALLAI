"""Persistent campaign reports including terminal, partial and exploratory outcomes."""

import csv
import html
import io
import time
from collections import defaultdict

from . import store
from .campaign import folder, read_or

REASONS = {
    "budget_exhausted": "Оставшегося времени недостаточно для следующей полезной проверки",
    "exhausted_search_space": "Проверены допустимые ветви или не осталось кандидатов, прошедших отбор",
    "trial_limit": "Достигнут зарегистрированный предел попыток или обращений к evaluation",
    "cancelled": "Остановка пользователем",
    "paused": "Пауза",
    "failed": "Сбой исследования",
    "safety_stop": "Ограничение ресурсов",
    "deadline": "Истёк абсолютный wall deadline",
    "interrupted": "Сохранено для восстановления",
}


def summarize(state):
    groups = defaultdict(list)
    for r in state["results"]:
        if r["scope"] == "confirmation":
            groups[(r["candidate"], r["spec"]["level"])].append(r)
    ranking = []
    for (name, level), rows in groups.items():
        by_fold = defaultdict(list)
        for r in rows:
            if r["skill"] is not None:
                by_fold[r["fold"]].append(r["skill"])
        values = [sum(v) / len(v) for v in by_fold.values()]
        if not values:
            continue
        ranking.append(
            {
                "candidate": name,
                "level": level,
                "folds": len(values),
                "trials": len(rows),
                "mean_skill": sum(values) / len(values),
                "worst_skill": min(values),
                "seeds": sorted({r["seed"] for r in rows}),
            }
        )
    return sorted(
        ranking, key=lambda r: (-r["folds"], -r["mean_skill"], r["candidate"])
    )


def export(job, state, stage, reason=None):
    dest = folder(job)
    clock = read_or(dest / "clock.json", {})
    rows = state["results"]
    plan = read_or(dest / "plan.json", {})
    ranking = summarize(state)
    proven = [
        r
        for r in ranking
        if r["folds"] == state["config"]["fold_count"]
        and r["worst_skill"] > 0
        and r["candidate"] != "Zero/base"
    ]
    verdict = (
        "Положительный skill на просмотренных development-фолдах; требуется отдельная проверка"
        if proven
        else "Преимущество не подтверждено"
    )
    financial = []
    if "research_mode" in plan:
        from .profit_policy import leaderboard

        financial = leaderboard(rows, plan)
        verdict = (
            "Положительные результаты на всех запланированных development-проверках. "
            "Интервалы без поправки на поиск. Финальный holdout закрыт."
            if any(r["positive_all"] and r["positive_lower_ci_all"] for r in financial)
            else "Устойчивое финансовое преимущество не подтверждено"
        )
        if plan.get("version") in ("adaptive-intelligence/1", "adaptive-ensemble/1"):
            verdict = (
                "Положительный development с поправкой на число проверяемых кандидатов"
                if any(r["confirmed_development"] for r in financial)
                else "Устойчивое финансовое преимущество не подтверждено"
            )
    state.update(ranking=ranking, financial_ranking=financial, verdict=verdict)
    details = {k: v for k, v in state.items() if k != "results"}
    details.update(
        clock=clock,
        reason=reason,
        financial_ranking=financial,
        at=time.time(),
        selection_bias="Все внешние фолды exploratory. 95% интервалы парные, без поправки на поиск.",
        results=[
            {**r, "finance": {k: v for k, v in r["finance"].items() if k != "curve"}}
            for r in rows
        ],
    )
    details["plan"] = plan
    details["timings"] = {
        k: sum(r["timings"][k] for r in rows) for k in ("fit", "predict", "replay")
    }
    details["timings"]["prepare"] = sum(state.get("preparation_seconds", []))
    details["cost_baseline_usdt"] = 0
    details["best_checkpoints"] = [
        {
            "trial": r["task"],
            "weights": "trials/" + r["task"] + "/weights.pt",
            "inner_loss": r["best_validation_loss"],
            "protocol": r["context"]["evaluation_protocol"],
        }
        for r in rows
        if "best_validation_loss" in r
    ]
    path = dest / "reports" / stage
    store.save(path.with_suffix(".json"), details)
    fields = [
        "task",
        "scope",
        "candidate",
        "fold",
        "seed",
        "level",
        "windows",
        "protocol",
        "seconds",
        "mae",
        "rmse",
        "skill",
        "skill_ci",
        "net",
        "stress_net",
        "holds",
        "rejects",
        "mean_net",
        "net_return",
        "net_ci",
        "trades",
        "fees",
        "funding",
        "execution_cost",
        "parameters",
        "optimizer_steps",
        "effective_batch",
        "microbatch",
        "stop_criterion",
        "registry_status",
    ]
    out = io.StringIO()
    w = csv.DictWriter(out, fields, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(
            {
                **r["finance"],
                **r,
                "level": r["spec"]["level"],
                "windows": r["context"]["train_windows"],
                "protocol": r["context"]["evaluation_protocol"],
            }
        )
    store.atomic(path.with_suffix(".csv"), out.getvalue().encode("utf-8-sig"))
    mk = [
        f"# {state['config']['profile']} · {job}",
        verdict,
        REASONS.get(reason, reason or "Исследование выполняется"),
        f"Снимок {state.get('snapshot', '—')}, горизонты {plan.get('horizons', [300])} с. Источник Binance Vision · CC BY-NC-SA 4.0.",
        f"Завершено {len(rows)} задач, конфигураций {len({(r['candidate'], r['spec']['level']) for r in rows})}. Эксперименты с разными уровнями fidelity сравниваются раздельно.",
        f"Время завершённых задач {sum(r['seconds'] for r in rows):.1f} с. Уникальных train-окон за задачу до {max((r['context']['train_windows'] for r in rows), default=0):,}.",
        "Лучшие веса сохраняются по минимальному inner validation loss.",
        f"Цель отбора — {plan.get('objective', 'paired MAE skill vs Zero')}. Защитный baseline no-trade имеет результат 0 USDT.",
        "|Кандидат|Фолды|Уровень|Средний skill|Худший skill|",
        "|---|---:|---:|---:|---:|",
    ]
    for r in ranking:
        mk.append(
            f"|{r['candidate']}|{r['folds']}|{r['level']}|{r['mean_skill']:.4%}|{r['worst_skill']:.4%}|"
        )
    if financial:
        mk += [
            "",
            "## Финансовая устойчивость",
            "|Кандидат|Фолды|Fidelity|Средний Net, USDT|Худший Stress Net, USDT|Просадка|Мин. сделок|Все проверки положительны|",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in financial:
            mk.append(
                f"|{r['candidate']}|{r['folds']}|{r['level']}|{r['mean_net']:.4f}|"
                f"{r['worst_stress_net']:.4f}|{r['max_drawdown']:.2%}|{r['min_trades']}|"
                f"{'да' if r['positive_all'] else 'нет'}|"
            )
    mk += [
        "",
        "## Эффект проверенных изменений",
        "Сравнение с родителем приводится только на одинаковых evaluation timestamps. Изменение бюджета обучения учитывается отдельно.",
    ]
    by_id = {r["task"]: r for r in rows}
    for r in rows:
        parent = by_id.get(r["spec"]["parent"])
        if (
            parent
            and r["context"]["evaluation_protocol"]
            == parent["context"]["evaluation_protocol"]
            and r["skill"] is not None
            and parent["skill"] is not None
        ):
            mk.append(
                f"- {r['candidate']} · Δ skill {r['skill'] - parent['skill']:+.3%}, окна {parent['context']['train_windows']} → {r['context']['train_windows']}."
            )
    mk += ["", "## Устойчивость и затраты"]
    anchors = {
        (r["context"]["evaluation_protocol"], r["candidate"]): r
        for r in rows
        if r["candidate"] in ("Ridge/base", "LightGBM/base", "Zero/base")
    }
    for r in ranking:
        group = [
            v
            for v in rows
            if v["candidate"] == r["candidate"]
            and v["scope"] == "confirmation"
            and v["spec"]["level"] == r["level"]
        ]
        for name in ("Ridge/base", "LightGBM/base"):
            pairs = [
                (v, anchors[(v["context"]["evaluation_protocol"], name)])
                for v in group
                if (v["context"]["evaluation_protocol"], name) in anchors
            ]
            if pairs:
                diff = sum(v["mae"] - ref["mae"] for v, ref in pairs) / len(pairs)
                mk.append(
                    f"- {r['candidate']} против {name}, средняя парная Δ MAE {diff:+.4f} б.п. по {len(pairs)} прогонам."
                )
    mk.append(
        "Парный круговой bootstrap блоками 120 последовательных минут, 400 повторов. Интервалы exploratory, без поправки на многократный отбор. Повторные seeds относятся к одному периоду рынка."
    )
    mk.append(
        f"Подбор просмотрел {len(state.get('accesses', []))} оценочных блоков с учётом повторных обращений. Частичных задач {sum(t['status'] == 'partial' for t in state['tasks'].values())}."
    )
    if details["best_checkpoints"]:
        mk += ["", "## Сохранённые лучшие checkpoints"]
        mk += [
            f"- {c['weights']} · inner loss {c['inner_loss']:.5f}"
            for c in details["best_checkpoints"]
        ]
    if rows:
        recent = rows[-1]
        mk.append(
            f"Последняя проверка {recent['candidate']}, net {recent['finance']['net']} USDT, стресс {recent['stress_net']} USDT."
        )
    mk += [
        "Следующий информативный шаг при недостаточном числе фолдов — повторить тот же протокол на оставшихся development-фолдах. Holdout закрыт.",
        "Артефакты каждого завершённого прогона находятся в trials/ID. Частичные задачи и причины pruning перечислены в JSON. План, гиперпараметры, история решений и версии среды сохранены рядом с отчётом.",
    ]
    markdown = "\n".join(mk)
    store.atomic(path.with_suffix(".md"), markdown.encode())
    table = (
        "<table><tr>"
        + "".join(
            "<th>" + html.escape(k) + "</th>"
            for k in (
                "Кандидат",
                "Фолд / seed",
                "Окна",
                "MAE",
                "Skill",
                "95% CI",
                "Net USDT",
                "Затраты ×2",
            )
        )
        + "</tr>"
    )
    for r in rows:
        values = [
            r["candidate"],
            f"{r['fold']} / {r['seed']}",
            r["context"]["train_windows"],
            round(r["mae"], 4),
            r["skill"],
            r["skill_ci"],
            r["finance"]["net"],
            r["stress_net"],
        ]
        table += (
            "<tr>"
            + "".join(
                "<td>" + html.escape(str(v if v is not None else "N/A")) + "</td>"
                for v in values
            )
            + "</tr>"
        )
    store.atomic(
        path.with_suffix(".html"),
        (
            "<!doctype html><meta charset=utf-8><title>HALL Adaptive</title><style>body{background:#12131c;color:#eee;font:15px system-ui;margin:3vw}pre{white-space:pre-wrap}td,th{padding:6px;border-bottom:1px solid #494957}</style><pre>"
            + html.escape(markdown)
            + "</pre>"
            + table
            + "</table>"
        ).encode(),
    )


def terminal(job, cfg, reason, message=None):
    dest = folder(job)
    p = dest / "progress.json"
    state = read_or(
        p,
        {
            "id": job,
            "config": cfg,
            "stage": "report",
            "tasks": {},
            "results": [],
            "decisions": [],
            "errors": [],
            "stages": {},
            "holdout": "locked",
        },
    )
    active = state.get("active")
    if (
        active
        and active in state["tasks"]
        and state["tasks"][active]["status"] != "completed"
    ):
        state["tasks"][active]["status"] = "partial"
    if message:
        state["errors"].append({"task": active, "message": message})
    state.update(stop_reason=reason, stopped_at=time.time(), active=None)
    if reason not in ("paused", "interrupted", "safety_stop"):
        previous = state["stages"].get(state["stage"], {})
        if previous.get("status") == "running":
            previous.update(
                status="partial" if active else "completed", ended=time.time()
            )
        state["stage"] = "report"
        state["stages"]["report"] = {"status": "completed", "ended": time.time()}
    export(job, state, "report", reason)
    store.save(p, state)
    return {
        "snapshot": state.get("snapshot"),
        "trials": len(state["results"]),
        "reason": reason,
        "errors": len(state["errors"]),
    }
