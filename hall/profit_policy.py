"""Конечный поиск финансовых правил на fold 0 и замороженная проверка."""

from collections import defaultdict
from statistics import fmean


def viable(row, plan, *, stress=True):
    finance = row.get("finance") or {}
    if (
        finance.get("net") is None
        or finance.get("drawdown") is None
        or finance["trades"] < plan["min_trades"]
        or finance["drawdown"] > plan["max_drawdown"]
        or finance.get("risk_locked")
        or finance["net"] <= 0
    ):
        return False
    if not stress:
        return True
    pessimistic = row.get("stress_finance") or {}
    return (
        (row.get("stress_net") or 0) > 0
        and (pessimistic.get("drawdown") or 0) <= plan["max_drawdown"]
        and pessimistic.get("trades", finance["trades"]) >= plan["min_trades"]
        and not pessimistic.get("risk_locked")
    )


def quality(row, plan):
    finance = row["finance"]
    # Все trials сравниваются при заданных счёте и номинале.
    net = finance["net_return"]
    stress = row.get("stress_net")
    stress_finance = row.get("stress_finance", {})
    ci = finance.get("net_ci")
    downside = min(net, stress_finance.get("net_return") or 0)
    if plan["research_mode"] == "balanced":
        downside += 0.01 * max(-1, min(1, row.get("skill") or 0))
    return (
        viable(row, plan),
        downside,
        ci is not None and ci[0] > 0,
        net,
        finance.get("mean_net") or 0,
        min(finance.get("profit_factor") or 0, 10),
        -finance["drawdown"],
        -finance["turnover"],
        stress or 0,
    )


def proposal(plan, rows, attempted, remaining, estimate):
    from .adaptive_policy import BASELINES, spec
    from .judge import predictive

    horizons = plan["horizons"]
    remembered = set(plan.get("remembered_ids", []))
    groups = defaultdict(list)
    for row in rows:
        sp = row["spec"]
        if row["fold"] == 0 and (row.get("finance") or {}).get("net") is not None:
            groups[sp["family"], sp["horizon"]].append(row)

    def best(rows):
        return max(rows, key=lambda r: (quality(r, plan), -r["seconds"], r["task"]))

    screen = [
        (spec(plan, k, horizon=h), "Исходный отбор горизонта", None)
        for k in plan["families"]
        for h in horizons
    ]
    shortlist = sorted(
        [
            best(items)
            for (family, _), items in groups.items()
            if family not in ("Zero", "Momentum")
        ],
        key=lambda r: quality(r, plan),
        reverse=True,
    )
    v4 = plan.get("version") == "adaptive-ensemble/1"
    intelligence = v4 or plan.get("version") == "adaptive-intelligence/1"
    predictive_shortlist = []
    if intelligence and plan.get("judge") and plan["predictive_budget"] > 0:
        best_by_model = {}
        for items in groups.values():
            for row in items:
                sp = row["spec"]
                speculative = (
                    v4
                    and row.get("skill") is not None
                    and row["skill"] > 0
                    and row.get("skill_ci")
                )
                if sp["family"] in ("Zero", "Momentum") or not (
                    predictive(row) or speculative
                ):
                    continue
                tag = (sp["model"], sp["horizon"]) if v4 else sp["model"]
                previous = best_by_model.get(tag)
                key = (sp["level"], row["skill_ci"][0], row["skill"], -row["seconds"])
                if previous is None or key > previous[0]:
                    best_by_model[tag] = (key, row)
        predictive_shortlist = [
            row
            for _, row in sorted(
                best_by_model.values(), key=lambda item: item[0], reverse=True
            )[: plan.get("deep_candidates", 2)]
        ]
    predictive_slots = int(plan["max_trials"] * plan.get("predictive_budget", 0))
    used_predictive = sum(
        r["spec"]["phase"] == "predictive-scale" for r in rows if r["fold"] == 0
    )
    for row in predictive_shortlist:
        sp = row["spec"]
        if (
            used_predictive < predictive_slots
            and sp["level"] < 2
            and not viable(row, plan)
        ):
            screen.append(
                (
                    spec(
                        plan,
                        sp["family"],
                        sp["variant"],
                        sp["level"] + 1,
                        phase="predictive-scale",
                        parent=row["task"],
                        horizon=sp["horizon"],
                    ),
                    "Прогнозное продвижение: paired skill и нижняя граница интервала; торговый допуск отдельно",
                    row,
                )
            )
    exploration = plan.get("exploration", 0.3)
    explore = (len(attempted) * 0.61803398875 % 1) < exploration
    refinements = []
    for row in shortlist:
        sp = row["spec"]
        family, horizon = sp["family"], sp["horizon"]
        items = groups[family, horizon]
        siblings = [r for r in items if r["spec"]["level"] == 0]
        if not siblings:
            continue
        # Оценка плато на одинаковой fidelity. Новая нижняя граница должна
        # улучшиться минимум на 1 bp от виртуального депозита.
        high = None
        stale = 0
        for r in siblings:
            value = quality(r, plan)[1]
            if high is None or value > high + 0.0001:
                high, stale = value, 0
            elif r["spec"]["phase"] == "refinement":
                stale += 1
        if stale < plan["plateau_trials"] and (
            not v4 or plan.get("ensemble_mode") != "ensemble"
        ):
            variants = ["regularization", "recent", "no-derivatives"]
            variants += [f"search-{i}" for i in range(1, 4 if intelligence else 7)]
            for variant in variants:
                child = spec(
                    plan,
                    family,
                    variant,
                    phase="refinement",
                    parent=row["task"],
                    horizon=horizon,
                )
                if child["id"] not in attempted and child["id"] not in remembered:
                    refinements.append((child, "Ограниченное уточнение семейства", row))
                    break
        if viable(row, plan) and sp["level"] < 3:
            child = spec(
                plan,
                family,
                sp["variant"],
                sp["level"] + 1,
                phase="scale",
                parent=row["task"],
                horizon=horizon,
            )
            screen.append(
                (child, "Повышение fidelity после положительного стресс-сценария", row)
            )
    if explore or v4:
        refinements.sort(
            key=lambda item: len(groups[item[0]["family"], item[0]["horizon"]])
        )
    screen += refinements

    finalists = []
    represented = set()
    for row in shortlist:
        sp = row["spec"]
        if not viable(row, plan) or sp["model"] in represented:
            continue
        represented.add(sp["model"])
        finalists.append(row)
        if len(finalists) == plan.get("deep_candidates", 2):
            break
    for row in predictive_shortlist:
        model = row["spec"]["model"]
        if len(finalists) >= plan.get("deep_candidates", 2):
            break
        if model not in represented:
            finalists.append(row)
            represented.add(model)

    confirmation = []
    for row in finalists:
        sp = row["spec"]
        for seed in plan["seeds"] if sp["family"] not in BASELINES else [42]:
            for fold in plan["confirm_folds"]:
                confirmation.append(
                    (
                        spec(
                            plan,
                            sp["family"],
                            sp["variant"],
                            sp["level"],
                            fold,
                            seed,
                            "confirmation",
                            row["task"],
                            horizon=sp["horizon"],
                        ),
                        "Отдельный development-фолд, выбор кандидата заморожен",
                        row,
                    )
                )
    for fold in plan["confirm_folds"]:
        for h in horizons:
            for k in BASELINES:
                if any(
                    r["spec"]["family"] == k
                    and r["spec"]["horizon"] == h
                    and r["spec"]["variant"] == "base"
                    and r["spec"]["level"] == 0
                    for r in finalists
                ):
                    continue
                confirmation.append(
                    (
                        spec(plan, k, fold=fold, phase="confirmation", horizon=h),
                        "Опорная модель",
                        None,
                    )
                )
    confirming = any(s["id"] in attempted for s, _, _ in confirmation)
    if v4 and plan["research_budget"][3]:
        confirming |= (
            remaining <= plan["wall_seconds"] * plan["research_budget"][3] / 100
        )
        confirmation.sort(
            key=lambda item: (
                item[0]["fold"] == plan["confirm_folds"][-1],
                item[0]["seed"] != 42,
                item[2] is None,
                item[0]["horizon"],
                item[0]["fold"],
            )
        )
    reserved = min(
        len(confirmation),
        max(0, plan["max_trials"] - len(plan["families"]) * len(horizons)),
    )
    confirming |= len(attempted) >= plan["max_trials"] - reserved
    screening_seconds = (
        sum(r["seconds"] for r in rows if r["fold"] == 0 and not r.get("source"))
        if v4
        else 0
    )
    reserve_report = min(60, max(4, plan["wall_seconds"] * 0.012))
    confirm_cost = sum(
        estimate(s)[1]
        for s, _, parent in confirmation
        if parent is not None and s["id"] not in attempted and s["id"] not in remembered
    )
    declined = False
    for sp, reason, parent in ([] if confirming else screen) + confirmation:
        if sp["id"] in attempted or sp["id"] in remembered:
            continue
        lo, hi = estimate(sp)
        if (
            v4
            and sp["fold"] == 0
            and sp["phase"] != "screening"
            and screening_seconds + hi
            > plan["wall_seconds"] * plan["research_budget"][0] / 100
        ):
            declined = True
            continue
        reserve = reserve_report
        if sp["phase"] != "confirmation":
            reserve = max(
                reserve + confirm_cost, plan["wall_seconds"] * plan["reserve_fraction"]
            )
        if remaining - reserve < hi:
            declined = True
            continue
        return {
            "spec": sp,
            "reason": reason,
            "evidence_skill": parent["skill"] if parent else None,
            "evidence_net": parent["finance"]["net"] if parent else None,
            "screened_in": [r["task"] for r in shortlist]
            + [r["task"] for r in predictive_shortlist],
            "finalists": [r["task"] for r in finalists]
            if sp["phase"] == "confirmation"
            else [],
            "estimate": [lo, hi],
            "remaining": remaining,
        }, "selected"
    return None, "budget_exhausted" if declined else "exhausted_search_space"


def leaderboard(rows, plan):
    groups = defaultdict(list)
    for r in rows:
        if r["scope"] == "confirmation":
            groups[r["candidate"], r["spec"]["level"]].append(r)
    result = []
    for (candidate, level), items in groups.items():
        observed = {(r["fold"], r["seed"]) for r in items}
        seeds = plan["seeds"] if items[0]["model"].startswith("HALL") else [42]
        expected = {(f, seed) for f in plan["confirm_folds"] for seed in seeds}
        usable = [
            r
            for r in items
            if r["finance"]["net"] is not None and r["stress_net"] is not None
        ]
        if not usable:
            continue
        by_fold = defaultdict(list)
        for row in usable:
            by_fold[row["fold"]].append(row)
        result.append(
            {
                "candidate": candidate,
                "level": level,
                "folds": len(by_fold),
                "complete": observed == expected and len(usable) == len(expected),
                "trials": len(usable),
                "mean_net": fmean(
                    fmean(r["finance"]["net"] for r in fold)
                    for fold in by_fold.values()
                ),
                "worst_stress_net": min(r["stress_net"] for r in usable),
                "max_drawdown": max(r["finance"]["drawdown"] for r in usable),
                "min_trades": min(r["finance"]["trades"] for r in usable),
                "positive_all": observed == expected
                and len(usable) == len(expected)
                and all(viable(r, plan) for r in usable),
                "positive_lower_ci_all": observed == expected
                and len(usable) == len(expected)
                and all((r["finance"].get("net_ci") or [0])[0] > 0 for r in usable),
                "confirmed_development": plan.get("version")
                in ("adaptive-intelligence/1", "adaptive-ensemble/1")
                and observed == expected
                and len(usable) == len(expected)
                and all(
                    viable(r, plan)
                    and (r["finance"].get("adjusted_net_lower") or 0) > 0
                    and ((r.get("stress_finance") or {}).get("adjusted_net_lower") or 0)
                    > 0
                    for r in usable
                ),
            }
        )
    return sorted(
        result,
        key=lambda r: (
            not r["positive_all"],
            not r["complete"],
            -r["worst_stress_net"],
            -r["mean_net"],
            r["max_drawdown"],
            r["candidate"],
        ),
    )
