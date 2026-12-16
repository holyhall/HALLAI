"""Finite hypothesis space and deterministic resource allocation on development only."""

from .trial_metrics import fingerprint

SNAPSHOT = "16ee01caa6e05f67ad8cd44f"
SEALED_AT = 1773701280
PROFILES = {
    "Night Adaptive": 21600,
    "Adaptive Smoke": 1800,
    "Adaptive 12h": 43200,
    "Adaptive 24h": 86400,
    "Adaptive Custom": None,
    "Continuous Adaptive": None,
}
VERSION = "adaptive-mae/1"
PROFIT_VERSION = "adaptive-profit/1"
BASELINES = ("Zero", "Momentum", "Ridge", "LightGBM")
REFINEMENTS = {
    "volume": "Расширить равномерное покрытие train при прежнем лимите эпох",
    "recent": "Сравнить недавнюю историю с распределённой выборкой",
    "no-derivatives": "Проверить вклад funding, mark, index и OI",
    "no-multiframe": "Проверить вклад закрытых старших интервалов",
    "no-volatility": "Проверить вклад признаков диапазона и волатильности",
    "no-price": "Проверить вклад минутных OHLCV и доходностей",
    "learning-rate": "Проверить меньший шаг AdamW при одинаковом числе окон и эпох",
    "regularization": "Проверить регуляризацию модели",
    "lookback": "Увеличить последовательность с 32 до 64 минут",
    "longer": "Проверить устойчивость при большем объёме и длительности обучения",
}
BASE = {
    "Zero": ("Zero", 0, 0.0),
    "Momentum": ("Momentum", 0, 0.0),
    "Ridge": ("Ridge", 0, 0.0),
    "LightGBM": ("LightGBM", 0, 0.0),
    "GRU96": ("HALL-GRU", 96, 1 / 3000),
    "Transformer80": ("HALL-Transformer", 80, 0.0006),
    "TCN64": ("HALL-TCN", 64, 0.001),
    "TCN144": ("HALL-TCN", 144, 0.0006),
    "TCN200": ("HALL-TCN", 200, 0.0004),
}


def design(cfg, code, audit):
    short = cfg["profile"] == "Adaptive Smoke" or (
        cfg["profile"] in ("Adaptive Custom", "Continuous Adaptive")
        and (
            cfg.get("development_scope") == "month"
            or (
                cfg.get("development_scope", "auto") == "auto"
                and cfg["compute_seconds"] <= 1800
            )
        )
    )
    families = [
        k for k, (m, _, _) in BASE.items() if m in cfg["models"] or m in BASELINES
    ]
    prior = audit["summary"]

    def prior_skill(k):
        tag = BASE[k][0]
        return max(
            (v["mean"] for n, v in prior.items() if n.startswith(tag)), default=-1
        )

    families = sorted(
        families,
        key=lambda k: (k not in BASELINES, -prior_skill(k), list(BASE).index(k)),
    )
    mode = cfg.get("research_mode", "prediction")
    plan = {
        "version": VERSION,
        "snapshot": SNAPSHOT,
        "sealed_at": SEALED_AT,
        "code": code,
        "short": short,
        "families": families,
        "horizon": 300,
        "objective": "paired MAE skill vs Zero",
        "seeds": [42, 137, 271],
        "confirm_folds": list(range(1, cfg["fold_count"] + 1)),
        "limits": [1024, 4096, 8192, 16384]
        if short
        else [49152, 196608, 491520, 1048576],
        "epochs": [3, 6, 12, 20] if short else [6, 16, 30, 50],
        "inner": [256, 1024] if short else [4096, 16384],
        "outer": [512, 2048] if short else [32768, 65536],
        "max_trials": cfg["max_trials"],
        "reserve_fraction": cfg["reserve_fraction"],
        "search_space": REFINEMENTS,
        "prior_campaign": audit["campaign"],
        "prior_skill": {k: prior_skill(k) for k in families},
        "policy": "До трёх разных семейств проходят первый отбор. Порог перспективности skill >= -2% или верхняя граница парного CI >= 0. При близости 0,1 п.п. предпочтительна меньшая стоимость. В подтверждение проходят до двух конфигураций с общей максимальной завершённой fidelity. Резерв используется для подтверждения и отчёта. Ранги сравниваются внутри одного протокола и fidelity.",
        "primary_baseline": "Zero",
        "finance_baseline": "no-trade",
        "secondary": ["RMSE", "direction ±1 bps", "net", "stress_net"],
        "max_evaluation_requests": cfg["max_trials"] * 2,
        "prior_verdict": "Преимущество не подтверждено",
    }
    if mode != "prediction":
        plan.update(
            version=PROFIT_VERSION if mode == "profit" else "adaptive-balanced/1",
            objective="Чистая доходность и устойчивость к двойным издержкам"
            if mode == "profit"
            else "Чистая доходность, стресс и paired MAE skill",
            policy="Внутренняя калибровка решений, ограниченный поиск, замороженные development-фолды",
            research_mode=mode,
            horizons=cfg["horizons"],
            plateau_trials=cfg["plateau_trials"],
            min_trades=cfg["min_trades"],
            max_drawdown=cfg.get("max_drawdown") or 0.1,
            families=[k for k in BASE if k in families],
        )
    if mode in ("intelligence", "ensemble"):
        plan.update(
            version="adaptive-intelligence/1",
            objective="Раздельная прогнозная и экономическая проверка",
            policy="Разведка Shadow и два пути продвижения. Финальный holdout закрыт.",
            predictive_budget=cfg["predictive_budget"],
            judge=cfg["judge"],
            shadow=cfg["shadow"],
            accumulator=cfg["accumulator"],
            meta=cfg["meta"],
            calibration_windows=cfg["calibration_windows"],
            shadow_windows=cfg["shadow_windows"],
        )
        if not short:
            plan["inner"] = [cfg["calibration_windows"]] * 2
    if mode == "ensemble":
        plan.update(
            version="adaptive-ensemble/1",
            objective="Одиночные модели, ансамбли и решения после расходов",
            **{
                name: cfg[name]
                for name in (
                    "ensemble_mode",
                    "ensemble_size",
                    "ensemble_methods",
                    "research_budget",
                    "deep_candidates",
                    "accumulator_memory",
                )
            },
        )
    return plan


def spec(
    plan,
    family,
    variant="base",
    level=0,
    fold=0,
    seed=42,
    phase="screening",
    parent=None,
    horizon=300,
):
    model, width, lr = BASE[family]
    epochs = plan["epochs"][level]
    if variant == "volume" and level == 1:
        epochs = plan["epochs"][0]
    features = variant if variant.startswith("no-") else "all"
    config = {
        "family": family,
        "model": model,
        "width": width or 64,
        "lr": lr * 0.4 if variant == "learning-rate" else lr or 0.001,
        "window": 64 if variant == "lookback" else 32,
        "weight_decay": 0.05 if variant == "regularization" else 0.01,
        "dropout": 0.2 if variant == "regularization" else 0.1,
        "leaves": 7 if variant == "regularization" else 15,
        "min_child": 150 if variant == "regularization" else 20,
        "alpha": 100 if variant == "regularization" else 10,
        "features": features,
        "recent": variant == "recent",
        "cap": plan["limits"][level],
        "epochs": epochs,
        "fold": fold,
        "seed": seed,
        "variant": variant,
        "level": level,
        "phase": phase,
    }
    if variant.startswith("search-"):
        # Deterministic low-discrepancy sweep; the variant reconstructs the finalist exactly.
        n = int(variant.split("-")[1])
        u = n * 0.618033988749895 % 1
        v = n * 0.414213562373095 % 1
        if model == "LightGBM":
            config.update(leaves=3 + int(61 * u), min_child=10 + int(480 * v))
        elif model == "Ridge":
            config["alpha"] = round(10 ** (-2 + 5 * u), 6)
        else:
            config.update(
                lr=round(lr * 2 ** (4 * u - 2), 8), dropout=round(0.05 + 0.35 * v, 4)
            )
    if "research_mode" in plan:
        config["horizon"] = horizon
    if plan["version"] == "adaptive-ensemble/1":
        config["validation_level"] = (
            3 if fold == plan["confirm_folds"][-1] else 2 if fold else min(level, 1)
        )
    identity = fingerprint(
        [
            plan["version"],
            plan["code"],
            plan["snapshot"],
            plan["confirm_folds"],
            plan["short"],
            plan["inner"],
            plan["outer"],
            {k: v for k, v in config.items() if k not in ("phase", "level", "variant")},
        ]
    )
    return dict(
        **config,
        id=identity,
        parent=parent,
        candidate=family
        + "/"
        + variant
        + (f" · {horizon // 60} мин" if "research_mode" in plan else ""),
        hypothesis=REFINEMENTS.get(
            variant, "Сравнить " + family + " с Zero на согласованном блоке"
        ),
    )


def eligible(row, plan=None):
    if plan and "research_mode" in plan:
        from .profit_policy import viable

        return viable(row, plan)
    return row["skill"] is not None and (
        row["skill"] >= -0.02 or (row.get("skill_ci") or [-1, -1])[1] >= 0
    )


def rank(rows, different_family=False):
    ranked = sorted(
        (r for r in rows if r.get("skill") is not None),
        key=lambda r: (-round(r["skill"] * 1000), r["seconds"], r["task"]),
    )
    out = []
    seen = set()
    for r in ranked:
        key = r["spec"]["model"] if different_family else r["candidate"]
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def proposal(plan, rows, attempted, remaining, estimate, accesses=0):
    """Select one admissible child. Failed and pruned tasks remain consumed."""
    if (
        len(attempted) >= plan["max_trials"]
        or accesses >= plan["max_evaluation_requests"]
    ):
        return None, "trial_limit"
    if remaining <= 0:
        return None, "budget_exhausted"
    if "research_mode" in plan:
        from .profit_policy import proposal as profit_proposal

        return profit_proposal(plan, rows, attempted, remaining, estimate)
    selected = [
        r
        for r in rows
        if r["fold"] == 0 and r["spec"]["family"] not in ("Zero", "Momentum")
    ]
    screened = rank(
        [r for r in selected if r["spec"]["phase"] == "screening" and eligible(r)], True
    )[:3]
    stages = []

    def add(s, reason, evidence=None):
        stages.append((s, reason, evidence))

    for k in plan["families"]:
        add(
            spec(plan, k),
            "Исходная проверка из ограниченного пространства",
            plan["prior_skill"][k],
        )
    # Each variation has a measured same-family parent. Volume is measured separately.
    for variant in [
        "volume",
        "recent",
        "regularization",
        "learning-rate",
        "no-derivatives",
        "no-multiframe",
        "no-volatility",
        "no-price",
        "lookback",
    ]:
        for r in screened:
            k = r["spec"]["family"]
            if variant in ("lookback", "learning-rate") and not BASE[k][0].startswith(
                "HALL"
            ):
                continue
            add(
                spec(
                    plan,
                    k,
                    variant,
                    int(variant == "volume"),
                    phase="refinement",
                    parent=r["task"],
                ),
                REFINEMENTS[variant],
                r["skill"],
            )
    variants = [
        r for r in selected if r["spec"]["phase"] == "refinement" and eligible(r)
    ]
    # Only refine variants that held their family's baseline within the paired uncertainty.
    bases = {r["spec"]["family"]: r for r in screened}
    supported = [
        r
        for r in variants
        if r["skill"] >= bases.get(r["spec"]["family"], r)["skill"] - 0.002
    ]
    for r in rank(supported, True)[:2]:
        add(
            spec(
                plan,
                r["spec"]["family"],
                r["spec"]["variant"],
                2,
                phase="scale",
                parent=r["task"],
            ),
            "Проверка роста train на перспективной ветви",
            r["skill"],
        )
    for r in [r for r in selected if r["spec"]["phase"] == "scale" and r["skill"] > 0]:
        add(
            spec(
                plan,
                r["spec"]["family"],
                r["spec"]["variant"],
                3,
                phase="scale-final",
                parent=r["task"],
            ),
            "Положительный skill при увеличении train; проверить следующий объём",
            r["skill"],
        )
    # Freeze finalists once confirmation has started; no outer score influences selection.
    evidence = [r for r in selected if eligible(r)]
    advanced = [r for r in evidence if r["spec"]["phase"] in ("scale", "scale-final")]
    pool = advanced or supported or evidence
    if pool:
        level = max(r["spec"]["level"] for r in pool)
        finalists = rank([r for r in pool if r["spec"]["level"] == level], True)[:2]
    else:
        finalists = []
    confirmation = []
    for f in plan["confirm_folds"]:
        for k in BASELINES:
            confirmation.append(
                (
                    spec(plan, k, fold=f, phase="confirmation"),
                    "Опорная модель на расширенном внешнем окне",
                    None,
                )
            )
    for seed in plan["seeds"]:
        for f in plan["confirm_folds"]:
            for r in finalists:
                s = r["spec"]
                if s["family"] in BASELINES and (
                    seed != 42 or (s["level"] == 0 and s["variant"] == "base")
                ):
                    continue
                confirmation.append(
                    (
                        spec(
                            plan,
                            s["family"],
                            s["variant"],
                            s["level"],
                            f,
                            seed,
                            "confirmation",
                            r["task"],
                        ),
                        "Проверка замороженного кандидата на отдельном фолде и seed",
                        r["skill"],
                    )
                )
    if plan.get("continuous"):
        history = plan.get("memory", [])
        observations = [
            r
            for r in [*[r for r in history if not r["exact"]], *selected]
            if r["skill"] is not None and r["spec"]["level"] == 0
        ]
        families = [k for k in plan["families"] if k not in ("Momentum", "Zero")]
        counts = {
            k: sum(
                r["spec"]["family"] == k and r["spec"]["variant"].startswith("search-")
                for r in observations
            )
            for k in families
        }
        quality = {
            k: [r["skill"] for r in observations if r["spec"]["family"] == k]
            for k in families
        }
        explore = ((sum(counts.values()) + 1) * 0.618033988749895 % 1) < plan[
            "exploration"
        ]

        def priority(k):
            avg = sum(quality[k]) / len(quality[k]) if quality[k] else -1
            return (counts[k], -avg, k) if explore else (-avg, counts[k], k)

        for k in sorted(families, key=priority):
            previous = [r for r in observations if r["spec"]["family"] == k]
            if counts[k] >= 12:
                continue
            tried = [
                int(r["spec"]["variant"].split("-")[1])
                for r in previous
                if r["spec"]["variant"].startswith("search-") and r.get("exact", True)
            ]
            first = max(tried, default=0) + 1
            parent = max(previous, key=lambda r: r["skill"], default=None)
            for n in range(first, first + 512):
                candidate = spec(
                    plan,
                    k,
                    f"search-{n}",
                    phase="refinement",
                    parent=parent["task"] if parent else None,
                )
                if candidate["id"] not in attempted:
                    break
            else:
                continue
            add(
                candidate,
                "Исследование альтернатив"
                if explore
                else "Развитие семейства по среднему screening skill",
                parent["skill"] if parent else None,
            )
    budget = plan["wall_seconds"]
    in_confirm = any(r["spec"]["phase"] == "confirmation" for r in rows) or any(
        s["id"] in attempted for s, _, _ in confirmation
    )
    reserve = budget * plan["reserve_fraction"]
    reserve_report = min(60, max(4, budget * 0.012))
    declined = False
    if plan.get("continuous") and len(attempted) >= max(
        len(plan["families"]), plan["max_trials"] - len(confirmation)
    ):
        in_confirm = True
    remembered = set(plan.get("remembered_ids", []))
    for s, why, ev in ([] if in_confirm else stages) + confirmation:
        if s["id"] in attempted or (
            s["phase"] != "confirmation" and s["id"] in remembered
        ):
            continue
        if (
            s["phase"] == "confirmation"
            and not selected
            and not all(spec(plan, k)["id"] in attempted for k in plan["families"])
        ):
            continue
        lo, hi = estimate(s)
        runway = remaining - (
            reserve_report if s["phase"] == "confirmation" else reserve
        )
        if hi > runway:
            declined = True
            continue
        return {
            "spec": s,
            "reason": why,
            "evidence_skill": ev,
            "screened_in": [r["task"] for r in screened],
            "finalists": [r["task"] for r in finalists]
            if s["phase"] == "confirmation"
            else [],
            "estimate": [lo, hi],
            "remaining": remaining,
        }, "selected"
    return (
        None,
        "budget_exhausted"
        if declined or remaining < reserve_report
        else "exhausted_search_space",
    )
