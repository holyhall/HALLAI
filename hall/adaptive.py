"""Local Night Adaptive executor; all market inputs are sealed development views."""

import json
import platform
import shutil
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import adaptive_policy as policy
from . import (
    adaptive_report,
    futures,
    resources,
    store,
)
from . import campaign_data as cd
from . import campaign_trials as ct
from .campaign import Halt, folder, read_or, version
from .trial_metrics import fingerprint


class Deadline(Exception):
    pass


def market_view(short, until=policy.SEALED_AT):
    if until > policy.SEALED_AT:
        raise ValueError("Запрошен закрытый holdout")
    m = store.read(futures.root() / "snapshots" / policy.SNAPSHOT / "manifest.json")
    original = {k: v for k, v in m.items() if k != "id"}
    if (
        m["id"] != policy.SNAPSHOT
        or store.digest(json.dumps(original, sort_keys=True).encode())[:24]
        != policy.SNAPSHOT
    ):
        raise cd.DataIntegrityError("Нарушена идентичность закреплённого снимка")
    end = min(until, m["first"] + 30 * 86400) if short else until
    view = {
        **m,
        "research_until": end,
        "parts": [p for p in m["parts"] if p["first"] < end],
    }
    n = len(cd.series(view, "klines", end, ["time"])["time"])
    b, x, y, names = cd.build_period(view, end, n, end)
    if len(x) != n or b["time"][-1] >= end:
        raise cd.DataIntegrityError("Нарушена граница development")
    return view, b, x, y, names


def columns(names, scheme):
    aux = ("markPrice", "indexPrice", "fundingRate", "metrics")

    def group(n):
        if n.startswith(aux):
            return "no-derivatives"
        if n.startswith(("body_5m", "body_15m", "body_60m", "valid_")):
            return "no-multiframe"
        if n in ("volatility_16", "range_bps"):
            return "no-volatility"
        if n in (
            "return_bps",
            "body_bps",
            "momentum_8",
            "ma_dev_16",
            "volume_z_16",
            "volume_constant",
        ):
            return "no-price"
        return "calendar"

    return [i for i, n in enumerate(names) if group(n) != scheme]


def fold_bounds(count):
    tail = np.linspace(0.49, 1, count + 1)
    from itertools import pairwise

    return [(0.36, 0.49), *pairwise(tail)]


def code_signature():
    base = Path(__file__).parent
    return fingerprint({p.name: futures.filehash(p) for p in sorted(base.glob("*.py"))})


def execute_adaptive(job, cfg):
    import torch

    from . import research_memory

    dest = folder(job)
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "progress.json"
    clockfile = dest / "clock.json"
    initial = read_or(file, {})
    clock = store.read(clockfile)
    deadline = clock["deadline"]
    monotonic_end = time.monotonic() + max(0, deadline - time.time())

    def remaining():
        return max(0.0, min(deadline - time.time(), monotonic_end - time.monotonic()))

    last = 0.0

    def tick():
        nonlocal last
        if (dest / "interrupt.json").exists():
            raise Halt(store.read(dest / "interrupt.json")["reason"])
        if remaining() <= min(6.0, cfg["total_seconds"] * 0.012):
            raise Deadline
        now = time.monotonic()
        if now - last >= 1:
            (dest / "pulse").touch()
            last = now

    audit_path = (
        Path(__file__).resolve().parents[1]
        / "docs/analysis/night-5d0e57ad0a044426.json"
    )
    planfile = dest / "plan.json"
    if planfile.exists():
        plan = store.read(planfile)
        if plan["implementation"] != code_signature():
            raise ValueError(
                "Версия реализации изменилась; checkpoint и план сохранены"
            )
    else:
        from importlib.metadata import version as package_version

        audit = store.read(audit_path)
        plan = policy.design(
            cfg,
            version(),
            audit if cfg.get("use_memory", True) else {**audit, "summary": {}},
        )
        plan.update(
            wall_seconds=cfg["total_seconds"],
            implementation=code_signature(),
            audit_sha=futures.filehash(audit_path),
            environment={
                "python": sys.version,
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "os": platform.platform(),
                "packages": {
                    name: package_version(name)
                    for name in (
                        "numpy",
                        "pyarrow",
                        "scikit-learn",
                        "lightgbm",
                        "joblib",
                    )
                },
                "requirements_sha256": futures.filehash(
                    audit_path.parents[2] / "requirements.lock"
                ),
                "resource_budget": resources.budget().model_dump(),
            },
            execution={
                k: cfg[k] for k in ("fee_bps", "spread_bps", "delay_s", "threshold_bps")
            },
        )
        plan["continuous"] = cfg["profile"] == "Continuous Adaptive"
        plan["exploration"] = cfg.get("exploration", 0.30)
        defaults = {
            "virtual_balance": 10000,
            "position_size": 100,
            "max_exposure": None,
            "max_drawdown": None,
            "max_loss": None,
            "slippage_bps": 0,
            "funding_bps_day": None,
            "auto_thresholds": True,
            "min_trades": 10,
        }
        plan["execution"].update(
            {
                k: cfg.get(k, v)
                for k, v in defaults.items()
                if "research_mode" in plan or cfg.get(k, v) != v
            }
        )
        plan["memory_records"] = research_memory.sync(exclude=job)
        plan["memory"] = (
            research_memory.prior(plan) if cfg.get("use_memory", True) else []
        )
        # Historical implementations inform priorities; only identical implementations
        # can replace a measured screening trial. Rebuild IDs under the new git version.
        remembered = {}
        for record in plan["memory"]:
            sp = record["spec"]
            if record["exact"]:
                identity = policy.spec(
                    plan,
                    sp["family"],
                    sp["variant"],
                    sp["level"],
                    sp["fold"],
                    sp["seed"],
                    sp["phase"],
                    horizon=sp.get("horizon", 300),
                )["id"]
                remembered[identity] = {**record, "task": identity}
        plan["remembered_ids"] = list(remembered)
        plan["prior_rows"] = [
            record for record in remembered.values() if record["fold"] == 0
        ]
        plan["prior_confirmation_ids"] = [
            key for key, record in remembered.items() if record["fold"] != 0
        ]
        if plan["memory"] and "research_mode" not in plan:

            def priority(k):
                scores = [
                    r["skill"]
                    for r in plan["memory"]
                    if r["spec"]["family"] == k
                    and r["spec"]["phase"] == "screening"
                    and r["skill"] is not None
                ]
                return (
                    k not in policy.BASELINES,
                    -(sum(scores) / len(scores) if scores else -1),
                )

            plan["families"].sort(key=priority)
        store.save(planfile, plan)
    state = (initial if initial.get("policy_version") else None) or {
        "id": job,
        "config": cfg,
        "code": plan["code"],
        "holdout": "locked",
        "holdout_start": policy.SEALED_AT,
        "snapshot": policy.SNAPSHOT,
        "stages": {},
        "stage": "verify",
        "tasks": {},
        "results": [],
        "errors": [],
        "decisions": [],
        "accesses": [],
        "pruned": [],
        "active": None,
        "live": {},
        "seeds": plan["seeds"],
        "feature_version": cd.FEATURE_VERSION,
        "policy_version": plan["version"],
    }
    state["memory_summary"] = {
        "indexed": plan.get("memory_records", 0),
        "matched": len(plan.get("memory", [])),
        "reused": len(plan.get("prior_rows", [])),
        "previous_confirmation": len(plan.get("prior_confirmation_ids", [])),
    }
    state.pop("stop_reason", None)
    state.pop("stopped_at", None)

    def save():
        state["updated"] = time.time()
        store.save(file, state)

    def stage(name):
        prev = state.get("stage")
        if prev != name and prev in state["stages"]:
            state["stages"][prev].update(status="completed", ended=time.time())
            adaptive_report.export(job, state, prev)
        state["stage"] = name
        state["stages"].setdefault(name, {"started": time.time()}).update(
            status="running"
        )
        store.atomic(dest / "stage.txt", name.encode())
        save()

    def trace(kind, body):
        store.emit(job, kind, body)
        if kind in ("epoch", "checkpoint", "resume"):
            state["live"] = {**state.get("live", {}), **body}
            if kind == "epoch" and state.get("active"):
                rec = state["tasks"][state["active"]]
                if body["validation_loss"] <= rec.get("best_loss", float("inf")):
                    rec.update(
                        best_loss=body["validation_loss"], best_epoch=body["epoch"]
                    )
            save()
        tick()

    try:
        tick()
        if not state["stages"]:
            stage("verify")
        limits = resources.budget()
        if (
            shutil.disk_usage(store.ROOT).free < (limits.reserve_gib + 0.15) * 2**30
            or resources.footprint() > (limits.storage_gib - 0.15) * 2**30
        ):
            raise OSError(
                "Недостаточно места с учётом резерва для checkpoint и отчётов"
            )
        ts = time.monotonic()
        m, b, x, y, names = market_view(plan["short"])
        state.update(
            quality={
                "rows": len(x),
                "first": int(b["time"][0]),
                "last": int(b["time"][-1]),
                "missing_minutes": int(np.sum(np.diff(b["time"]) // 60 - 1)),
                "archives": len(m["parts"]),
                "unpublished_tail_minutes": 0,
                "attribution": m["attribution"],
                "source_rows": m["rows"],
                "feature_availability": {
                    name: float(x[:, i].mean())
                    for i, name in enumerate(names)
                    if name.endswith("_valid") or name.startswith("valid_")
                },
            },
            features=names,
        )
        state.setdefault("preparation_seconds", []).append(time.monotonic() - ts)
        bounds = fold_bounds(len(plan["confirm_folds"]))

        @lru_cache(maxsize=4)
        def targets(horizon):
            return y if horizon == 300 else cd.target(b, horizon)

        @lru_cache(maxsize=1)
        def sample(f, cap, scheme, w, recent, horizon=300):
            ix = columns(names, scheme)
            data = x if len(ix) == len(names) else np.ascontiguousarray(x[:, ix])
            result = cd.sample(
                b,
                data,
                targets(horizon),
                f,
                train_cap=cap,
                inner_cap=plan["inner"][int(f > 0)],
                outer_cap=plan["outer"][int(f > 0)],
                window=w,
                eval_window=64,
                recent=recent,
                bounds=bounds,
                horizon=horizon,
            )
            return result, [names[i] for i in ix]

        if "folds" not in state:
            stage("preprocess")
            state["folds"] = []
            for f in range(1 + len(plan["confirm_folds"])):
                s, _ = sample(f, plan["limits"][0], "all", 32, False)
                state["folds"].append(
                    {
                        "fold": f,
                        "bounds": s.bounds,
                        "counts": {k: len(v) for k, v in s.splits.items()},
                        "times": {
                            k: [
                                int(b["available_at"][v[0]]),
                                int(b["available_at"][v[-1]]),
                            ]
                            for k, v in s.splits.items()
                        },
                        "target_abs_bps": float(
                            np.abs(s.y[s.splits["evaluation"]]).mean()
                        ),
                    }
                )
                tick()
            save()
        if "benchmark" not in state:
            stage("benchmark")
            configs = [
                {"model": m_, "width": w, "lr": lr}
                for k, (m_, w, lr) in policy.BASE.items()
                if k in plan["families"] and m_.startswith("HALL")
            ]
            state["benchmark"] = ct.benchmark(
                sample(0, plan["limits"][0], "all", 32, False)[0],
                m,
                tick,
                configs,
                dest,
                adaptive=True,
            )
            save()
        bench = state["benchmark"]
        clock = store.read(clockfile)

        def estimate(sp):
            n = min(sp["cap"], state["folds"][sp["fold"]]["bounds"]["train"][1])
            neural = sp["model"].startswith("HALL")
            probe = bench.get("by_model", {}).get(f"{sp['model']}-{sp['width']}")
            rate = probe["samples_s"] if probe else 8000
            same = [
                r
                for r in state["results"]
                if r["model"] == sp["model"]
                and (not neural or r["width"] == sp["width"])
            ]
            measured = [
                r["timings"]["fit"]
                / max(1, r["context"]["train_windows"] * r.get("epochs", 1))
                for r in same
            ]
            cost_per = (
                float(np.median(measured))
                if measured
                else (1 / rate if neural else 0.000015)
            )
            fit = cost_per * n * (sp["epochs"] if neural else 1) * (sp["window"] / 32)
            replay = plan["outer"][int(sp["fold"] > 0)] * max(
                [0.00009]
                + [
                    (r["timings"]["replay"] + r["timings"]["predict"]) / r["rows"]
                    for r in same
                ]
            )
            return [
                max(0.2, fit * 0.45 + replay),
                max(0.5, fit * 1.35 + replay * 1.4 + 0.6),
            ]

        while True:
            tick()
            pending = state.get("pending")
            if pending is None:
                if plan.get("version") == "adaptive-ensemble/1":
                    from .ensemble import advance

                    advance(
                        dest,
                        state,
                        b,
                        targets,
                        cfg,
                        remaining,
                        tick,
                        save,
                        [
                            r["ensemble_source"]
                            for r in plan.get("memory", [])
                            if r["exact"] and "ensemble_source" in r
                        ],
                    )
                consumed = set(state["tasks"])
                selection, reason = policy.proposal(
                    {**plan, "wall_seconds": clock["limit"]},
                    [*plan.get("prior_rows", []), *state["results"]],
                    consumed,
                    remaining(),
                    estimate,
                    len(state["accesses"]),
                )
                if selection is None:
                    state["budget_at_stop"] = {
                        "remaining_s": remaining(),
                        "selection_count": len(consumed),
                        "evaluation_count": len(state["accesses"]),
                        "reserve_fraction": plan["reserve_fraction"],
                    }
                    save()
                    return adaptive_report.terminal(job, cfg, reason)
                sp = selection["spec"]
                pending = dict(
                    **selection,
                    number=len(state["decisions"]) + 1,
                    at=time.time(),
                    objective=plan["objective"],
                )
                if sp["phase"] != "screening":
                    pruned = {r["task"] for r in state["pruned"]}
                    for r in state["results"]:
                        if (
                            r["scope"] == "screening"
                            and r["spec"]["family"] not in ("Zero", "Momentum")
                            and r["task"] not in selection["screened_in"]
                            and r["task"] not in pruned
                        ):
                            state["pruned"].append(
                                {
                                    "task": r["task"],
                                    "reason": "За пределами текущего отбора",
                                    "skill": r["skill"],
                                }
                            )
                state["decisions"].append(pending)
                state["pending"] = pending
                state["tasks"][sp["id"]] = {
                    "status": "queued",
                    "attempts": 0,
                    "spec": sp,
                }
                store.emit(job, "decision", pending)
                save()
            sp = pending["spec"]
            key = sp["id"]
            rec = state["tasks"][key]
            phase = sp["phase"]
            display = (
                "walk-forward"
                if phase == "confirmation"
                else "baseline"
                if sp["family"] in policy.BASELINES and phase == "screening"
                else "screening"
            )
            if state["stage"] != display:
                stage(display)
            result_path = dest / "trials" / key / "result.json"
            if result_path.exists():
                row = store.read(result_path)
            else:
                if (rec["attempts"] >= 2 and rec["status"] != "running") or len(
                    state["accesses"]
                ) >= plan["max_evaluation_requests"]:
                    rec.update(status="failed", ended=time.time())
                    state.update(pending=None, active=None, live={}, queue=[])
                    save()
                    continue
                state.update(active=key, live={}, queue=[key])
                rec.update(
                    status="running",
                    attempts=rec["attempts"] + int(rec.get("status") != "running"),
                    started=rec.get("started", time.time()),
                )
                save()
                adaptive_report.export(job, state, display)
                free = shutil.disk_usage(store.ROOT).free / 2**30
                if (
                    free < limits.reserve_gib + 0.15
                    or resources.footprint() / 2**30 > limits.storage_gib - 0.15
                ):
                    raise OSError("Достигнут резерв диска перед trial")
                s, selected_names = sample(
                    sp["fold"],
                    sp["cap"],
                    sp["features"],
                    sp["window"],
                    sp["recent"],
                    sp.get("horizon", 300),
                )
                probe = bench.get("by_model", {}).get(
                    f"{sp['model']}-{sp['width']}", bench
                )
                c = ct.AdaptiveTrain(
                    dataset=m["id"],
                    model="Zero" if sp["model"] == "Momentum" else sp["model"],
                    horizons=[sp.get("horizon", 300)],
                    **{
                        k: sp[k]
                        for k in (
                            "width",
                            "lr",
                            "window",
                            "seed",
                            "fold",
                            "epochs",
                            "weight_decay",
                            "dropout",
                            "min_child",
                            "leaves",
                            "alpha",
                        )
                    },
                    patience=3 if sp["level"] < 2 else 6,
                    batch=probe["batch"],
                    max_seconds=28800,
                )

                def begin(
                    meta, c=c, pending=pending, sp=sp, selected_names=selected_names
                ):
                    state["live"] = {
                        **meta,
                        "epochs": c.epochs,
                        "batch": c.batch,
                        "lr": c.lr,
                        "estimated_s": pending["estimate"],
                    }
                    if sp["model"].startswith("HALL"):
                        from .neural import Network

                        with torch.device("meta"):
                            state["live"]["parameters"] = sum(
                                v.numel()
                                for v in Network(c, len(selected_names)).parameters()
                            )
                    save()

                def access(meta, key=key):
                    tick()
                    state["accesses"].append(
                        {
                            "task": key,
                            "protocol": meta["evaluation_protocol"],
                            "at": time.time(),
                        }
                    )
                    save()

                ts = time.monotonic()
                try:
                    row = ct.trial(
                        result_path.parent,
                        m,
                        b,
                        s,
                        selected_names,
                        {
                            "model": sp["model"],
                            "key": sp["candidate"],
                            "width": sp["width"],
                            "lr": sp["lr"],
                        },
                        sp["fold"],
                        sp["seed"],
                        cfg,
                        c.batch,
                        trace,
                        tick,
                        training=c,
                        phase=phase,
                        begin=begin,
                        on_eval=access,
                    )
                    row.update(
                        task=key,
                        spec=sp,
                        code=plan["code"],
                        seconds=time.monotonic() - ts,
                    )
                    if plan.get("version") == "adaptive-ensemble/1":
                        parent = next(
                            (r for r in state["results"] if r["task"] == sp["parent"]),
                            None,
                        )
                        if parent is not None:
                            comparable = (
                                parent["context"]["evaluation_protocol"]
                                == row["context"]["evaluation_protocol"]
                            )
                            row["promotion_comparison"] = {
                                "parent": parent["task"],
                                "evaluation_comparable": comparable,
                                "skill_before": parent["skill"],
                                "skill_after": row["skill"],
                                "net_before": parent["finance"]["net"],
                                "net_after": row["finance"]["net"],
                                "windows_before": parent["context"]["train_windows"],
                                "windows_after": row["context"]["train_windows"],
                                "fit": "fresh",
                                "checkpoint": key,
                            }
                    row["registry_status"] = (
                        "baseline"
                        if sp["family"] in policy.BASELINES and sp["variant"] == "base"
                        else "rejected"
                        if not policy.eligible(row, plan)
                        else "candidate"
                        if phase == "confirmation"
                        else "experimental"
                    )
                    store.save(result_path, row)
                except (Halt, Deadline):
                    rec["attempts"] = max(0, rec["attempts"] - 1)
                    rec["status"] = "partial"
                    save()
                    raise
                except (OSError, MemoryError):
                    raise
                except Exception as exc:  # noqa: BLE001 - individual model failure is recoverable
                    rec["status"] = "retry"
                    rec["error"] = str(exc)
                    state["errors"].append(
                        {"task": key, "message": str(exc), "attempt": rec["attempts"]}
                    )
                    save()
                    continue
            if not any(r["task"] == key for r in state["results"]):
                state["results"].append(row)
            if "memory_records" in plan:
                with store.db() as db:
                    research_memory.record_trial(db, job, plan, row)
            rec.update(status="completed", ended=time.time())
            if (
                sp["fold"] == 0
                and sp["family"] not in ("Zero", "Momentum")
                and not policy.eligible(row, plan)
            ):
                state["pruned"].append(
                    {
                        "task": key,
                        "reason": "Результат ниже допуска текущего протокола",
                        "skill": row["skill"],
                    }
                )
            state.update(active=None, pending=None, live={}, queue=[])
            save()
            adaptive_report.export(job, state, display)
    except (OSError, MemoryError, cd.DataIntegrityError) as exc:
        return adaptive_report.terminal(job, cfg, "safety_stop", str(exc))
    except Deadline:
        return adaptive_report.terminal(job, cfg, "deadline")
