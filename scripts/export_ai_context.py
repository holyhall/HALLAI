"""Единый development-снимок HALLAI для внешнего анализа."""

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

import numpy as np

from hall import adaptive_report, profit_policy, store
from hall.adaptive_policy import SEALED_AT
from hall.campaign import Campaign, folder, version
from hall.prediction_artifacts import read_meta, read_prediction

DOCS = Path(__file__).resolve().parents[1] / "docs" / "ai_context"
MAX_ZIP = 512 * 1024**2


class ExportTooLarge(ValueError):
    pass


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode()


def csv_bytes(rows, fields):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: json.dumps(v, ensure_ascii=False)
                if isinstance(v, (list, dict))
                else v
                for k, v in row.items()
            }
        )
    return out.getvalue().encode("utf-8-sig")


def counts(values, key):
    return [{key: name, "trials": n} for name, n in sorted(Counter(values).items())]


def observations(rows, plan, earlier):
    records = defaultdict(list)
    plateaus = defaultdict(list)
    financial = "research_mode" in plan
    gain = 0.0001 if financial else 0.001
    for row in rows:
        protocol = row.get("evaluation_protocol")
        if row["fold"] != 0 or not protocol:
            continue
        if financial and row["net"] is not None:
            value = profit_policy.quality(row, plan)[1]
        elif not financial and row.get("skill") is not None:
            value = row["skill"]
        else:
            continue
        records[protocol, row["level"]].append((row["task"], value))
        if row["level"] == 0:
            plateaus[row["family"], row["horizon"], protocol].append(value)
    changes = []
    for (protocol, level), scores in records.items():
        old = max((v for task, v in scores if task in earlier), default=None)
        new = max((v for task, v in scores if task not in earlier), default=None)
        if old is not None and new is not None and new > old:
            changes.append(
                {
                    "evaluation_protocol": protocol,
                    "level": level,
                    "old": old,
                    "new": new,
                }
            )
    stagnant = []
    for (family, horizon, protocol), values in plateaus.items():
        high, stale = values[0], 0
        for value in values[1:]:
            if value > high + gain:
                high, stale = value, 0
            else:
                stale += 1
        stagnant.append(
            {
                "family": family,
                "horizon": horizon,
                "evaluation_protocol": protocol,
                "trials_without_material_gain": stale,
                "threshold": gain,
                "at_plateau_limit": financial and stale >= plan["plateau_trials"],
            }
        )
    return changes, stagnant


def snapshot(campaign, state, plan, created, previous=None):
    if state.get("holdout") != "locked" or state.get("id") != campaign:
        raise ValueError("Экспорт требует development-состояние с закрытым holdout")
    rows = [r for r in state["results"] if r.get("scope") != "holdout"]
    if len(rows) != len(state["results"]) or len({r["task"] for r in rows}) != len(
        rows
    ):
        raise ValueError("Повтор trial или результат за пределами development")
    meta = {
        "campaign_id": campaign,
        "created_utc": created.isoformat(),
        "campaign_git_commit": state["code"],
        "exporter_git_commit": version(),
        "protocol": state.get("policy_version", plan["version"]),
        "dataset": state["snapshot"],
        "feature_version": state.get("feature_version"),
        "trial_count": len(rows),
        "implementation": plan.get("implementation"),
        "holdout": "locked",
    }
    if previous is not None and any(
        previous["metadata"][k] != meta[k]
        for k in ("campaign_id", "protocol", "dataset")
    ):
        raise ValueError("Предыдущая сводка относится к другому исследованию")
    candidate_fields = [
        "task",
        "candidate",
        "model",
        "family",
        "scope",
        "fold",
        "seed",
        "horizon",
        "level",
        "seconds",
        "start",
        "end",
        "rows",
        "evaluation_protocol",
        "train_windows",
        "mae",
        "delta",
        "skill",
        "skill_ci",
        "registry_status",
        "predictions_sha256",
    ]
    financial_fields = [
        "trades",
        "holds",
        "rejects",
        "gross",
        "fees",
        "funding",
        "execution_cost",
        "net",
        "net_return",
        "mean_net",
        "net_ci",
        "stress_net",
        "drawdown",
        "profit_factor",
        "sharpe",
        "turnover",
        "exposure",
        "risk_locked",
    ]
    trials = [
        {
            **r["finance"],
            **r,
            "family": r.get("spec", {}).get("family", r["model"]),
            "level": r.get("spec", {}).get("level"),
            **{
                k: r.get("context", {}).get(k)
                for k in ("horizon", "train_windows", "evaluation_protocol")
            },
        }
        for r in rows
    ]
    families = counts((r["family"] for r in trials), "family")
    durations = Counter()
    for row in trials:
        durations[row["family"]] += row["seconds"]
    for family in families:
        family["seconds"] = durations[family["family"]]
    folds = counts((r["fold"] for r in trials), "fold")
    if state.get("policy_version"):
        predictive = adaptive_report.summarize({"results": rows})
    else:
        from hall.campaign_trials import ranking

        predictive = ranking(rows)
    financial = profit_policy.leaderboard(rows, plan) if "research_mode" in plan else []
    earlier = set(previous["trial_ids"]) if previous else set()
    new = [r for r in trials if r["task"] not in earlier]
    improvements, plateau = observations(trials, plan, earlier)
    best = max(
        (r["net"] for r in trials if r["fold"] == 0 and r["net"] is not None),
        default=None,
    )
    progress = {
        "metadata": meta,
        "stage": state.get("stage"),
        "stop_reason": state.get("stop_reason"),
        "trial_ids": [r["task"] for r in rows],
        "new_trials": len(new),
        "new_by_family": counts((r["family"] for r in new), "family"),
        "new_by_fidelity": counts(
            (r["level"] for r in new if r["level"] is not None), "level"
        ),
        "best_screening_net": best,
        "screening_records_by_protocol": improvements,
        "plateau_observations": plateau,
        "errors": len(state.get("errors", [])),
        "pruned": state.get("pruned", []),
        "memory": state.get("memory_summary", {}),
        "positive_screening_trials": sum(
            r["fold"] == 0 and (r["net"] or 0) > 0 and (r["stress_net"] or 0) > 0
            for r in trials
        ),
        "prediction_leaderboard": predictive,
        "financial_leaderboard": financial,
        "families": families,
        "folds": folds,
        "last_decision": (state.get("decisions") or [None])[-1],
        "next_registered": state.get("pending")
        if not state.get("stop_reason")
        else None,
        "evidence": "Development; отбор и повторные seeds ограничивают независимость",
    }
    config = {k: v for k, v in state["config"].items() if k in Campaign.model_fields}
    plan_fields = (
        "version",
        "objective",
        "policy",
        "families",
        "horizons",
        "horizon",
        "execution",
        "confirm_folds",
        "seeds",
        "limits",
        "epochs",
        "inner",
        "outer",
        "environment",
        "max_trials",
        "max_evaluation_requests",
        "reserve_fraction",
        "exploration",
    )
    compact_state = {
        k: state[k]
        for k in (
            "stage",
            "stages",
            "updated",
            "stopped_at",
            "active",
            "accesses",
            "quality",
            "features",
            "folds",
            "benchmark",
            "budget_at_stop",
        )
        if k in state
    }
    decision_fields = (
        "number",
        "at",
        "task",
        "phase",
        "family",
        "fold",
        "seed",
        "horizon",
        "level",
        "reason",
        "evidence_skill",
        "evidence_net",
        "remaining",
        "estimate",
    )
    return meta, {
        "campaign_config.json": json_bytes(config),
        "current_state.json": json_bytes(
            {
                "metadata": meta,
                **compact_state,
                "plan": {k: plan[k] for k in plan_fields if k in plan},
            }
        ),
        "research_summary.json": json_bytes(progress),
        "model_leaderboard.csv": csv_bytes(
            predictive,
            (
                "candidate",
                "folds",
                "level",
                "trials",
                "mean_skill",
                "worst_skill",
                "delta",
                "seeds",
            ),
        ),
        "all_trials.csv": csv_bytes(trials, candidate_fields),
        "family_statistics.csv": csv_bytes(families, ("family", "trials", "seconds")),
        "fold_statistics.csv": csv_bytes(folds, ("fold", "trials")),
        "scheduler_decisions.csv": csv_bytes(
            [
                {**d, **d["spec"], "task": d["spec"]["id"]}
                for d in state.get("decisions", [])
            ],
            decision_fields,
        ),
        "financial_statistics.csv": csv_bytes(
            trials, ["task", "candidate", "fold", "seed", *financial_fields]
        ),
    }


def append_trials(archive, source, state, full, files):
    signals = []
    shadow, equity, opportunities, meta_rows = [], [], [], []
    for row in state["results"]:
        task = store.safe_id(row["task"])
        record = {
            "task": task,
            "candidate": row["candidate"],
            "fold": row["fold"],
            "seed": row["seed"],
        }
        if row.get("predictions_sha256"):
            try:
                raw, arrays = read_prediction(
                    source, row, min(SEALED_AT, state.get("holdout_start") or SEALED_AT)
                )
            except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
                # Исключения файловой системы могут содержать локальный путь.
                record.update(status="missing", reason=type(exc).__name__)
            else:
                record.update(
                    status="available", source_sha256=store.digest(raw), partitions={}
                )
                for part, prefix in (("evaluation", ""), ("inner", "inner_")):
                    if prefix + "forecast_bps" not in arrays:
                        continue
                    pred = arrays[prefix + "forecast_bps"]
                    times = arrays[prefix + "available_at"]
                    record["partitions"][part] = {
                        "rows": len(pred),
                        "start": int(times[0]),
                        "end": int(times[-1]),
                        "quantile_levels": [
                            0,
                            0.01,
                            0.05,
                            0.10,
                            0.25,
                            0.50,
                            0.75,
                            0.90,
                            0.95,
                            0.99,
                            1,
                        ],
                        "quantiles_bps": np.quantile(
                            pred,
                            [
                                0,
                                0.01,
                                0.05,
                                0.10,
                                0.25,
                                0.50,
                                0.75,
                                0.90,
                                0.95,
                                0.99,
                                1,
                            ],
                        ).tolist(),
                        "above_abs_bps": {
                            str(v): int((np.abs(pred) > v).sum())
                            for v in (1, 4, 8, 12, 24)
                        },
                    }
                if full:
                    name = f"raw_predictions/{task}.npz"
                    if archive.fp.tell() + len(raw) > MAX_ZIP:
                        raise ExportTooLarge(
                            "Полный ZIP превышает 512 МиБ. Выберите компактный отчёт."
                        )
                    archive.writestr(name, raw, compress_type=ZIP_STORED)
                    files[name] = {"sha256": record["source_sha256"], "bytes": len(raw)}
                    record["archive_path"] = name
                else:
                    record["omitted"] = "compact_requested"
        else:
            record.update(status="missing", reason="prediction_artifact_not_registered")
        signals.append(record)
        if row.get("shadow"):
            evidence = row["shadow"]
            for trial in evidence["portfolios"]:
                for scenario in ("normal", "stress"):
                    metrics = trial[scenario]
                    ref = {
                        "task": task,
                        "strategy": trial["strategy"],
                        "scenario": scenario,
                    }
                    shadow.append(
                        {**ref, **{k: v for k, v in metrics.items() if k != "curve"}}
                    )
                    equity.append({**ref, "points": metrics["curve"]})
            for side in evidence["opportunities"]:
                opportunities.append({"task": task, **side})
        if row.get("meta"):
            artifacts = []
            for kind, digest in row["meta"].get("artifacts", {}).items():
                status = {"kind": kind, "sha256": digest}
                if full:
                    try:
                        raw = read_meta(
                            source,
                            row,
                            kind,
                            digest,
                            min(SEALED_AT, state.get("holdout_start") or SEALED_AT),
                        )
                    except (OSError, ValueError, KeyError, BadZipFile):
                        status["omitted"] = "missing_or_invalid"
                    else:
                        name = f"meta_artifacts/{task}/{kind}"
                        if archive.fp.tell() + len(raw) > MAX_ZIP:
                            raise ExportTooLarge(
                                "Полный ZIP превышает 512 МиБ. Выберите компактный отчёт."
                            )
                        archive.writestr(name, raw, compress_type=ZIP_STORED)
                        files[name] = {"sha256": digest, "bytes": len(raw)}
                        status["archive_path"] = name
                else:
                    status["omitted"] = "compact_requested"
                artifacts.append(status)
            meta_rows.append({"task": task, **row["meta"], "exports": artifacts})
    return signals, shadow, equity, opportunities, meta_rows


def export(campaign, output, previous=None, *, full=True, runtime_state=None):
    source = folder(campaign)
    if (
        source.resolve() != source.parent.resolve() / campaign
        or source.is_symlink()
        or not source.parent.resolve().is_relative_to(store.STATE.resolve())
    ):
        raise ValueError("Недопустимый каталог кампании")
    # progress.json — единственный снимок изменяемых результатов. План создаётся первым.
    state = store.read(source / "progress.json")
    planfile = source / "plan.json"
    plan = (
        store.read(planfile) if planfile.is_file() else {"version": "fixed-campaign/1"}
    )
    now = datetime.now(UTC)
    meta, members = snapshot(campaign, state, plan, now, previous)
    if not state["results"]:
        raise ValueError("Для этой кампании ещё нет завершённых испытаний")
    meta.update(
        runtime_state=runtime_state,
        provisional=runtime_state
        in {"queued", "running", "paused", "pausing", "cancelling", "interrupted"}
        if runtime_state
        else not bool(state.get("stop_reason") or state.get("stage") == "report"),
        as_of_utc=datetime.fromtimestamp(
            state.get("updated") or now.timestamp(), UTC
        ).isoformat(),
        raw_requested=full,
    )
    # Метаданные snapshot уже сериализованы в двух JSON.
    for name in ("current_state.json", "research_summary.json"):
        content = json.loads(members[name])
        members[name] = json_bytes({**content, "metadata": meta})
    for p in sorted(DOCS.iterdir()):
        if p.suffix in (".md", ".json"):
            name = "known_issues.md" if p.name == "KNOWN_ISSUES.md" else p.name
            data = p.read_bytes()
            if p.name == "HALLAI_MASTER_CONTEXT.md":
                data = data.replace(b"(KNOWN_ISSUES.md)", b"(known_issues.md)")
            members[name] = data
    members["DEVELOPMENT_STATE.md"] = (
        DOCS.parents[1] / "DEVELOPMENT_STATE.md"
    ).read_bytes()
    output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output).free < 256 * 1024**2:
        raise ExportTooLarge("Недостаточно свободного места для формирования отчёта")
    path = output / f"HALLAI_AI_CONTEXT_{now:%Y%m%dT%H%M%S%fZ}_{campaign}.zip"
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    files = {}
    try:
        with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=3) as archive:
            signals, shadow, equity, opportunities, meta_rows = append_trials(
                archive, source, state, full, files
            )
            coverage = {
                "registered_trials": len(signals),
                "available_predictions": sum(
                    r["status"] == "available" for r in signals
                ),
                "included_predictions": sum(
                    name.startswith("raw_predictions/") for name in files
                ),
                "missing": [
                    {"task": r["task"], "reason": r["reason"]}
                    for r in signals
                    if r["status"] == "missing"
                ],
                "shadow_rows": len(shadow),
                "meta_trials": len(meta_rows),
            }
            members["README_REPORT.md"] = (
                f"# Отчёт HALLAI · {campaign}\n\n"
                f"Испытаний {len(signals)}. Прогнозы в ZIP: {coverage['included_predictions']}. "
                f"Предварительный снимок: {'да' if meta['provisional'] else 'нет'}.\n\n"
                "Shadow оценивает виртуальные стратегии отдельно от основного счёта. "
                "Возможности могут пересекаться и не образуют кривую капитала. Holdout закрыт.\n"
            ).encode()
            members["signal_summary.json"] = json_bytes(
                {"metadata": meta, "trials": signals}
            )
            members["ensemble_results.json"] = json_bytes(
                state.get("ensemble_results", {})
            )
            members["promotion_comparison.json"] = json_bytes(
                [
                    {"task": r["task"], **r["promotion_comparison"]}
                    for r in state["results"]
                    if "promotion_comparison" in r
                ]
            )
            members["split_manifest.json"] = json_bytes(
                {
                    "dataset": meta["dataset"],
                    "feature_version": meta["feature_version"],
                    "development_until": min(
                        SEALED_AT, state.get("holdout_start") or SEALED_AT
                    ),
                    "trials": [
                        {"task": row["task"], "context": row.get("context")}
                        for row in state["results"]
                    ],
                }
            )
            members["shadow_equity_curves.json"] = json_bytes(equity)
            members["meta_evaluation.json"] = json_bytes(meta_rows)
            members["meta_evaluation.csv"] = csv_bytes(
                [
                    {"task": r["task"], "status": r["status"], "side": j, **metrics}
                    for r in meta_rows
                    for j, metrics in zip(
                        ("LONG", "SHORT"), r.get("sides", []), strict=False
                    )
                ],
                (
                    "task",
                    "status",
                    "side",
                    "meta_train",
                    "meta_calibration",
                    "evaluation_known",
                    "mae_bps",
                    "baseline_mae_bps",
                    "cost_aware_direct_mae_bps",
                    "brier",
                    "baseline_brier",
                    "log_loss",
                ),
            )
            members["shadow_portfolio_results.csv"] = csv_bytes(
                shadow,
                (
                    "task",
                    "strategy",
                    "scenario",
                    "trades",
                    "gross",
                    "net",
                    "net_ci",
                    "fees",
                    "funding",
                    "execution_cost",
                    "drawdown",
                    "turnover",
                    "holds",
                    "rejects",
                ),
            )
            members["shadow_opportunity_buckets.csv"] = csv_bytes(
                opportunities,
                (
                    "task",
                    "side",
                    "known",
                    "missing",
                    "positive",
                    "negative",
                    "mean_net",
                    "stress_positive",
                ),
            )
            runs = state["results"]
            members["per_direction_statistics.csv"] = csv_bytes(
                opportunities,
                (
                    "task",
                    "side",
                    "known",
                    "missing",
                    "positive",
                    "negative",
                    "mean_net",
                    "stress_positive",
                ),
            )
            members["accumulator_summary.csv"] = csv_bytes(
                [r for r in shadow if r["strategy"] == "accumulator-top-10"],
                ("task", "strategy", "scenario", "trades", "net", "net_ci", "drawdown"),
            )
            current_funnel = [
                {
                    "task": r["task"],
                    "partition": "evaluation",
                    **r["finance"]["entry_funnel"],
                    "engine_blocks": r["finance"].get("engine_blocks"),
                    "reject_reasons": r["finance"].get("reject_reasons"),
                }
                for r in runs
                if r["finance"].get("entry_funnel")
            ]
            if current_funnel:
                members["filter_funnel.csv"] = csv_bytes(
                    current_funnel,
                    (
                        "task",
                        "partition",
                        "opportunities",
                        "eligible_long",
                        "eligible_short",
                        "first_failure",
                        "all_failures",
                        "engine_blocks",
                        "reject_reasons",
                    ),
                )
            members["research_memory_summary.json"] = json_bytes(
                state.get("memory_summary", {})
            )
            members["resource_statistics.csv"] = csv_bytes(
                [
                    {
                        "task": r["task"],
                        "wall_seconds": r.get("seconds"),
                        **r.get("timings", {}),
                    }
                    for r in runs
                ],
                ("task", "wall_seconds", "fit", "predict", "replay"),
            )
            members["calibration_metrics.csv"] = csv_bytes(
                [
                    {
                        "task": r["task"],
                        **{
                            k: r["decision"].get(k)
                            for k in (
                                "calibration_rows",
                                "inner_start",
                                "inner_end",
                                "direction_temperature",
                            )
                        },
                        **r.get("probabilistic", {}).get("calibrated", {}),
                    }
                    for r in runs
                    if "decision" in r
                ],
                (
                    "task",
                    "calibration_rows",
                    "inner_start",
                    "inner_end",
                    "direction_temperature",
                    "ece",
                    "brier",
                    "log_loss",
                ),
            )
            members["policy_selection.csv"] = csv_bytes(
                [
                    {
                        "task": r["task"],
                        **item,
                        "selected": item["rule"] == r["decision"]["rule"],
                    }
                    for r in runs
                    if "decision" in r
                    for item in r["decision"]["grid"]
                ],
                (
                    "task",
                    "selected",
                    "rule",
                    "trades",
                    "holds",
                    "rejects",
                    "net",
                    "stress_net",
                    "drawdown",
                    "stress",
                ),
            )
            diagnostic = source / "diagnostics"
            hold_file = diagnostic / "hold_audit.json"
            hold = (
                store.read(hold_file)
                if hold_file.is_file()
                and hold_file.resolve().is_relative_to(source.resolve())
                else {}
            )
            if hold.get("campaign") == campaign and hold.get("holdout") == "locked":
                audit_tasks = {r["task"] for r in hold["trials"]}
                if audit_tasks.issubset({r["task"] for r in runs}):
                    members["hold_audit.json"] = json_bytes(hold)
                    members["filter_funnel.csv"] = csv_bytes(
                        [
                            {"task": r["task"], **item}
                            for r in hold["trials"]
                            for item in r.get("grid", [])
                        ],
                        (
                            "task",
                            "rule",
                            "opportunities",
                            "eligible_long",
                            "eligible_short",
                            "first_failure",
                            "all_failures",
                            "reasons",
                            "trades",
                            "rejects",
                            "net",
                            "stress_net",
                        ),
                    )
                    for name in ("hold_audit.md", "hold_audit.csv"):
                        attachment = diagnostic / name
                        if attachment.is_file() and attachment.resolve().is_relative_to(
                            source.resolve()
                        ):
                            members[name] = attachment.read_bytes()
            replay_file = diagnostic / "shadow.json"
            replay = (
                store.read(replay_file)
                if replay_file.is_file()
                and replay_file.resolve().is_relative_to(source.resolve())
                else {}
            )
            if (
                replay.get("campaign") == campaign
                and replay.get("holdout") == "locked"
                and {r["task"] for r in replay["results"]}.issubset(
                    {r["task"] for r in runs}
                )
            ):
                members["historical_shadow_replay.json"] = json_bytes(replay)
                members["ablation_comparison.csv"] = csv_bytes(
                    [
                        {
                            "task": r["task"],
                            "candidate": r["candidate"],
                            "strategy": p["strategy"],
                            "legacy_net": r["legacy_net"],
                            "legacy_stress": r["legacy_stress"],
                            "legacy_trades": r["legacy_trades"],
                            "net": p["normal"]["net"],
                            "stress_net": p["stress"]["net"],
                            "trades": p["normal"]["trades"],
                        }
                        for r in replay["results"]
                        for p in r["portfolios"]
                    ],
                    (
                        "task",
                        "candidate",
                        "strategy",
                        "legacy_net",
                        "legacy_stress",
                        "legacy_trades",
                        "net",
                        "stress_net",
                        "trades",
                    ),
                )
            coverage["unavailable_reports"] = [
                name
                for name in (
                    "hold_audit.json",
                    "filter_funnel.csv",
                    "ablation_comparison.csv",
                    "test_results.json",
                )
                if name not in members
            ]
            for name, data in members.items():
                archive.writestr(name, data)
                files[name] = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data),
                }
            archive.writestr(
                "manifest.json",
                json_bytes(
                    {
                        **meta,
                        "schema": "hallai-ai-context/2",
                        "files": files,
                        "coverage": coverage,
                    }
                ),
            )
        if tmp.stat().st_size > MAX_ZIP:
            raise ExportTooLarge("ZIP превышает 512 МиБ. Выберите компактный отчёт.")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign")
    parser.add_argument("--output", type=Path, default=store.STATE / "exports")
    parser.add_argument("--compact", action="store_true", help="Исключить массивы NPZ")
    parser.add_argument(
        "--since", type=Path, help="Предыдущий ZIP для сравнения прогресса"
    )
    args = parser.parse_args()
    previous = None
    if args.since:
        with ZipFile(args.since) as archive:
            previous = json.loads(archive.read("research_summary.json"))
    print(export(args.campaign, args.output, previous, full=not args.compact))


if __name__ == "__main__":
    main()
