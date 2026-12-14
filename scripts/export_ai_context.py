"""Единый development-снимок HALLAI для внешнего анализа."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from hall import adaptive_report, profit_policy, store
from hall.adaptive_policy import SEALED_AT
from hall.campaign import Campaign, folder, version

DOCS = Path(__file__).resolve().parents[1] / "docs" / "ai_context"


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


def signal_summaries(source, rows):
    import numpy as np

    candidates = sorted(
        (
            r
            for r in rows
            if r.get("predictions_sha256")
            and r["finance"]["net"] is not None
            and (r.get("end") or SEALED_AT) < SEALED_AT
        ),
        key=lambda r: (
            r["scope"] != "confirmation",
            -(r.get("stress_net") or 0),
            -r["finance"]["net"],
            r["task"],
        ),
    )
    summaries = []
    seen = set()
    for row in candidates:
        label = row["candidate"], row["spec"]["level"]
        if label in seen:
            continue
        path = source / "trials" / store.safe_id(row["task"]) / "predictions.npz"
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if store.digest(raw) != row["predictions_sha256"]:
            continue
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            times, pred = data["available_at"], data["forecast_bps"]
        if (
            len(times) != row["rows"]
            or pred.shape != times.shape
            or times.ndim != 1
            or np.any(np.diff(times) <= 0)
            or times[0] != row["start"]
            or times[-1] != row["end"]
            or times[-1] + row["context"]["horizon"] + 120 >= SEALED_AT
            or not np.isfinite(pred).all()
        ):
            continue
        seen.add(label)
        summaries.append(
            {
                "task": row["task"],
                "candidate": row["candidate"],
                "fold": row["fold"],
                "source_sha256": row["predictions_sha256"],
                "quantile_levels": [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1],
                "forecast_bps_quantiles": np.quantile(
                    pred, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]
                ).tolist(),
                "positive": int((pred > 0).sum()),
                "negative": int((pred < 0).sum()),
                "decision_rule": row.get("decision", {}).get("rule"),
            }
        )
        if len(summaries) == 5:
            break
    return summaries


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


def export(campaign, output, previous=None):
    source = folder(campaign)
    # progress.json — единственный снимок изменяемых результатов. План создаётся первым.
    state = store.read(source / "progress.json")
    planfile = source / "plan.json"
    plan = (
        store.read(planfile) if planfile.is_file() else {"version": "fixed-campaign/1"}
    )
    now = datetime.now(UTC)
    meta, members = snapshot(campaign, state, plan, now, previous)
    members["signal_summary.json"] = json_bytes(
        {
            "metadata": meta,
            "trials": signal_summaries(source, state["results"]),
        }
    )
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
    manifest = {
        **meta,
        "schema": "hallai-ai-context/1",
        "files": {
            name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            for name, data in members.items()
        },
    }
    members["manifest.json"] = json_bytes(manifest)
    buf = io.BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    path = output / f"HALLAI_AI_CONTEXT_{now:%Y%m%dT%H%M%S%fZ}_{campaign}.zip"
    store.atomic(path, buf.getvalue())
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign")
    parser.add_argument("--output", type=Path, default=store.STATE / "exports")
    parser.add_argument(
        "--since", type=Path, help="Предыдущий ZIP для сравнения прогресса"
    )
    args = parser.parse_args()
    previous = None
    if args.since:
        with ZipFile(args.since) as archive:
            previous = json.loads(archive.read("research_summary.json"))
    print(export(args.campaign, args.output, previous))


if __name__ == "__main__":
    main()
