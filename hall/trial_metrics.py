"""Versioned provenance for individual training curves and paired evaluation."""

import hashlib
import json
import time

import numpy as np

from . import store

OBJECTIVE = "huber10+0.5ce+pinball/1"


def fingerprint(value):
    return store.digest(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    )[:24]


def stamps_hash(times):
    return hashlib.sha256(np.asarray(times, dtype="<i8").tobytes()).hexdigest()


def context(dest, m, b, s, c, fold, stage):
    if c.fold != fold or s.bounds.get("fold_id", fold) != fold:
        raise ValueError("Конфигурация и фактический фолд расходятся")
    stamps = {k: stamps_hash(b["available_at"][v]) for k, v in s.splits.items()}
    split = fingerprint([m["id"], s.bounds, stamps, c.horizons, c.window])
    protocol = fingerprint([m["id"], stamps["evaluation"], c.horizons, "MAE-bps/1"])
    return {
        "campaign_id": dest.parent.parent.name,
        "trial_id": dest.name,
        "stage": stage,
        "seed": c.seed,
        "architecture": c.model,
        "fold_id": fold,
        "objective_version": OBJECTIVE,
        "dataset_hash": m["id"],
        "split_hash": split,
        "evaluation_protocol": protocol,
        "bounds": s.bounds,
        "horizon": c.horizons[0],
        "train_windows": len(s.splits["train"]),
        "inner_windows": len(s.splits["validation"]),
        "outer_windows": len(s.splits["evaluation"]),
    }


def event(meta, body):
    return {
        **meta,
        **body,
        "timestamp": time.time(),
        "global_step": body.get("step"),
        "epoch": body.get("epoch"),
    }


def historical_events(rows, state):
    """Match only unambiguous original task intervals; never mutate source events."""
    spans = [
        (k, v)
        for k, v in state.get("tasks", {}).items()
        if "started" in v and "ended" in v
    ]
    from pathlib import Path

    from .campaign import folder

    keyed = {r["task"]: r for r in state.get("results", [])}
    metadata = {}
    for row in rows:
        body = row["body"]
        if row["kind"] != "epoch" or body.get("trial_id"):
            continue
        matched = [
            key
            for key, span in spans
            if span["started"] <= row["created"] <= span["ended"] and key in keyed
        ]
        if len(matched) != 1:
            body.update(trial_id=f"unknown-{row['seq']}", confidence="unknown")
            continue
        key = matched[0]
        r = keyed[key]
        f = r["fold"]
        if key not in metadata and Path(key).name == key:
            path = folder(state["id"]) / "trials" / key / "preprocess.json"
            metadata[key] = store.read(path) if path.is_file() else {}
        pre = metadata.get(key, {})
        if pre and pre.get("bounds") != state["folds"][f]["bounds"]:
            body.update(trial_id=f"unknown-{row['seq']}", confidence="unknown")
            continue
        body.update(
            trial_id=key,
            architecture=r["model"],
            seed=r["seed"],
            fold_id=f,
            dataset_hash=state["snapshot"],
            objective_version=OBJECTIVE,
            global_step=body["step"],
            bounds=state["folds"][f]["bounds"],
            stage=r["scope"],
            timestamp=row["created"],
            campaign_id=state["id"],
            provenance="task interval + result.fold + bounds; derived v1",
            original_config_fold=pre.get("config", {}).get("fold"),
            split_hash=fingerprint([state["snapshot"], state["folds"][f]["bounds"]]),
            horizon=300,
            corrected_fold=f,
            confidence="unique_interval",
        )
    return rows


def paired_stats(actual, pred):
    actual = np.asarray(actual, dtype=float)
    loss = np.abs(actual - pred)
    zero = np.abs(actual)
    n = len(loss)
    den = float(zero.mean())
    delta = loss - zero
    block = min(120, n)
    rng = np.random.default_rng(411)
    starts = rng.integers(n, size=(400, (n + block - 1) // block))
    widths = np.full(starts.shape[1], block)
    widths[-1] = n - block * (len(widths) - 1)

    def sums(v):
        cs = np.r_[0, np.cumsum(np.tile(v, 2))]
        return (cs[starts + widths] - cs[starts]).sum(1)

    boots = sums(zero)
    ratios = -sums(delta)[boots > 0] / boots[boots > 0]
    return {
        "skill": float(-delta.mean() / den) if den else None,
        "skill_ci": np.quantile(ratios, [0.025, 0.975]).tolist()
        if len(ratios) and n >= 2 * block
        else None,
        "block_minutes": block,
        "rmse": float(np.sqrt(np.mean((actual - pred) ** 2))),
        "direction": float(
            np.mean(
                np.sign(np.where(np.abs(pred) <= 1, 0, pred))
                == np.sign(np.where(zero <= 1, 0, actual))
            )
        ),
    }
