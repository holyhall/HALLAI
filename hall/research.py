"""All targets in log-return basis points; windows never cross a data gap."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)

FEATURES = [
    "return_bps",
    "range_bps",
    "body_bps",
    "momentum_8",
    "volatility_16",
    "ma_dev_16",
    "volume_z_16",
    "volume_constant",
    "day_sin",
    "day_cos",
    "week_sin",
    "week_cos",
]
WARMUP = 16


def features(b):
    price = np.asarray(b["close"], dtype=float)
    t = np.asarray(b["available_at"])
    vol = np.log1p(np.asarray(b["volume"], dtype=float))
    log = np.log(price)
    ret = np.diff(log, prepend=log[0]) * 10000

    def lag(x, n):
        return x[np.maximum(0, np.arange(len(x)) - n)]

    def rolling(x):
        cs = np.r_[0, np.cumsum(x)]
        stop = np.arange(1, len(x) + 1)
        start = np.maximum(0, stop - WARMUP)
        return (cs[stop] - cs[start]) / (stop - start)

    def std(x):
        return np.sqrt(np.maximum(0, rolling(x * x) - rolling(x) ** 2))

    dev = std(vol)
    return np.column_stack(
        [
            ret,
            10000 * np.log(np.asarray(b["high"], float) / np.asarray(b["low"], float)),
            10000 * (log - np.log(np.asarray(b["open"], float))),
            10000 * (log - lag(log, 8)),
            std(ret),
            10000 * (log - rolling(log)),
            (vol - rolling(vol)) / np.maximum(dev, 1e-6),
            dev < 1e-6,
            np.sin(t * 2 * np.pi / 86400),
            np.cos(t * 2 * np.pi / 86400),
            np.sin(t * 2 * np.pi / 604800),
            np.cos(t * 2 * np.pi / 604800),
        ]
    ).astype("float32")


@dataclass
class Sample:
    x: np.ndarray
    y: np.ndarray
    splits: dict
    mean: np.ndarray
    scale: np.ndarray
    offsets: list
    bounds: dict


def prepare(b, step, horizons, window, fold=0, extra=None):
    if any(h % step or h < step for h in horizons):
        raise ValueError("Горизонт должен быть кратен интервалу свечи")
    offsets = [h // step for h in horizons]
    n = len(b["time"])
    log = np.log(np.asarray(b["close"], float))
    x = features(b)
    if extra is not None:
        x = np.column_stack((x, extra))
    y = np.full((n, len(offsets)), np.nan, dtype="float32")
    for j, h in enumerate(offsets):
        y[:-h, j] = 10000 * (log[h:] - log[:-h])
    # Reserve 10% final holdout. Earlier folds move every development boundary back.
    bounds = np.array([0, 0.50, 0.63, 0.74, 0.90, 1.0]) * n
    bounds[1:5] -= fold * 0.06 * n
    bounds = bounds.astype(int)
    names = ["train", "validation", "calibration", "evaluation", "holdout"]
    splits = {}
    t = np.asarray(b["time"])
    for name, l, r in zip(names, bounds, bounds[1:]):
        if name == "holdout":
            continue
        ix = np.arange(l + window + WARMUP - 1, r - max(offsets))
        ix = ix[
            (t[ix + max(offsets)] - t[ix - window - WARMUP + 1])
            == (max(offsets) + window + WARMUP - 1) * step
        ]
        if len(ix) < 8:
            raise ValueError(f"Недостаточно непрерывных наблюдений в {name}")
        splits[name] = ix
    # Fit on the union of input rows used by train windows.
    used = np.zeros(n + 1, int)
    np.add.at(used, splits["train"] - window + 1, 1)
    np.add.at(used, splits["train"] + 1, -1)
    train = x[np.cumsum(used[:-1]) > 0]
    mean = train.mean(0)
    scale = train.std(0)
    scale[scale < 1e-6] = 1
    manifest = {name: [int(l), int(r)] for name, l, r in zip(names, bounds, bounds[1:])}
    if fold:
        manifest["unused"] = [int(bounds[-2]), int(0.9 * n)]
        manifest["holdout"] = [int(0.9 * n), n]
    return Sample(
        np.clip((x - mean) / scale, -12, 12),
        y,
        splits,
        mean,
        scale,
        offsets,
        manifest,
    )


def classes(y):
    return (y > 1).astype(int) + (y >= -1).astype(int)


def softmax(logits):
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def temperature(logits, target):
    # Bounded deterministic grid, fit on calibration only.
    from scipy.special import logsumexp

    def nll(temp):
        z = logits / temp
        return float(np.mean(logsumexp(z, axis=-1) - z[np.arange(len(z)), target]))

    return float(min(np.geomspace(0.25, 8, 45), key=nll))


def metrics(actual, pred, probs, q):
    label = classes(actual)
    chosen = probs.argmax(1)
    cm = confusion_matrix(label, chosen, labels=[0, 1, 2])
    precision, recall, _, _ = precision_recall_fscore_support(
        label, chosen, labels=[0, 1, 2], average=None, zero_division=0
    )
    err = pred - actual
    conf = probs.max(1)
    reliability = []
    for group in np.array_split(np.argsort(conf), min(10, len(conf))):
        reliability.append(
            {
                "n": len(group),
                "confidence": float(conf[group].mean()),
                "accuracy": float((chosen[group] == label[group]).mean()),
            }
        )
    return {
        "n": len(label),
        "mae_bps": float(abs(err).mean()),
        "rmse_bps": float(np.sqrt((err**2).mean())),
        "zero_mae_bps": float(abs(actual).mean()),
        "balanced_accuracy": float(recall[cm.sum(1) > 0].mean()),
        "macro_f1": float(
            f1_score(label, chosen, labels=[0, 1, 2], average="macro", zero_division=0)
        ),
        "confusion": cm.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "log_loss": float(log_loss(label, probs, labels=[0, 1, 2])),
        "brier": float(np.mean(np.sum((probs - np.eye(3)[label]) ** 2, axis=1))),
        "coverage": float(((q[:, 0] <= actual) & (actual <= q[:, 2])).mean()),
        "reliability": reliability,
        "ece": sum(abs(v["accuracy"] - v["confidence"]) * v["n"] for v in reliability)
        / len(label),
    }


def linear_fit(sample, kind, alpha=10):
    from sklearn.linear_model import LogisticRegression

    tr = sample.splits["train"]
    models = []
    for j in range(len(sample.offsets)):
        X, y = sample.x[tr], sample.y[tr, j]
        labels = classes(y)
        reg = Ridge(alpha=alpha).fit(X, y) if kind == "Ridge" else None
        clf = (
            LogisticRegression(max_iter=300).fit(X, labels)
            if reg is not None and len(set(labels)) > 1
            else None
        )
        fitted = reg.predict(X) if reg is not None else np.zeros(len(y))
        models.append(
            (
                reg,
                clf,
                np.bincount(labels, minlength=3) + 1,
                np.quantile(y - fitted, [0.1, 0.5, 0.9]),
            )
        )
    return models


def linear_predict(models, x):
    outputs = []
    for reg, clf, counts, residuals in models:
        pred = reg.predict(x) if reg is not None else np.zeros(len(x))
        p = np.tile(counts / counts.sum(), (len(x), 1))
        if clf is not None:
            p[:] = 1e-8
            p[:, clf.classes_] = clf.predict_proba(x)
        outputs.append((pred, np.log(np.maximum(p, 1e-12)), pred[:, None] + residuals))
    return outputs
