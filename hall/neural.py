"""Causal multi-horizon models, atomic epoch checkpoints and bounded training."""

import hashlib
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .research import FEATURES


class Residual(nn.Module):
    def __init__(self, width, dilation, dropout=0.10):
        super().__init__()
        self.padding = 2 * dilation
        self.layers = nn.ModuleList(
            nn.Conv1d(width, width, 3, dilation=dilation) for _ in range(2)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(2))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        for conv, norm in zip(self.layers, self.norms):
            z = conv(F.pad(x.transpose(1, 2), (self.padding, 0))).transpose(1, 2)
            x = self.drop(F.gelu(norm(z)))
        return x + residual


class ResearchGRU(nn.Module):
    """Two recurrent layers with inter-layer dropout driven by the checkpointed torch RNG."""

    def __init__(self, width, dropout):
        super().__init__()
        self.first = nn.GRU(width, width, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.second = nn.GRU(width, width, batch_first=True)

    def forward(self, x):
        hidden, _ = self.first(x)
        return self.second(self.drop(hidden))


class Network(nn.Module):
    def __init__(self, c, input_features=None):
        super().__init__()
        dropout = getattr(c, "dropout", 0.1)
        self.kind = c.model
        self.count = len(c.horizons)
        from .cross import COLUMNS

        self.embed = nn.Linear(
            input_features or len(FEATURES) + (len(COLUMNS) if c.companion else 0),
            c.width,
        )
        if c.model == "HALL-TCN":
            self.core = nn.Sequential(
                *(Residual(c.width, 2**i, dropout) for i in range(4))
            )
        elif c.model == "HALL-GRU":
            # Archived models retain their original two-layer state_dict layout.
            self.core = (
                ResearchGRU(c.width, dropout)
                if hasattr(c, "dropout")
                else nn.GRU(c.width, c.width, 2, batch_first=True, dropout=dropout)
            )
        else:
            layer = nn.TransformerEncoderLayer(
                c.width, 4, c.width * 2, dropout, batch_first=True, activation="gelu"
            )
            self.pos = nn.Parameter(torch.zeros(1, c.window, c.width))
            nn.init.normal_(self.pos, std=0.02)
            self.core = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(c.width), nn.Linear(c.width, 7 * self.count)
        )

    def forward(self, x):
        x = self.embed(x)
        if self.kind == "HALL-GRU":
            x, _ = self.core(x)
        elif self.kind == "HALL-Transformer":
            mask = torch.ones(
                x.shape[1], x.shape[1], device=x.device, dtype=torch.bool
            ).triu(1)
            x = self.core(x + self.pos[:, : x.shape[1]], mask=mask)
        else:
            x = self.core(x)
        v = self.head(x[:, -1]).reshape(-1, self.count, 7).float()
        median = v[:, :, 5]
        q = torch.stack(
            [median - F.softplus(v[:, :, 4]), median, median + F.softplus(v[:, :, 6])],
            dim=-1,
        )
        return v[:, :, 0], v[:, :, 1:4], q


class Windows(Dataset):
    def __init__(self, x, ix, w, y=None):
        self.x = torch.from_numpy(x)
        self.ix = ix
        self.w = w
        self.y = torch.from_numpy(y) if y is not None else None

    def __len__(self):
        return len(self.ix)

    def __getitem__(self, k):
        i = self.ix[k]
        x = self.x[i - self.w + 1 : i + 1]
        return x if self.y is None else (x, self.y[i])


def loss_parts(out, y):
    p, cls, q = out
    label = (y > 1).long() + (y >= -1).long()
    target = y / 10
    err = target[:, :, None] - q
    taus = y.new_tensor([0.1, 0.5, 0.9])
    return (
        F.huber_loss(p, target),
        0.5 * F.cross_entropy(cls.flatten(0, 1), label.flatten()),
        torch.maximum(taus * err, (taus - 1) * err).mean(),
    )


def objective(out, y):
    h, c, q = loss_parts(out, y)
    return h + c + q


def predict_net(model, x, indices, window, batch, boundary=None):
    model.eval()
    device = next(model.parameters()).device
    parts = [[], [], []]
    with torch.inference_mode():
        for xb in DataLoader(Windows(x, indices, window), batch_size=batch):
            if boundary:
                boundary()
            for dest, v in zip(parts, model(xb.to(device))):
                dest.append(v.cpu().numpy())
    p, logits, q = (np.concatenate(a) for a in parts)
    return [(p[:, j] * 10, logits[:, j], q[:, j] * 10) for j in range(p.shape[1])]


def checkpoint(path, payload):
    tmp = path.with_suffix(".tmp")
    try:
        torch.save(payload, tmp)
        from .store import replace_file

        replace_file(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def train_net(c, s, dest, log, boundary):
    cpu = c.device == "cpu" or (c.device == "auto" and not torch.cuda.is_available())
    if not cpu and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна. Выберите профиль CPU.")
    device = torch.device("cpu" if cpu else "cuda")
    from .resources import budget

    limits = budget()
    torch.set_num_threads(limits.cpu_threads)
    torch.manual_seed(c.seed)
    if not cpu:
        torch.cuda.manual_seed_all(c.seed)
        torch.cuda.set_per_process_memory_fraction(limits.vram_fraction)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    model = Network(c, s.x.shape[1]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=c.lr, weight_decay=getattr(c, "weight_decay", 0.01)
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=not cpu, init_scale=512.0)
    key = hashlib.sha256(
        json.dumps(
            c.model_dump(
                exclude={"alpha"}
                if c.companion
                else {"alpha", "companion", "max_age_s"}
            ),
            sort_keys=True,
        ).encode()
        + (dest / "preprocess.json").read_bytes()
    ).hexdigest()
    path = dest / "checkpoint.pt"
    epoch = step = stale = cursor = 0
    partial_loss = 0.0
    elapsed = 0.0
    best = float("inf")
    batch = c.batch

    def snapshot():
        return {
            "version": 2,
            "cursor": cursor,
            "partial_loss": partial_loss,
            "config": c.model_dump(),
            "key": key,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "step": step,
            "best": best,
            "stale": stale,
            "elapsed": elapsed,
            "batch": batch,
            "rng": torch.get_rng_state(),
            "cuda_rng": None if cpu else torch.cuda.get_rng_state(),
        }

    def restore():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["key"] != key:
            raise ValueError("Несовместимый checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if not cpu and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        return state

    if path.exists():
        state = restore()
        epoch, step, stale, best, elapsed, batch = (
            state[k] for k in ("epoch", "step", "stale", "best", "elapsed", "batch")
        )
        cursor, partial_loss = state.get("cursor", 0), state.get("partial_loss", 0.0)
        log("resume", {"epoch": epoch, "step": step, "cursor": cursor})
    else:
        checkpoint(path, snapshot())
    train = Windows(s.x, s.splits["train"], c.window, s.y)
    val = Windows(s.x, s.splits["validation"], c.window, s.y)
    retries = 0
    while epoch < c.epochs and stale < c.patience and elapsed < c.max_seconds:
        boundary()
        ts = time.monotonic()
        model.train()
        train_sum = partial_loss
        last_save = ts
        last_check = ts
        try:
            remaining = Windows(s.x, s.splits["train"][cursor:], c.window, s.y)
            for x, y in DataLoader(
                remaining, batch_size=c.batch, generator=torch.Generator()
            ):
                for overflow in range(6):
                    opt.zero_grad(set_to_none=True)
                    loss_sum = 0.0
                    for xb, yb in zip(x.split(batch), y.split(batch)):
                        with torch.autocast(device.type, enabled=not cpu):
                            loss = objective(model(xb.to(device)), yb.to(device))
                        if not torch.isfinite(loss):
                            raise ValueError("Loss NaN/Inf")
                        scaler.scale(loss * (len(xb) / len(x))).backward()
                        loss_sum += loss.item() * len(xb)
                    scaler.unscale_(opt)
                    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if torch.isfinite(norm):
                        scaler.step(opt)
                        scaler.update()
                        break
                    if cpu or overflow == 5:
                        raise ValueError(
                            "Нестабильный градиент после ограниченных попыток AMP"
                        )
                    scaler.update(new_scale=max(scaler.get_scale() / 4, 1.0))
                    log("amp_backoff", {"step": step, "scale": scaler.get_scale()})
                train_sum += loss_sum
                step += 1
                cursor += len(x)
                partial_loss = train_sum
                now = time.monotonic()
                if now - last_check >= 2:
                    try:
                        boundary()
                    except Exception:
                        checkpoint(path, snapshot())
                        raise
                    last_check = now
                if now - last_save >= 30:
                    checkpoint(path, snapshot())
                    last_save = now
                    log(
                        "checkpoint",
                        {
                            "epoch": epoch,
                            "step": step,
                            "cursor": cursor,
                            "batch": batch,
                        },
                    )
                if time.monotonic() - ts + elapsed > c.max_seconds:
                    raise TimeoutError(
                        "Исчерпан бюджет времени внутри эпохи; доступен предыдущий checkpoint"
                    )
            model.eval()
            with torch.inference_mode():
                valid = 0.0
                components = torch.zeros(3, device=device)
                sums = torch.zeros(3, len(c.horizons), device=device)
                for x, y in DataLoader(val, batch_size=batch):
                    y = y.to(device)
                    out = model(x.to(device))
                    h, cl, q = loss_parts(out, y)
                    valid += (h + cl + q).item() * len(x) / len(val)
                    components += torch.stack([h, cl, q]) * len(x) / len(val)
                    if time.monotonic() - last_check >= 2:
                        try:
                            boundary()
                        except Exception:
                            checkpoint(path, snapshot())
                            raise
                        last_check = time.monotonic()
                    label = (y > 1).long() + (y >= -1).long()
                    prob = out[1].softmax(-1)
                    sums[0] += (out[0] * 10 - y).abs().sum(0)
                    sums[1] += (prob.argmax(-1) == label).sum(0)
                    sums[2] += (prob - F.one_hot(label, 3)).square().sum(-1).sum(0)
                val_scores = (sums / len(val)).cpu().tolist()
        except torch.OutOfMemoryError:
            if cpu or batch <= 4 or retries >= 3:
                raise
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            state = restore()
            step, cursor, partial_loss = (
                state["step"],
                state.get("cursor", 0),
                state.get("partial_loss", 0.0),
            )
            retries += 1
            batch = max(4, batch // 2)
            log("oom", {"batch": batch, "retry": retries})
            continue
        if not math.isfinite(valid):
            raise ValueError("Validation loss NaN/Inf")
        lr = opt.param_groups[0]["lr"]
        sched.step()
        epoch += 1
        cursor, partial_loss = 0, 0.0
        improved = valid < best - getattr(c, "min_delta", 0.0)
        if valid < best:
            best = valid
            checkpoint(dest / "weights.pt", model.state_dict())
        stale = 0 if improved else stale + 1
        duration = time.monotonic() - ts
        elapsed += duration
        checkpoint(path, snapshot())
        log(
            "epoch",
            {
                "epoch": epoch,
                "epochs": c.epochs,
                "step": step,
                "train_loss": train_sum / len(train),
                "validation_loss": valid,
                "loss_components": dict(
                    zip(
                        ("huber", "classification_weighted", "quantile"),
                        components.cpu().tolist(),
                        strict=True,
                    )
                ),
                "optimizer_steps_s": (len(train) / c.batch) / duration,
                "best_validation_loss": best,
                "lr": lr,
                "gradient_norm": float(norm),
                "samples_s": len(train) / duration,
                "seconds": duration,
                "eta_seconds": duration * (c.epochs - epoch),
                "batch": batch,
                "checkpoint": time.time(),
                "per_horizon": {
                    str(h): {
                        "mae_bps": val_scores[0][j],
                        "accuracy": val_scores[1][j],
                        "brier": val_scores[2][j],
                    }
                    for j, h in enumerate(c.horizons)
                },
                "vram_mib": 0 if cpu else torch.cuda.max_memory_allocated() / 2**20,
            },
        )
        boundary()
    model.load_state_dict(
        torch.load(dest / "weights.pt", map_location=device, weights_only=True)
    )
    return model, {
        "device": str(device),
        "name": "CPU" if cpu else torch.cuda.get_device_name(0),
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs": epoch,
        "best_validation_loss": best,
        "optimizer_steps": step,
        "effective_batch": c.batch,
        "microbatch": batch,
        "stop_criterion": "epoch_limit"
        if epoch >= c.epochs
        else "inner_patience"
        if stale >= c.patience
        else "time_limit",
    }
