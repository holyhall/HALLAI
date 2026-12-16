"""Persistent campaign stages, child trials and reports. The shared worker owns the GPU."""

import csv
import html
import io
import os
import subprocess
import sys
import time
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from . import store
from .config import Strict

STAGES = (
    "download",
    "verify",
    "preprocess",
    "benchmark",
    "baseline",
    "screening",
    "walk-forward",
    "report",
)
LABELS = (
    "Загрузка",
    "Проверка",
    "Признаки",
    "Бенчмарк",
    "Базовые модели",
    "Отбор",
    "Walk-forward",
    "Отчёт",
)
MODELS = ("HALL-TCN", "HALL-GRU", "HALL-Transformer")


class Campaign(Strict):
    symbol: Literal["BTCUSDT", "ETHUSDT"] = "BTCUSDT"
    profile: Literal[
        "Smoke",
        "Night",
        "Autonomous 24h",
        "Custom",
        "Adaptive Smoke",
        "Night Adaptive",
        "Adaptive 12h",
        "Adaptive 24h",
        "Continuous Adaptive",
        "Adaptive Custom",
    ] = "Night"
    start: date = date(2022, 1, 1)
    end: date | None = None
    compute_seconds: int = Field(21600, ge=30, le=604800)
    total_seconds: int | None = Field(None, ge=60, le=604800)
    models: list[Literal["HALL-TCN", "HALL-GRU", "HALL-Transformer"]] = Field(
        default_factory=lambda: list(MODELS), min_length=1, max_length=3
    )
    fee_bps: float = Field(4, ge=0, le=50)
    spread_bps: float = Field(2, ge=0, le=50)
    delay_s: int = Field(1, ge=1, le=120)
    threshold_bps: float = Field(1, ge=0, le=100)
    large: bool = False
    development_scope: Literal["auto", "full", "month"] = "auto"
    fold_count: int = Field(3, ge=3, le=5)
    max_trials: int = Field(80, ge=4, le=100000)
    repeat_until_stopped: bool = False
    use_memory: bool = True
    exploration: float = Field(0.30, ge=0, le=1)
    reserve_fraction: float = Field(0.09, ge=0, le=0.10)
    research_mode: Literal[
        "prediction", "profit", "balanced", "intelligence", "ensemble"
    ] = "prediction"
    ensemble_mode: Literal["single", "mixed", "ensemble"] = "mixed"
    ensemble_size: int = Field(3, ge=2, le=4)
    ensemble_methods: list[Literal["mean", "vote", "quality", "stack", "regime"]] = (
        Field(
            default_factory=lambda: ["mean", "vote", "quality", "stack", "regime"],
            min_length=1,
            max_length=5,
        )
    )
    research_budget: list[int] = Field(
        default_factory=lambda: [30, 30, 20, 20], min_length=4, max_length=4
    )
    deep_candidates: int = Field(4, ge=1, le=12)
    accumulator_memory: list[Literal[120, 600, 1800, -600]] = Field(
        default_factory=lambda: [120, 600, 1800, -600], min_length=1, max_length=4
    )
    calibration_windows: int = Field(8192, ge=256, le=32768)
    shadow_windows: int = Field(1024, ge=256, le=4096)
    predictive_budget: float = Field(0.40, ge=0, le=1)
    shadow: bool = True
    meta: bool = True
    accumulator: bool = False
    judge: bool = True
    horizons: list[Literal[300, 900, 1800, 3600]] = Field(
        default_factory=lambda: [300], min_length=1, max_length=4
    )
    auto_thresholds: bool = True
    plateau_trials: int = Field(3, ge=1, le=12)
    min_trades: int = Field(10, ge=5, le=1000)
    virtual_balance: float = Field(10000, gt=0, le=1e8)
    position_size: float = Field(100, gt=0, le=1e7)
    max_exposure: float | None = Field(None, gt=0, le=1e8)
    max_drawdown: float | None = Field(None, gt=0, le=1)
    max_loss: float | None = Field(None, gt=0, le=1e8)
    slippage_bps: float = Field(0, ge=0, le=50)
    funding_bps_day: float | None = Field(None, ge=-100, le=100)

    @model_validator(mode="after")
    def limits(self):
        if sum(self.research_budget) != 100 or min(self.research_budget) < 0:
            raise ValueError("Доли бюджета должны быть неотрицательными и давать 100%")
        from .adaptive_policy import PROFILES

        if self.horizons != sorted(set(self.horizons)):
            raise ValueError("Горизонты должны идти по возрастанию без повторов")
        if self.position_size > min(
            self.virtual_balance, self.max_exposure or self.virtual_balance
        ):
            raise ValueError("Размер позиции превышает депозит или лимит экспозиции")
        if self.research_mode != "prediction":
            if self.profile not in PROFILES:
                raise ValueError("Финансовые режимы доступны в Adaptive")
            if self.max_drawdown is None:
                self.max_drawdown = 0.10
            if self.max_exposure is None:
                self.max_exposure = self.position_size
        elif self.horizons != [300]:
            raise ValueError(
                "Дополнительные горизонты доступны в Profit First и Balanced"
            )

        if self.repeat_until_stopped and self.profile != "Continuous Adaptive":
            raise ValueError("Повтор циклов доступен в непрерывном режиме")
        if self.profile in PROFILES:
            if (
                self.symbol != "BTCUSDT"
                or self.start != date(2022, 1, 1)
                or self.end not in (None, date(2026, 12, 12))
                or len(self.models) != len(set(self.models))
                or (
                    self.development_scope != "auto"
                    and self.profile not in ("Adaptive Custom", "Continuous Adaptive")
                )
                or self.large
            ):
                raise ValueError(
                    "Adaptive использует закреплённый многолетний снимок BTCUSDT и проверенные размеры моделей"
                )
            self.end = date(2026, 12, 12)
            self.compute_seconds = PROFILES[self.profile] or self.compute_seconds
            if self.total_seconds not in (None, self.compute_seconds):
                raise ValueError("Один wall deadline для Adaptive")
            self.total_seconds = self.compute_seconds
            return self
        yesterday = datetime.now(UTC).date() - timedelta(days=1)
        if self.end is None:
            self.end = (
                min(self.start + timedelta(days=6), yesterday)
                if self.profile == "Smoke"
                else yesterday
            )
        if not date(2019, 1, 1) <= self.start < self.end <= yesterday or len(
            self.models
        ) != len(set(self.models)):
            raise ValueError("Проверьте диапазон завершённых дат UTC и набор моделей")
        self.compute_seconds = {
            "Smoke": 600,
            "Night": 21600,
            "Autonomous 24h": 86400,
        }.get(self.profile, self.compute_seconds)
        self.total_seconds = self.total_seconds or self.compute_seconds + 21600
        if self.total_seconds < self.compute_seconds:
            raise ValueError("Общий лимит меньше вычислительного")
        return self


def folder(job):
    return store.STATE / "campaigns" / store.safe_id(job)


def read_or(path, default):
    return store.read(path) if path.is_file() else default


def version():
    root = Path(__file__).resolve().parents[1]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        git = root / ".git"
        try:
            head = (git / "HEAD").read_text(encoding="ascii").strip()
            if head.startswith("ref: refs/"):
                ref = head.removeprefix("ref: ")
                if ".." in Path(ref).parts:
                    return "unknown"
                head = (git / ref).read_text(encoding="ascii").strip()
            if len(head) == 40 and all(c in "0123456789abcdef" for c in head):
                return head
        except (OSError, UnicodeError):
            pass
        return "unknown"


def compact(row):
    return {
        **{k: v for k, v in row.items() if k not in ("shadow", "meta")},
        "finance": {k: v for k, v in row["finance"].items() if k != "curve"},
    }


def exports(dest, stage, state):
    from .campaign_trials import ranking

    rows = state["results"]
    ranks = ranking(rows)
    leaders = [
        r for r in ranks if r["candidate"].startswith("HALL") and r["all_better"]
    ]
    bases = [
        r["delta"]
        for r in ranks
        if r["candidate"] in ("Ridge", "LightGBM", "Zero", "Momentum")
        and r["folds"] == 3
    ]
    verdict = "Преимущество не подтверждено"
    if (
        stage == "report"
        and len(bases) == 4
        and any(r["delta"] < min(bases) for r in leaders)
    ):
        verdict = "Снижение MAE на development-фолдах. Финальная проверка закрыта."
    report = dict(
        id=dest.name,
        stage=stage,
        verdict=verdict,
        ranking=ranks,
        **{k: v for k, v in state.items() if k not in ("stage", "id", "ranking")},
    )
    path = dest / "reports" / stage
    store.save(path.with_suffix(".json"), report)
    csvbuf = io.StringIO()
    fields = [
        "scope",
        "candidate",
        "fold",
        "seed",
        "rows",
        "parameters",
        "mae",
        "zero_mae",
        "delta",
        "trades",
        "gross",
        "net",
        "drawdown",
        "turnover",
        "fees",
        "funding",
        "execution_cost",
        "profit_factor",
        "sharpe",
        "stress_net",
        "buy_hold_gross_equal_exposure",
        "no_trade_net",
    ]
    writer = csv.DictWriter(csvbuf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow({**r, **r["finance"]})
    if not rows:
        csvbuf = io.StringIO()
        data_writer = csv.writer(csvbuf)
        data_writer.writerow(["stage", "metric", "value"])
        for group in ("progress", "quality", "benchmark"):
            for key, val in state.get(group, {}).items():
                if isinstance(val, (str, int, float)):
                    data_writer.writerow([stage, group + "." + key, val])
        for key, val in state["stages"].get(stage, {}).items():
            data_writer.writerow([stage, key, val])
    store.atomic(path.with_suffix(".csv"), csvbuf.getvalue().encode("utf-8-sig"))
    mk = [
        "# HALL QUANT LAB · " + LABELS[STAGES.index(stage)],
        verdict,
        f"Кампания {dest.name} · Binance Vision · CC BY-NC-SA 4.0",
        f"Снимок {state.get('snapshot', '—')}. Горизонт 300 с, последние 15% закрыты.",
        "Критерий отбора — MAE в базисных пунктах. Два лучших кандидата раннего блока проходят три последующих фолда. Среднее по seeds внутри каждого фолда.",
        "Исполнение сценарное на Binance USD-M. Номинал 100 USDT, плечо 1, старт 10 000 USDT. Заполнение на первом доступном открытии после задержки. Удвоенные издержки — стресс. Funding по опубликованным ставкам и последнему закрытому mark.",
        "Sharpe считается по дневным лог-доходностям equity в UTC, rf=0, множитель √365, минимум 20 полных суток. N/A при недостатке наблюдений.",
        "| Кандидат | Фолды | Прогоны | Δ MAE, б.п. |",
        "|---|---:|---:|---:|",
    ]
    rec = state["stages"].get(stage, {})
    summary = [
        f"Этап «{LABELS[STAGES.index(stage)]}» · {rec.get('status', '—')}, попыток {rec.get('attempts', 0)}."
    ]
    if rec.get("ended") and rec.get("started"):
        summary.append(
            f"Между началом и завершением этапа прошло {rec['ended'] - rec['started']:.1f} с."
        )
    if state.get("partial"):
        summary.append("Остановлено: " + state["partial"])
    if stage == "download":
        summary.append(
            f"Обработано архивов: {state.get('progress', {}).get('done', 0)}."
        )
    if q := state.get("quality"):
        summary.append(
            f"Покрытие {q['rows']:,} минут. Пропущено {q['missing_minutes']} минут. Проверено архивов: {q['archives']}."
        )
    if state.get("features"):
        summary.append(f"Входных признаков: {len(state['features'])}.")
    if bench := state.get("benchmark"):
        summary.append(
            f"Бенчмарк {bench.get('gpu') or 'CPU'}. Batch TCN {bench['batch']}, расчётная эпоха {bench['epoch_s']:.2f} с."
        )
    summary.append(f"Завершено сравнительных прогонов: {len(rows)}.")
    mk[2] += " " + " ".join(summary)
    mk.extend(
        f"| {r['candidate']} | {r['folds']} | {r['trials']} | {r['delta']:.4f} |"
        for r in ranks
    )
    mk += [
        "",
        "Следующее исследование — проверить устойчивость по отдельным рыночным режимам на development. Финальный holdout требует отдельного решения.",
        "Ошибки: " + str(state["errors"]),
        "Этапы: " + str(state["stages"]),
    ]
    store.atomic(
        path.with_suffix(".md"),
        ("\n\n".join(mk[:7]) + "\n\n" + "\n".join(mk[7:])).encode(),
    )
    lines = [
        "<!doctype html><meta charset=utf-8><title>HALL · Исследование</title><style>body{background:#101820;color:#e5ebe8;font:15px system-ui;max-width:1000px;margin:40px auto}figure{display:inline-block}small{color:#adbdb5}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #364640}</style>",
        "<h1>" + html.escape(mk[0][2:]) + "</h1>",
        "".join("<p>" + html.escape(v) + "</p>" for v in mk[1:7]),
        "<table><tr><th>Кандидат</th><th>Фолды</th><th>Δ MAE, б.п.</th></tr>",
    ]
    lines.extend(
        f"<tr><td>{html.escape(r['candidate'])}</td><td>{r['folds']}</td><td>{r['delta']:.4f}</td></tr>"
        for r in ranks
    )
    lines.append("</table>")
    if rows:
        lines.append(
            "<h2>Внешние оценки и сценарная экономика</h2><table><tr><th>Кандидат</th><th>Фолд / seed</th><th>MAE, б.п.</th><th>Сделки</th><th>Net, USDT</th><th>Net при двойных затратах</th></tr>"
        )
        for r in rows:
            net = r["finance"]["net"]
            stress = r["stress_net"]
            cells = [
                r["candidate"],
                f"{r['fold']} / {r['seed']}",
                round(r["mae"], 4),
                r["finance"]["trades"],
                round(net, 4) if net is not None else "N/A",
                round(stress, 4) if stress is not None else "N/A",
            ]
            lines.append(
                "<tr>"
                + "".join("<td>" + html.escape(str(v)) + "</td>" for v in cells)
                + "</tr>"
            )
        lines.append("</table>")
    for r in rows:
        curve = r["finance"]["curve"]
        if not curve:
            continue
        vals = [v[1] for v in curve]
        lo, hi = min(vals), max(vals)
        pts = " ".join(
            f"{i * 260 / max(1, len(vals) - 1):.1f},{50 - 45 * (v - lo) / max(1e-8, hi - lo):.1f}"
            for i, v in enumerate(vals)
        )
        lines.append(
            f"<figure><figcaption>{html.escape(r['candidate'])} · fold {r['fold']} · seed {r['seed']}</figcaption><svg width='265' height='55'><polyline points='{pts}' fill='none' stroke='#66d3a1'/></svg><br><small>Equity {lo:.2f}…{hi:.2f} USDT</small></figure>"
        )
    lines.append(
        "<p>"
        + html.escape(mk[-3])
        + "</p><pre>"
        + html.escape(str(state["errors"]))
        + "</pre>"
    )
    store.atomic(path.with_suffix(".html"), "".join(lines).encode())


class Halt(Exception):
    pass


def execute(job, cfg):
    from .adaptive_policy import PROFILES

    if cfg["profile"] in PROFILES:
        from .adaptive import execute_adaptive

        return execute_adaptive(job, cfg)
    from . import campaign_data as cd
    from . import campaign_trials as ct
    from . import futures

    dest = folder(job)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "progress.json"
    initial = {
        "id": job,
        "code": version(),
        "config": cfg,
        "seeds": [42] if cfg["profile"] == "Smoke" else [42, 137],
        "stage": STAGES[0],
        "stages": {},
        "results": [],
        "errors": [],
        "tasks": {},
        "holdout": "locked",
        "feature_version": cd.FEATURE_VERSION,
    }
    state = read_or(path, initial)
    if state["feature_version"] != cd.FEATURE_VERSION:
        raise ValueError("Версия признаков изменилась во время кампании")
    if state["code"] != initial["code"]:
        state.setdefault("resumed_code", []).append(initial["code"])
    last = 0.0

    def save():
        state["updated"] = time.time()
        store.save(path, state)

    def tick():
        nonlocal last
        if (dest / "interrupt.json").exists():
            raise Halt(
                read_or(dest / "interrupt.json", {}).get("reason", "interrupted")
            )
        if time.monotonic() - last > 1:
            (dest / "pulse").touch()
            last = time.monotonic()

    def trace(kind, body):
        tick()
        store.emit(job, kind, body)
        if kind in ("epoch", "checkpoint", "resume"):
            state["live"] = {**state.get("live", {}), **body}
            save()

    def transfer(body):
        state["progress"] = body
        save()

    def stage(name, fn):
        tick()
        if state["stages"].get(name, {}).get("status") == "completed":
            if not all(
                (dest / "reports" / (name + "." + ext)).is_file()
                for ext in ("json", "md", "csv", "html")
            ):
                exports(dest, name, state)
            return
        state.update(stage=name, progress={}, active=None, live={})
        store.atomic(dest / "stage.txt", name.encode())
        rec = state["stages"].setdefault(name, {})
        rec.update(
            status="running",
            started=rec.get("started", time.time()),
            attempts=rec.get("attempts", 0) + 1,
        )
        save()
        trace("stage", {"stage": name})
        try:
            fn()
        except Halt:
            raise
        except Exception as exc:
            rec.update(status="failed", error=str(exc), ended=time.time())
            save()
            exports(dest, name, state)
            raise
        rec.update(status="completed", ended=time.time())
        save()
        exports(dest, name, state)

    def download():
        p = futures.download(
            cfg["symbol"],
            date.fromisoformat(cfg["start"]),
            date.fromisoformat(cfg["end"]),
            transfer,
            tick,
        )
        store.save(dest / "sources.json", p)

    def verify():
        m = futures.verify(store.read(dest / "sources.json"))
        state["snapshot"] = m["id"]
        state["quality"] = {
            k: m[k]
            for k in (
                "rows",
                "first",
                "last",
                "missing_minutes",
                "unpublished_tail_minutes",
                "attribution",
            )
        }
        state["quality"]["archives"] = len(m["parts"])

    stage("download", download)
    stage("verify", verify)
    m = store.read(futures.root() / "snapshots" / state["snapshot"] / "manifest.json")
    b, x, y, names = cd.build(m)
    small = cfg["profile"] == "Smoke"

    @lru_cache(maxsize=1)
    def fold_sample(f):
        return cd.sample(b, x, y, f, small)

    def prepare():
        state.update(features=names, holdout_start=b["holdout_time"], folds=[])
        for f in range(4):
            s = fold_sample(f)
            state["folds"].append(
                {
                    "fold": f,
                    "bounds": s.bounds,
                    "counts": {k: len(v) for k, v in s.splits.items()},
                }
            )
            tick()

    stage("preprocess", prepare)
    grid = ct.candidates(cfg)
    stage(
        "benchmark",
        lambda: state.update(
            benchmark=ct.benchmark(fold_sample(0), m, tick, grid, dest)
        ),
    )

    def trials(items):
        state["queue"] = [f"{c['key']}_f{f}_s{seed}" for c, f, seed in items]
        for c, f, seed in items:
            key = f"{c['key']}_f{f}_s{seed}"
            tick()
            rec = state["tasks"].setdefault(key, {"status": "queued", "attempts": 0})
            resultfile = dest / "trials" / key / "result.json"
            if resultfile.exists():
                row = store.read(resultfile)
                if not any(r["task"] == key for r in state["results"]):
                    state["results"].append(row)
                rec["status"] = "completed"
                continue
            if rec["attempts"] >= 2:
                if rec["status"] != "failed":
                    rec.update(status="failed", error="Дважды прерван дочерний процесс")
                    state["errors"].append(
                        {
                            "task": key,
                            "message": rec["error"],
                            "attempt": rec["attempts"],
                        }
                    )
                    save()
                continue
            state.update(active=key, live={})
            while rec["attempts"] < 2:
                rec.update(
                    status="running", started=time.time(), attempts=rec["attempts"] + 1
                )
                save()
                try:
                    probe = (
                        state["benchmark"]
                        .get("by_model", {})
                        .get(f"{c['model']}-{c.get('width')}", state["benchmark"])
                    )
                    row = ct.trial(
                        resultfile.parent,
                        m,
                        b,
                        fold_sample(f),
                        names,
                        c,
                        f,
                        seed,
                        cfg,
                        probe["batch"],
                        trace,
                        tick,
                    )
                    row["task"] = key
                    row["code"] = initial["code"]
                    store.save(resultfile, row)
                    state["results"].append(row)
                    rec.update(status="completed", ended=time.time())
                    break
                except Halt:
                    rec["attempts"] -= 1
                    rec["status"] = "checkpoint"
                    save()
                    raise
                except Exception as exc:  # noqa: BLE001 - isolate a failed model and persist its traceback
                    import traceback

                    traceback.print_exc()
                    rec.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    state["errors"].append(
                        {
                            "task": key,
                            "message": rec["error"],
                            "attempt": rec["attempts"],
                        }
                    )
                    save()
            save()

    baselines = [
        {"key": k, "model": k} for k in ("Zero", "Momentum", "Ridge", "LightGBM")
    ]
    stage("baseline", lambda: trials([(c, f, 42) for f in range(4) for c in baselines]))
    stage("screening", lambda: trials([(c, 0, 42) for c in grid]))

    def walk():
        by_key = {c["key"]: c for c in grid}
        scored = sorted(
            (
                r
                for r in state["results"]
                if r["fold"] == 0 and r["candidate"] in by_key
            ),
            key=lambda r: (r["mae"], r["candidate"]),
        )
        if not scored:
            raise ValueError("Ни один нейросетевой кандидат не завершил отбор")
        winners = [by_key[r["candidate"]] for r in scored[:2]]
        state["promoted"] = [c["key"] for c in winners]
        trials(
            [
                (c, f, seed)
                for seed in state["seeds"]
                for f in (1, 2, 3)
                for c in winners
            ]
        )
        if cfg.get("large") and winners[0]["model"] == "HALL-TCN" and not small:
            clocks = read_or(dest / "clock.json", {})
            remaining = clocks.get("limit", cfg["compute_seconds"]) - clocks.get(
                "compute", 0
            )
            for width in (456, 640):
                if remaining < state["benchmark"]["epoch_s"] * (width / 64) ** 2 * 24:
                    break
                item = {
                    "model": "HALL-TCN",
                    "width": width,
                    "lr": 0.0002,
                    "key": f"HALL-TCN-extra-{width}",
                }
                trials([(item, 0, 42)])
                remaining = clocks.get("limit", cfg["compute_seconds"]) - read_or(
                    dest / "clock.json", {}
                ).get("compute", 0)

    stage("walk-forward", walk)
    stage("report", lambda: state.update(ranking=ct.ranking(state["results"])))
    return {
        "snapshot": m["id"],
        "trials": len(state["results"]),
        "errors": len(state["errors"]),
    }


def child(job):
    import threading

    import psutil
    from filelock import FileLock

    parent = psutil.Process(int(os.environ["HALL_SUPERVISOR"]))

    def guard():
        while parent.is_running():
            time.sleep(1)
        os._exit(73)

    threading.Thread(target=guard, daemon=True).start()
    with FileLock(folder(job) / "child.lock", timeout=10):
        with store.db() as con:
            cfg = con.execute("SELECT config FROM jobs WHERE id=?", (job,)).fetchone()[
                0
            ]
        import json

        try:
            result = execute(job, json.loads(cfg))
            store.save(
                folder(job) / "exit.json", {"status": "completed", "result": result}
            )
        except Halt as exc:
            store.save(folder(job) / "exit.json", {"status": str(exc)})
        except Exception as exc:
            store.save(
                folder(job) / "exit.json",
                {"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
            )
            raise


if __name__ == "__main__":
    from .runtime_log import redirect

    redirect(folder(sys.argv[1]) / "research.log")
    child(store.safe_id(sys.argv[1]))
