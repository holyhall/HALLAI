"""Проверенное чтение прогнозов закрытых development-испытаний."""

import io
from zipfile import BadZipFile, ZipFile

import numpy as np

from . import store
from .adaptive_policy import SEALED_AT
from .trial_metrics import fingerprint, stamps_hash


def read_prediction(root, row, boundary=SEALED_AT):
    if row.get("scope") not in (
        "screening",
        "refinement",
        "scale",
        "scale-final",
        "predictive-scale",
        "confirmation",
        "walk-forward",
    ):
        raise ValueError("Недопустимая область прогноза")
    context = row["context"]
    horizon = context["horizon"]
    path = root / "trials" / store.safe_id(row["task"]) / "predictions.npz"
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError("Прогноз находится за пределами кампании")
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("Превышен лимит размера одного NPZ")
    raw = path.read_bytes()
    if store.digest(raw) != row["predictions_sha256"]:
        raise ValueError("SHA-256 прогноза не совпал")
    try:
        with ZipFile(io.BytesIO(raw)) as archive:
            if sum(member.file_size for member in archive.infolist()) > 32 * 1024**2:
                raise ValueError("Превышен лимит распакованных прогнозов")
    except BadZipFile as exc:
        raise ValueError("Повреждённый NPZ") from exc
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        allowed = {
            "available_at",
            "forecast_bps",
            "logits",
            "quantiles",
            "inner_available_at",
            "inner_forecast_bps",
            "inner_logits",
            "inner_quantiles",
        }
        if set(z.files) - allowed:
            raise ValueError("В NPZ обнаружены незарегистрированные массивы")
        arrays = {name: z[name] for name in z.files}
    for prefix in ("", "inner_"):
        ts = arrays.get(prefix + "available_at")
        if ts is None and prefix:
            if any(k.startswith(prefix) for k in arrays):
                raise ValueError("Внутренние прогнозы без timestamps")
            continue
        pred = arrays[prefix + "forecast_bps"]
        if (
            ts is None
            or ts.ndim != 1
            or not len(ts)
            or ts.dtype.kind not in "iu"
            or pred.shape != ts.shape
            or not np.isfinite(pred).all()
            or np.any(ts[1:] <= ts[:-1])
            or int(ts[-1]) + horizon + 120 >= boundary
        ):
            raise ValueError("Границы или значения прогноза некорректны")
        for name in ("logits", "quantiles"):
            value = arrays.get(prefix + name)
            if value is not None and (
                value.shape != (len(ts), 3) or not np.isfinite(value).all()
            ):
                raise ValueError("Некорректная форма вероятностей или квантилей")
    ts = arrays["available_at"]
    protocol = fingerprint(
        [context["dataset_hash"], stamps_hash(ts), [horizon], "MAE-bps/1"]
    )
    if (
        len(ts) != row["rows"]
        or (ts[0], ts[-1]) != (row["start"], row["end"])
        or protocol != context["evaluation_protocol"]
    ):
        raise ValueError("Временной протокол не совпал с записью испытания")
    inner = arrays.get("inner_available_at")
    if inner is not None:
        decision = row["decision"]
        if (inner[0], inner[-1]) != (
            decision["inner_start"],
            decision["inner_end"],
        ) or int(inner[-1]) + horizon + 120 >= int(ts[0]):
            raise ValueError("Калибровка пересекает оценочный блок")
    return raw, arrays


def indices(market, times):
    available = market["available_at"]
    ix = np.searchsorted(available, times)
    if np.any(ix >= len(available)) or not np.array_equal(available[ix], times):
        raise ValueError("Прогноз не совпадает с временной шкалой снимка")
    return ix


def read_meta(root, row, name, digest, boundary):
    schemas = {
        "meta_oof.npz": {"available_at", "base_forecast_bps", "fit_block"},
        "meta_oof_labels.npz": {"available_at", "net_bps", "label_end", "known"},
        "meta_eval.npz": {
            "available_at",
            "expected_net_bps",
            "probability_positive_net",
            "diagnostic_action",
        },
    }
    if name not in schemas:
        raise ValueError("Неизвестный тип артефакта Meta")
    path = root / "trials" / store.safe_id(row["task"]) / name
    if (
        not path.resolve().is_relative_to(root.resolve())
        or path.stat().st_size > 4 * 1024**2
    ):
        raise ValueError("Недопустимый артефакт Meta")
    raw = path.read_bytes()
    if store.digest(raw) != digest:
        raise ValueError("SHA-256 Meta не совпал")
    with ZipFile(io.BytesIO(raw)) as archive:
        if sum(a.file_size for a in archive.infolist()) > 4 * 1024**2:
            raise ValueError("Размер массивов Meta превышает лимит")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        if set(data.files) != schemas[name]:
            raise ValueError("Несовместимая схема Meta")
        ts = data["available_at"]
        if (
            ts.ndim != 1
            or ts.dtype.kind not in "iu"
            or not len(ts)
            or np.any(ts[1:] <= ts[:-1])
            or int(ts[-1]) + row["context"]["horizon"] + 120 >= boundary
        ):
            raise ValueError("Недопустимая временная граница Meta")
        if name == "meta_eval.npz":
            if int(ts[0]) < row["start"] or int(ts[-1]) > row["end"]:
                raise ValueError("Внешние прогнозы Meta вне разрешённого окна")
        elif int(ts[-1]) + row["context"]["horizon"] >= row["decision"]["inner_start"]:
            raise ValueError("OOF Meta пересекает внутреннюю калибровку")
        if name == "meta_oof_labels.npz":
            known, end = data["known"], data["label_end"]
            if (
                known.shape != (len(ts), 2)
                or known.dtype.kind != "b"
                or end.shape != known.shape
                or end.dtype.kind not in "iu"
                or not np.array_equal(known, np.isfinite(data["net_bps"]))
                or np.any((end >= boundary) & known)
                or np.any((end < ts[:, None]) & known)
            ):
                raise ValueError("Недопустимые метки Meta")
    return raw
