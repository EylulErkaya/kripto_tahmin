"""Walk-forward evaluation: Kronos close forecast vs. "last close stays constant".

At each evaluation point (origin) the model sees only candles that were closed at
that moment; the next `horizon` candles are the targets. Both forecasts are scored
on exactly the same targets with MAE in USDT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from market_data import CONTEXT_CANDLES, INTERVAL_DELTA

DEFAULT_EVAL_POINTS = 8   # small on purpose: CPU cost grows linearly
DEFAULT_STRIDE = 6        # candles between origins (12 hours)

ForecastFn = Callable[[list[pd.DataFrame], int], list[pd.DataFrame]]


@dataclass
class EvalPoint:
    origin_time: pd.Timestamp       # open time of the last input candle
    inputs: pd.DataFrame
    targets: pd.DataFrame


def required_history(n_points: int, horizon: int, stride: int = DEFAULT_STRIDE,
                     context: int = CONTEXT_CANDLES) -> int:
    """Closed candles needed so that every origin has a full context and full targets."""
    return context + (n_points - 1) * stride + horizon


def _is_contiguous(ts: pd.Series) -> bool:
    return bool((ts.diff().dropna() == INTERVAL_DELTA).all())


def build_eval_points(history: pd.DataFrame, horizon: int, n_points: int | None = DEFAULT_EVAL_POINTS,
                      stride: int = DEFAULT_STRIDE, context: int = CONTEXT_CANDLES,
                      return_skipped: bool = False):
    """Pick origins every `stride` candles, newest first, whose targets are already closed.

    n_points=None uses every possible origin in the history. Windows (inputs + targets)
    that cross a data gap are skipped, never filled; with return_skipped=True the
    number of skipped origins is returned as well.
    """
    h = history.reset_index(drop=True)
    last_origin = len(h) - 1 - horizon
    origins = []
    o = last_origin
    while o - context + 1 >= 0 and (n_points is None or len(origins) < n_points):
        origins.append(o)
        o -= stride
    origins.sort()
    if not origins:
        raise ValueError(
            f"Değerlendirme için yeterli geçmiş yok: {len(h)} mum var, en az {context + horizon} gerekli."
        )
    points, skipped = [], 0
    for o in origins:
        inputs = h.iloc[o - context + 1: o + 1]
        targets = h.iloc[o + 1: o + 1 + horizon]
        # Leakage guard: no target candle may be part of (or before) the input window.
        assert inputs["timestamp"].max() < targets["timestamp"].min()
        assert len(inputs) == context and len(targets) == horizon
        if not _is_contiguous(pd.concat([inputs["timestamp"], targets["timestamp"]])):
            skipped += 1
            continue
        points.append(EvalPoint(h["timestamp"].iloc[o], inputs, targets))
    if not points:
        raise ValueError("Tüm değerlendirme pencereleri bir veri boşluğuna denk geliyor.")
    return (points, skipped) if return_skipped else points


def naive_forecast(inputs: pd.DataFrame, horizon: int) -> list[float]:
    """Reference: the last known close, repeated for every step."""
    return [float(inputs["close"].iloc[-1])] * horizon


def run_backtest(points: list[EvalPoint], horizon: int, forecast_fn: ForecastFn) -> pd.DataFrame:
    """Return one row per (origin, step) with actual, model and reference close."""
    preds = forecast_fn([p.inputs for p in points], horizon)
    rows = []
    for p, pred in zip(points, preds):
        ref = naive_forecast(p.inputs, horizon)
        for step in range(horizon):
            target = p.targets.iloc[step]
            if pred["timestamp"].iloc[step] != target["timestamp"]:
                raise RuntimeError("Model tahmini ile hedef mum zamanı uyuşmuyor.")
            rows.append({
                "origin_time": p.origin_time,
                "step": step + 1,
                "target_time": target["timestamp"],
                "actual_close": float(target["close"]),
                "model_close": float(pred["close"].iloc[step]),
                "reference_close": ref[step],
            })
    detail = pd.DataFrame(rows)
    detail["model_abs_err"] = (detail["model_close"] - detail["actual_close"]).abs()
    detail["reference_abs_err"] = (detail["reference_close"] - detail["actual_close"]).abs()
    return detail


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    """MAE per step plus an 'all steps' row; n_obs tells how many targets each MAE uses."""
    per_step = detail.groupby("step").agg(
        n_obs=("model_abs_err", "size"),
        model_mae=("model_abs_err", "mean"),
        reference_mae=("reference_abs_err", "mean"),
    ).reset_index()
    per_step["step"] = per_step["step"].astype(str)
    overall = pd.DataFrame([{
        "step": "tümü",
        "n_obs": len(detail),
        "model_mae": detail["model_abs_err"].mean(),
        "reference_mae": detail["reference_abs_err"].mean(),
    }])
    out = pd.concat([per_step, overall], ignore_index=True)
    out["model_better"] = out["model_mae"] < out["reference_mae"]
    return out


def paired_comparison(detail: pd.DataFrame) -> pd.DataFrame:
    """Per step: mean of (model error - reference error) with an approximate 95% interval.

    Negative diff = model better. Each origin is one paired observation. The interval
    assumes independent origins; use stride >= horizon so target windows do not
    overlap, and treat it as approximate because price errors are autocorrelated.
    """
    d = detail.assign(diff=detail["model_abs_err"] - detail["reference_abs_err"],
                      model_wins=detail["model_abs_err"] < detail["reference_abs_err"])
    g = d.groupby("step")
    out = pd.DataFrame({
        "n_obs": g.size(),
        "mean_diff": g["diff"].mean(),
        "ci95_half": 1.96 * g["diff"].std(ddof=1) / g.size() ** 0.5,
        "model_win_rate": g["model_wins"].mean(),
    }).reset_index()
    out["ci95_low"] = out["mean_diff"] - out["ci95_half"]
    out["ci95_high"] = out["mean_diff"] + out["ci95_half"]
    out["verdict"] = out.apply(
        lambda r: "model daha iyi" if r.ci95_high < 0 else ("referans daha iyi" if r.ci95_low > 0 else "ayırt edilemiyor"),
        axis=1)
    return out.drop(columns="ci95_half")
