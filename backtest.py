"""Walk-forward evaluation: Kronos close forecast vs. "last close stays constant".

At each evaluation point (origin) the model sees only candles that were closed at
that moment; the next `horizon` candles are the targets. Both forecasts are scored
on exactly the same targets with MAE in USDT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from market_data import CONTEXT_CANDLES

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


def build_eval_points(history: pd.DataFrame, horizon: int, n_points: int = DEFAULT_EVAL_POINTS,
                      stride: int = DEFAULT_STRIDE, context: int = CONTEXT_CANDLES) -> list[EvalPoint]:
    """Pick the latest `n_points` origins whose targets are all already closed candles."""
    h = history.reset_index(drop=True)
    last_origin = len(h) - 1 - horizon
    origins = [last_origin - k * stride for k in range(n_points)]
    origins = sorted(o for o in origins if o - context + 1 >= 0)
    if not origins:
        raise ValueError(
            f"Değerlendirme için yeterli geçmiş yok: {len(h)} mum var, en az {context + horizon} gerekli."
        )
    points = []
    for o in origins:
        inputs = h.iloc[o - context + 1: o + 1]
        targets = h.iloc[o + 1: o + 1 + horizon]
        # Leakage guard: no target candle may be part of (or before) the input window.
        assert inputs["timestamp"].max() < targets["timestamp"].min()
        assert len(inputs) == context and len(targets) == horizon
        points.append(EvalPoint(h["timestamp"].iloc[o], inputs, targets))
    return points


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
