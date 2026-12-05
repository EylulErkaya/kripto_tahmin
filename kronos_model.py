"""Kronos model layer: load Kronos-mini once, build future timestamps, run forecasts.

Independent of Streamlit. The UI wraps `load_predictor` with st.cache_resource so
the weights are loaded only once per process.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Windows without Developer Mode cannot create symlinks; HF cache still works, only warns.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

KRONOS_REPO_DIR = Path(__file__).resolve().parent / "vendor" / "Kronos"
if str(KRONOS_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(KRONOS_REPO_DIR))

from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402  (upstream package)

from market_data import INTERVAL_DELTA, PRICE_COLUMNS, VALUE_COLUMNS  # noqa: E402

KRONOS_CODE_COMMIT = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
MODEL_ID = "NeoQuasar/Kronos-mini"
MODEL_REVISION = "f4e68697d9d5aed55cef5c96aabc3376bcad9f81"
TOKENIZER_ID = "NeoQuasar/Kronos-Tokenizer-2k"
TOKENIZER_REVISION = "26966d0035065a0cae0ebad7af8ece35bc1fb51c"
MAX_CONTEXT = 2048  # Kronos-mini limit (upstream README); our 256 candles fit easily

HORIZON_OPTIONS = {1: "1 mum (2 saat)", 3: "3 mum (6 saat)", 6: "6 mum (12 saat)"}
DEFAULT_HORIZON = 3


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling settings passed to KronosPredictor.predict.

    T (temperature) and top_p control randomness. sample_count is the number of
    sampled paths averaged together: CPU time grows roughly linearly with it.
    """

    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int = 0
    sample_count: int = 1
    seed: int = 42


@dataclass
class ForecastResult:
    candles: pd.DataFrame        # columns: timestamp + open/high/low/close/volume/amount
    horizon: int
    data_id: str                 # which input window produced it
    last_input_time: pd.Timestamp
    sampling: SamplingConfig
    elapsed_s: float
    ohlc_fixed_rows: int


def load_predictor(device: str = "cpu") -> KronosPredictor:
    """Download (first run) and load tokenizer + model, return a ready predictor."""
    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID, revision=TOKENIZER_REVISION)
    model = Kronos.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.eval()
    model.eval()  # config has dropout 0.2; eval() disables it for inference
    return KronosPredictor(model, tokenizer, device=device, max_context=MAX_CONTEXT)


def make_future_timestamps(last_open_time: pd.Timestamp, steps: int,
                           interval: pd.Timedelta = INTERVAL_DELTA) -> pd.Series:
    """Open times of the next `steps` candles after the last closed candle.

    Last closed candle 08:00-10:00 (open 08:00) -> first forecast candle opens 10:00.
    """
    if steps < 1:
        raise ValueError("steps >= 1 olmalı")
    return pd.Series([last_open_time + interval * (i + 1) for i in range(steps)], name="timestamp")


def enforce_ohlc_consistency(pred: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """The model predicts O, H, L, C independently, so H may fall below O/C.

    We set high = max(open, high, close) and low = min(open, low, close). Returns the
    number of rows changed so the UI can report it.
    """
    out = pred.copy()
    new_high = out[["open", "high", "close"]].max(axis=1)
    new_low = out[["open", "low", "close"]].min(axis=1)
    changed = int(((new_high != out["high"]) | (new_low != out["low"])).sum())
    out["high"], out["low"] = new_high, new_low
    return out, changed


def check_forecast(pred: pd.DataFrame, expected_ts: pd.Series) -> None:
    """Validate length, timestamps and numeric sanity of a forecast."""
    if len(pred) != len(expected_ts):
        raise RuntimeError(f"Model {len(expected_ts)} yerine {len(pred)} satır döndürdü.")
    if not (pred["timestamp"].reset_index(drop=True) == expected_ts.reset_index(drop=True)).all():
        raise RuntimeError("Tahmin zaman damgaları beklenen gelecek mum zamanlarıyla uyuşmuyor.")
    vals = pred[PRICE_COLUMNS].to_numpy()
    if not np.isfinite(vals).all() or (vals <= 0).any():
        raise RuntimeError("Model sonlu/pozitif olmayan fiyat üretti.")


def _to_frame(raw: pd.DataFrame, future_ts: pd.Series) -> pd.DataFrame:
    df = raw.reset_index(drop=True)[VALUE_COLUMNS].copy()
    df.insert(0, "timestamp", future_ts.reset_index(drop=True))
    return df


def predict_candles(predictor: KronosPredictor, candles: pd.DataFrame, horizon: int,
                    sampling: SamplingConfig = SamplingConfig(), data_id: str = "") -> ForecastResult:
    """Forecast `horizon` candles after the last row of `candles` (closed candles only)."""
    x_df = candles[VALUE_COLUMNS].reset_index(drop=True)
    x_ts = candles["timestamp"].reset_index(drop=True)
    future_ts = make_future_timestamps(x_ts.iloc[-1], horizon)

    torch.manual_seed(sampling.seed)
    start = time.perf_counter()
    raw = predictor.predict(
        df=x_df, x_timestamp=x_ts, y_timestamp=future_ts, pred_len=horizon,
        T=sampling.temperature, top_k=sampling.top_k, top_p=sampling.top_p,
        sample_count=sampling.sample_count, verbose=False,
    )
    elapsed = time.perf_counter() - start

    pred = _to_frame(raw, future_ts)
    pred, fixed = enforce_ohlc_consistency(pred)
    check_forecast(pred, future_ts)
    return ForecastResult(pred, horizon, data_id, x_ts.iloc[-1], sampling, elapsed, fixed)


def predict_many(predictor: KronosPredictor, windows: list[pd.DataFrame], horizon: int,
                 sampling: SamplingConfig = SamplingConfig(), chunk_size: int = 32) -> list[pd.DataFrame]:
    """Batch forecast for several equal-length windows (used by the backtest).

    Windows are sent in chunks of `chunk_size` to keep RAM bounded on long backtests.
    The seed is set once, so results depend on the chunk size as well as the seed.
    """
    x_list = [w[VALUE_COLUMNS].reset_index(drop=True) for w in windows]
    xts_list = [w["timestamp"].reset_index(drop=True) for w in windows]
    yts_list = [make_future_timestamps(ts.iloc[-1], horizon) for ts in xts_list]
    torch.manual_seed(sampling.seed)
    raws = []
    for i in range(0, len(x_list), chunk_size):
        raws += predictor.predict_batch(
            x_list[i:i + chunk_size], xts_list[i:i + chunk_size], yts_list[i:i + chunk_size],
            pred_len=horizon, T=sampling.temperature, top_k=sampling.top_k, top_p=sampling.top_p,
            sample_count=sampling.sample_count, verbose=False,
        )
    out = []
    for raw, yts in zip(raws, yts_list):
        pred, _ = enforce_ohlc_consistency(_to_frame(raw, yts))
        check_forecast(pred, yts)
        out.append(pred)
    return out


def describe_versions() -> dict:
    return {"kronos_code_commit": KRONOS_CODE_COMMIT, "model": f"{MODEL_ID}@{MODEL_REVISION[:7]}",
            "tokenizer": f"{TOKENIZER_ID}@{TOKENIZER_REVISION[:7]}", "torch": torch.__version__}


def sampling_as_dict(s: SamplingConfig) -> dict:
    return asdict(s)
