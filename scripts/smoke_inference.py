"""Standalone inference check without the UI.

Usage (from the project folder):
    python scripts/smoke_inference.py            # live Binance data
    python scripts/smoke_inference.py --sample   # synthetic sample data
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import market_data as md  # noqa: E402
import kronos_model as km  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--horizon", type=int, default=km.DEFAULT_HORIZON)
    args = ap.parse_args()

    cs = md.load_candles("sample" if args.sample else "binance")
    print(f"source={cs.source} candles={len(cs.df)} dropped_open={cs.dropped_open_candles}")
    print("first API-derived row:\n", cs.df.iloc[0].to_dict())

    t0 = time.perf_counter()
    predictor = km.load_predictor()
    print(f"model load: {time.perf_counter() - t0:.1f}s  versions={km.describe_versions()}")

    res = km.predict_candles(predictor, cs.df, args.horizon, data_id=cs.data_id)
    print(f"input shape: {cs.df[md.VALUE_COLUMNS].shape} -> output shape: {res.candles[md.VALUE_COLUMNS].shape}")
    print(f"last real candle open (UTC):  {res.last_input_time}")
    print(f"first forecast open (UTC):    {res.candles['timestamp'].iloc[0]}")
    print(f"inference time: {res.elapsed_s:.2f}s  ohlc_fixed_rows={res.ohlc_fixed_rows}")
    print(res.candles.to_string(index=False))


if __name__ == "__main__":
    main()
