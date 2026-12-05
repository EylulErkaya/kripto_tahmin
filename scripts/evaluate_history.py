"""Extended walk-forward evaluation on a long Binance history (no UI).

Example (from the project folder, venv active):
    python scripts/evaluate_history.py                       # defaults below
    python scripts/evaluate_history.py --sample-count 5      # average 5 sampled paths
    python scripts/evaluate_history.py --max-points 50       # quick run

Defaults: history from 2025-09-10 (the day after the Kronos-mini weights were
published, so no evaluated candle can be in its pre-training data), horizon 6,
one origin every 12 candles (24 h) so target windows never overlap.
Results are printed and written to results/ as CSV.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import backtest as bt  # noqa: E402
import kronos_model as km  # noqa: E402
import market_data as md  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2025-09-10", help="history start date (UTC)")
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--stride", type=int, default=12, help="candles between evaluation origins")
    ap.add_argument("--max-points", type=int, default=None, help="limit to the newest N origins")
    ap.add_argument("--sample-count", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    if args.stride < args.horizon:
        print(f"UYARI: stride ({args.stride}) < horizon ({args.horizon}); hedef pencereler örtüşür, "
              "güven aralığı olduğundan dar görünür.")

    t0 = time.perf_counter()
    hist = md.fetch_history(args.start)
    gaps = md.find_gaps(hist)
    print(f"data: {len(hist)} closed candles {hist.timestamp.iloc[0]} -> {hist.timestamp.iloc[-1]} UTC, "
          f"gaps: {len(gaps)} ({time.perf_counter() - t0:.1f}s)")
    if len(gaps):
        print(gaps.to_string(index=False))

    points, skipped = bt.build_eval_points(hist, args.horizon, args.max_points, args.stride, return_skipped=True)
    print(f"origins: {len(points)} used, {skipped} skipped (window crosses a gap) | "
          f"{points[0].origin_time:%Y-%m-%d %H:%M} .. {points[-1].origin_time:%Y-%m-%d %H:%M} UTC")

    sampling = km.SamplingConfig(sample_count=args.sample_count, seed=args.seed)
    predictor = km.load_predictor()
    t1 = time.perf_counter()
    detail = bt.run_backtest(points, args.horizon, lambda ws, h: km.predict_many(predictor, ws, h, sampling))
    print(f"inference: {time.perf_counter() - t1:.1f}s | sampling: {km.sampling_as_dict(sampling)}")

    summary = bt.summarize(detail)
    paired = bt.paired_comparison(detail)
    pd.set_option("display.width", 200)
    print("\nMAE (USDT):")
    print(summary.round(2).to_string(index=False))
    print("\nPaired difference per step (model error - reference error, USDT; negative = model better):")
    print(paired.round(3).to_string(index=False))

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    tag = f"h{args.horizon}_s{args.stride}_sc{args.sample_count}_seed{args.seed}"
    detail.to_csv(out / f"detail_{tag}.csv", index=False)
    summary.to_csv(out / f"summary_{tag}.csv", index=False)
    paired.to_csv(out / f"paired_{tag}.csv", index=False)
    print(f"\nCSV files written to {out}")


if __name__ == "__main__":
    main()
