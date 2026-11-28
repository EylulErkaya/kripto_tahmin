import pandas as pd
import pytest

import backtest as bt
import market_data as md

NOW = pd.Timestamp("2026-11-28 09:30", tz="UTC")


def history(n):
    return md.load_candles("sample", n_closed=n, strict=True, now_utc=NOW).df


# ---------------------------------------------------------------- future timestamps (no model needed)
def test_future_timestamps_follow_last_closed_candle():
    km = pytest.importorskip("kronos_model")
    ts = km.make_future_timestamps(pd.Timestamp("2026-11-28 08:00", tz="UTC"), 3)
    assert list(ts) == [pd.Timestamp(f"2026-11-28 {h}:00", tz="UTC") for h in (10, 12, 14)]


def test_ohlc_consistency_fix():
    km = pytest.importorskip("kronos_model")
    df = pd.DataFrame({"open": [100.0], "high": [99.0], "low": [101.0], "close": [100.5]})
    fixed, n = km.enforce_ohlc_consistency(df)
    assert n == 1 and fixed["high"].iloc[0] == 100.5 and fixed["low"].iloc[0] == 100.0


# ---------------------------------------------------------------- walk-forward (fake model)
def fake_forecast(windows, horizon):
    """Pretends to be the model; also records what it was given."""
    fake_forecast.seen = windows
    out = []
    for w in windows:
        last = w["timestamp"].iloc[-1]
        ts = [last + md.INTERVAL_DELTA * (i + 1) for i in range(horizon)]
        c = float(w["close"].iloc[-1]) + 10.0  # constant +10 USDT offset
        out.append(pd.DataFrame({"timestamp": ts, "open": c, "high": c, "low": c, "close": c}))
    return out


@pytest.mark.parametrize("horizon", [1, 3, 6])
def test_no_leakage_and_reference_mae(horizon):
    n_points, stride = 5, 6
    h = history(bt.required_history(n_points, horizon, stride))
    points = bt.build_eval_points(h, horizon, n_points, stride)
    assert len(points) == n_points
    detail = bt.run_backtest(points, horizon, fake_forecast)

    for p, w in zip(points, fake_forecast.seen):
        assert len(w) == md.CONTEXT_CANDLES
        assert w["timestamp"].max() < p.targets["timestamp"].min()   # targets never in input
        assert p.targets["timestamp"].iloc[0] == w["timestamp"].iloc[-1] + md.INTERVAL_DELTA

    # Reference MAE computed by hand: |last known close - actual close|
    manual = []
    for p in points:
        last_close = p.inputs["close"].iloc[-1]
        manual += [abs(last_close - a) for a in p.targets["close"]]
    summary = bt.summarize(detail)
    overall = summary[summary["step"] == "tümü"].iloc[0]
    assert overall["n_obs"] == n_points * horizon
    assert overall["reference_mae"] == pytest.approx(sum(manual) / len(manual))
    assert len(summary) == horizon + 1
    assert (summary.loc[summary["step"] != "tümü", "n_obs"] == n_points).all()


def test_not_enough_history():
    with pytest.raises(ValueError, match="yeterli"):
        bt.build_eval_points(history(200), 3, 4, 6)


# ---------------------------------------------------------------- real model (slow)
@pytest.mark.model
def test_real_kronos_forecast_shape_and_times():
    km = pytest.importorskip("kronos_model")
    cs = md.load_candles("sample", now_utc=NOW)
    predictor = km.load_predictor()
    for horizon in (1, 3, 6):
        res = km.predict_candles(predictor, cs.df, horizon)
        assert len(res.candles) == horizon
        assert res.candles["timestamp"].iloc[0] == cs.last_open_time + md.INTERVAL_DELTA
        assert (res.candles["high"] >= res.candles[["open", "close"]].max(axis=1)).all()
    a = km.predict_candles(predictor, cs.df, 3).candles
    b = km.predict_candles(predictor, cs.df, 3).candles
    pd.testing.assert_frame_equal(a, b)  # same seed -> same result
