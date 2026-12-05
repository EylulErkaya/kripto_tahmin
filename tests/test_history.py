import pandas as pd
import pytest

import backtest as bt
import market_data as md

NOW = pd.Timestamp("2026-11-28 09:30", tz="UTC")
H2_MS = 2 * 3600 * 1000


class _Resp:
    status_code = 200

    def __init__(self, body):
        self._body = body

    def json(self):
        return self._body


class FakeBinance:
    """Serves the same rows a real /klines call would, honouring startTime and limit."""

    def __init__(self, rows):
        self.rows, self.calls = rows, 0

    def get(self, url, params, timeout):
        self.calls += 1
        start = params.get("startTime", 0)
        sel = [r for r in self.rows if r[0] >= start][: params["limit"]]
        return _Resp(sel)


def test_fetch_history_pages_and_drops_open_candle():
    rows = md.make_sample_klines(n=1000, now_utc=NOW)  # 1000 rows, last one still open
    fake = FakeBinance(rows)
    # page size is 1000, so ask from the first row: one full page + one empty page
    start = pd.Timestamp(rows[0][0], unit="ms", tz="UTC")
    hist = md.fetch_history(start, now_utc=NOW, session=fake)
    assert len(hist) == 999 and fake.calls == 2
    assert hist["timestamp"].is_monotonic_increasing


def test_fetch_history_multiple_pages(monkeypatch):
    rows = md.make_sample_klines(n=1000, now_utc=NOW)
    monkeypatch.setattr(md, "MAX_REQUEST_LIMIT", 300)  # smaller pages, set after generating rows
    fake = FakeBinance(rows)
    start = pd.Timestamp(rows[0][0], unit="ms", tz="UTC")
    hist = md.fetch_history(start, now_utc=NOW, session=fake)
    assert len(hist) == 999 and fake.calls == 4  # 300 + 300 + 300 + 100
    assert not hist["timestamp"].duplicated().any()


def test_gaps_reported_and_windows_skipped():
    rows = md.make_sample_klines(n=600, now_utc=NOW)
    del rows[400:403]                      # 3 missing candles
    df = md.klines_to_dataframe(rows).iloc[:-1]
    md.validate_candles(df, allow_gaps=True)
    with pytest.raises(md.DataValidationError, match="kesintili"):
        md.validate_candles(df)
    gaps = md.find_gaps(df)
    assert len(gaps) == 1 and gaps["missing"].iloc[0] == 3

    points, skipped = bt.build_eval_points(df, horizon=3, n_points=None, stride=6, return_skipped=True)
    assert skipped > 0
    for p in points:  # no used window crosses the gap
        ts = pd.concat([p.inputs["timestamp"], p.targets["timestamp"]])
        assert (ts.diff().dropna() == md.INTERVAL_DELTA).all()


def test_all_origins_when_n_points_none():
    df = md.load_candles("sample", n_closed=400, strict=True, now_utc=NOW).df
    points = bt.build_eval_points(df, horizon=6, n_points=None, stride=12)
    # origins at len-1-6, then every 12 back, while a full 256 context fits
    assert len(points) == (400 - 1 - 6 - 255) // 12 + 1
    assert points[-1].targets["timestamp"].iloc[-1] == df["timestamp"].iloc[-1]


def test_paired_comparison_sign_and_verdict():
    rows = []
    for o in range(20):
        rows.append({"step": 1, "model_abs_err": 100.0 + o % 3, "reference_abs_err": 200.0})
        rows.append({"step": 2, "model_abs_err": 100.0 + (o % 2) * 200, "reference_abs_err": 200.0})
    p = bt.paired_comparison(pd.DataFrame(rows)).set_index("step")
    assert p.loc[1, "mean_diff"] < 0 and p.loc[1, "verdict"] == "model daha iyi"
    assert p.loc[1, "model_win_rate"] == 1.0
    assert p.loc[2, "verdict"] == "ayırt edilemiyor"
    assert p.loc[2, "n_obs"] == 20
