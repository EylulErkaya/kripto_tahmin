import pandas as pd
import pytest
import requests

import market_data as md

NOW = pd.Timestamp("2026-11-28 09:30", tz="UTC")  # inside the 08:00-10:00 candle


def sample_df(n=257, now=NOW):
    return md.klines_to_dataframe(md.make_sample_klines(n=n, now_utc=now))


def test_parse_single_row():
    row = [1764316800000, "91000.10", "91500.00", "90800.00", "91200.50", "123.45600",
           1764323999999, "11250000.00", 4567, "60.0", "5470000.0", "0"]
    df = md.klines_to_dataframe([row])
    r = df.iloc[0]
    assert r["timestamp"] == pd.Timestamp("2025-11-28 08:00", tz="UTC")
    assert r["close_time"] == pd.Timestamp("2025-11-28 09:59:59.999", tz="UTC")
    assert r["close"] == pytest.approx(91200.50)
    assert r["amount"] == pytest.approx(11_250_000.0)  # quote asset volume -> amount


def test_open_candle_is_dropped():
    cs = md.prepare_closed_window(sample_df(), source="sample", now_utc=NOW)
    assert cs.dropped_open_candles == 1
    assert len(cs.df) == 256
    assert cs.last_open_time == pd.Timestamp("2026-11-28 06:00", tz="UTC")
    assert (cs.df["close_time"] < NOW).all()


def test_exactly_at_boundary_keeps_last_256():
    # At 10:00:00 the 08:00 candle has closed (close_time 09:59:59.999).
    now = pd.Timestamp("2026-11-28 10:00", tz="UTC")
    df = sample_df(now=pd.Timestamp("2026-11-28 09:30", tz="UTC"))
    cs = md.prepare_closed_window(df, source="sample", now_utc=now)
    assert cs.dropped_open_candles == 0
    assert len(cs.df) == 256
    assert cs.last_open_time == pd.Timestamp("2026-11-28 08:00", tz="UTC")


def test_gap_is_reported_not_filled():
    df = sample_df().drop(index=100).reset_index(drop=True)
    with pytest.raises(md.DataValidationError, match="kesintili"):
        md.prepare_closed_window(df, source="sample", now_utc=NOW)


def test_duplicate_and_order_and_nan():
    df = sample_df()
    dup = pd.concat([df.iloc[:200], df.iloc[[199]], df.iloc[200:]]).reset_index(drop=True)
    with pytest.raises(md.DataValidationError, match="Tekrarlanan"):
        md.validate_candles(dup.iloc[:-1])
    rev = df.iloc[:-1].iloc[::-1].reset_index(drop=True)
    with pytest.raises(md.DataValidationError, match="artan"):
        md.validate_candles(rev)
    bad = df.copy()
    bad.loc[5, "close"] = float("nan")
    with pytest.raises(md.DataValidationError, match="sayısal"):
        md.validate_candles(bad.iloc[:-1])


def test_non_numeric_string_becomes_error():
    rows = md.make_sample_klines(n=10, now_utc=NOW)
    rows[3][4] = "abc"
    df = md.klines_to_dataframe(rows)
    with pytest.raises(md.DataValidationError):
        md.validate_candles(df.iloc[:-1])


def test_short_window_warns_or_fails():
    cs = md.prepare_closed_window(sample_df(n=200), source="sample", now_utc=NOW)
    assert len(cs.df) == 199 and cs.warnings
    with pytest.raises(md.DataValidationError, match="en az"):
        md.prepare_closed_window(sample_df(n=50), source="sample", now_utc=NOW)


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class _Session:
    def __init__(self, result):
        self.result = result

    def get(self, *a, **k):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.mark.parametrize("exc, text", [
    (requests.exceptions.Timeout(), "zaman aşımı"),
    (requests.exceptions.SSLError(), "engellediği"),
    (requests.exceptions.ConnectionError(), "bağlanılamadı"),
])
def test_network_errors(exc, text):
    with pytest.raises(md.DataFetchError, match=text):
        md.fetch_klines_raw(session=_Session(exc))


def test_api_error_response():
    s = _Session(_Resp(400, {"code": -1121, "msg": "Invalid symbol."}))
    with pytest.raises(md.DataFetchError, match="-1121"):
        md.fetch_klines_raw(session=s)
    with pytest.raises(md.DataFetchError, match="İstek sınırı"):
        md.fetch_klines_raw(session=_Session(_Resp(429, ValueError())))
