"""The closed-candle decision must follow Binance's clock, not the computer's."""

import pandas as pd
import pytest

import market_data as md

# The klines below contain an 08:00-10:00 candle (close_time 09:59:59.999) as the newest row.
DATA_NOW = pd.Timestamp("2026-11-28 09:30", tz="UTC")


def ms(ts: pd.Timestamp) -> int:
    return int(ts.value // 1_000_000)


class _Resp:
    status_code = 200

    def __init__(self, body):
        self._body = body

    def json(self):
        return self._body


class FakeBinance:
    """Serves /time and /klines; records the order of requests."""

    def __init__(self, server_time: pd.Timestamp | None, rows):
        self.server_time, self.rows, self.calls = server_time, rows, []

    def get(self, url, params, timeout):
        self.calls.append(url.rsplit("/", 1)[-1])
        if url == md.BINANCE_TIME_URL:
            if self.server_time is None:
                return type("R", (), {"status_code": 503, "json": lambda self: {"code": -1, "msg": "down"}})()
            return _Resp({"serverTime": ms(self.server_time)})
        return _Resp(self.rows[-params["limit"]:])


@pytest.fixture
def rows():
    return md.make_sample_klines(n=257, now_utc=DATA_NOW)


def test_local_clock_ahead_does_not_let_open_candle_in(monkeypatch, rows):
    # Computer thinks it is 10:30 (candle 08:00 looks closed) but Binance says 09:30.
    monkeypatch.setattr(md, "_local_now", lambda: pd.Timestamp("2026-11-28 10:30", tz="UTC"))
    fake = FakeBinance(pd.Timestamp("2026-11-28 09:30", tz="UTC"), rows)
    cs = md.load_candles("binance", session=fake)
    assert cs.clock_source == "binance"
    assert cs.last_open_time == pd.Timestamp("2026-11-28 06:00", tz="UTC")  # 08:00 still open -> dropped
    assert cs.dropped_open_candles == 1
    assert any("ileride" in w for w in cs.warnings)


def test_local_clock_behind_still_uses_newest_closed_candle(monkeypatch, rows):
    # Binance says 10:00:05, the 08:00 candle is closed; computer lags at 09:30.
    monkeypatch.setattr(md, "_local_now", lambda: pd.Timestamp("2026-11-28 09:30", tz="UTC"))
    fake = FakeBinance(pd.Timestamp("2026-11-28 10:00:05", tz="UTC"), rows)
    cs = md.load_candles("binance", session=fake)
    assert cs.last_open_time == pd.Timestamp("2026-11-28 08:00", tz="UTC")
    assert len(cs.df) == 256 and cs.dropped_open_candles == 0
    assert any("geride" in w for w in cs.warnings)


def test_time_is_requested_before_klines(monkeypatch, rows):
    monkeypatch.setattr(md, "_local_now", lambda: DATA_NOW)
    fake = FakeBinance(DATA_NOW, rows)
    md.load_candles("binance", session=fake)
    assert fake.calls == ["time", "klines"]


def test_small_skew_gives_no_warning(monkeypatch, rows):
    monkeypatch.setattr(md, "_local_now", lambda: DATA_NOW + pd.Timedelta(seconds=5))
    cs = md.load_candles("binance", session=FakeBinance(DATA_NOW, rows))
    assert cs.warnings == []


def test_falls_back_to_local_clock_with_warning(monkeypatch, rows):
    monkeypatch.setattr(md, "_local_now", lambda: DATA_NOW)
    cs = md.load_candles("binance", session=FakeBinance(None, rows))
    assert cs.clock_source == "local"
    assert any("sunucu saati alınamadı" in w for w in cs.warnings)
    assert len(cs.df) == 256
