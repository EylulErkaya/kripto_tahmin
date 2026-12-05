"""Market data layer: fetch, parse and validate BTC/USDT 2h candles from Binance Spot.

This module knows nothing about the model or the UI. It returns a validated
DataFrame of *closed* candles with UTC timestamps.

Binance kline row (GET /api/v3/klines), by index:
    0 open time (ms)        6 close time (ms)
    1 open                  7 quote asset volume  -> "amount" (USDT turnover)
    2 high                  8 number of trades
    3 low                   9 taker buy base volume
    4 close                10 taker buy quote volume
    5 volume (BTC)         11 unused
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import requests

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
BINANCE_TIME_URL = "https://api.binance.com/api/v3/time"
CLOCK_SKEW_WARN_S = 30         # warn when the computer clock differs more than this
SYMBOL = "BTCUSDT"
INTERVAL = "2h"
INTERVAL_DELTA = pd.Timedelta(hours=2)

CONTEXT_CANDLES = 256          # closed candles given to the model
REQUEST_LIMIT = CONTEXT_CANDLES + 1  # +1 because the newest candle is usually still open
MIN_CONTEXT_CANDLES = 128      # below this we refuse to forecast
MAX_REQUEST_LIMIT = 1000       # Binance /api/v3/klines maximum
REQUEST_TIMEOUT_S = 10

PRICE_COLUMNS = ["open", "high", "low", "close"]
VALUE_COLUMNS = PRICE_COLUMNS + ["volume", "amount"]
DISPLAY_TZ = "Europe/Istanbul"


class DataFetchError(RuntimeError):
    """Network or API problem while fetching candles."""


class DataValidationError(ValueError):
    """Candles were received but are not usable as model input."""


@dataclass
class CandleSet:
    """Validated closed candles plus metadata describing where they came from."""

    df: pd.DataFrame
    source: str                      # "binance" or "sample"
    fetched_at: pd.Timestamp         # UTC
    dropped_open_candles: int = 0
    warnings: list[str] = field(default_factory=list)
    clock_source: str = "local"      # whose clock decided "closed": "binance" or "local"

    @property
    def is_sample(self) -> bool:
        return self.source == "sample"

    @property
    def last_open_time(self) -> pd.Timestamp:
        return self.df["timestamp"].iloc[-1]

    @property
    def last_close(self) -> float:
        return float(self.df["close"].iloc[-1])

    @property
    def data_id(self) -> str:
        """Identifies the exact input window (used to tie forecasts to their data)."""
        return f"{self.source}:{self.last_open_time.isoformat()}:{len(self.df)}"


# --------------------------------------------------------------------------- fetch
def fetch_klines_raw(
    symbol: str = SYMBOL,
    interval: str = INTERVAL,
    limit: int = REQUEST_LIMIT,
    timeout: float = REQUEST_TIMEOUT_S,
    session: requests.Session | None = None,
    start_ms: int | None = None,
) -> list[list]:
    """Call Binance and return the raw JSON list. Raises DataFetchError with a readable message.

    Without start_ms Binance returns the latest `limit` candles; with start_ms it
    returns up to `limit` candles whose open time is >= start_ms (used for paging).
    """
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    if start_ms is not None:
        params["startTime"] = int(start_ms)
    payload = _get_json(BINANCE_KLINES_URL, params, timeout, session)
    if not isinstance(payload, list):
        raise DataFetchError(f"Beklenmeyen Binance yanıtı: {str(payload)[:200]}")
    return payload


def fetch_server_time(timeout: float = REQUEST_TIMEOUT_S,
                      session: requests.Session | None = None) -> pd.Timestamp:
    """Binance's own clock (GET /api/v3/time) as a UTC timestamp."""
    payload = _get_json(BINANCE_TIME_URL, {}, timeout, session)
    try:
        return pd.Timestamp(int(payload["serverTime"]), unit="ms", tz="UTC")
    except (KeyError, TypeError, ValueError) as exc:
        raise DataFetchError(f"Beklenmeyen Binance saat yanıtı: {str(payload)[:200]}") from exc


def _local_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def reference_now(session: requests.Session | None = None) -> tuple[pd.Timestamp, str, list[str]]:
    """The 'now' used to decide which candles are closed: (time, clock_source, warnings).

    Uses Binance's server time so a wrong computer clock cannot let an open candle
    into the model input. Call it BEFORE fetching candles: a candle that closes
    between the two requests is then dropped (safe), never included half-finished.
    Falls back to the local clock, with a warning, if the time endpoint fails.
    """
    local_before = _local_now()
    try:
        server = fetch_server_time(session=session)
    except DataFetchError as exc:
        return local_before, "local", [f"Binance sunucu saati alınamadı ({exc}); bilgisayar saati kullanıldı."]
    local_after = _local_now()
    skew_s = ((local_before + (local_after - local_before) / 2) - server).total_seconds()
    warnings = []
    if abs(skew_s) > CLOCK_SKEW_WARN_S:
        direction = "ileride" if skew_s > 0 else "geride"
        warnings.append(f"Bilgisayar saatiniz Binance'e göre {abs(skew_s):.0f} sn {direction}. "
                        "Açık mum kararı Binance saatiyle verildi; Windows saat eşitlemesini kontrol edin.")
    return server, "binance", warnings


def _get_json(url: str, params: dict, timeout: float, session: requests.Session | None):
    """GET a Binance endpoint and return parsed JSON. Raises DataFetchError with a readable message."""
    http = session or requests
    try:
        resp = http.get(url, params=params, timeout=timeout)
    except requests.exceptions.Timeout as exc:
        raise DataFetchError(
            f"Binance {timeout:.0f} sn içinde yanıt vermedi (zaman aşımı). İnternet bağlantınızı kontrol edip tekrar deneyin."
        ) from exc
    except requests.exceptions.SSLError as exc:
        raise DataFetchError(
            "Binance ile güvenli (TLS) bağlantı kurulamadı. Bu genellikle bulunduğunuz ağın "
            "(okul, iş yeri, ISS) api.binance.com adresini engellediği anlamına gelir. "
            "Başka bir ağda deneyin veya 'Örnek veri' modunu kullanın."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise DataFetchError(
            "Binance'e bağlanılamadı (DNS/ağ hatası). İnternet bağlantınızı kontrol edin."
        ) from exc

    if resp.status_code != 200:
        detail = ""
        try:
            body = resp.json()
            detail = f" (Binance kodu {body.get('code')}: {body.get('msg')})"
        except ValueError:
            pass
        if resp.status_code in (418, 429):
            hint = "İstek sınırı aşıldı; birkaç dakika bekleyip tekrar deneyin."
        elif 400 <= resp.status_code < 500:
            hint = "İstek parametreleri reddedildi; sembol ve aralığı kontrol edin."
        else:
            hint = "Binance tarafında geçici bir sorun olabilir; daha sonra tekrar deneyin."
        raise DataFetchError(f"Binance HTTP {resp.status_code} döndürdü{detail}. {hint}")

    try:
        return resp.json()
    except ValueError as exc:
        raise DataFetchError("Binance yanıtı JSON değil; ağda bir ara sunucu yanıtı değiştiriyor olabilir.") from exc


# --------------------------------------------------------------------------- parse
def klines_to_dataframe(rows: list[list]) -> pd.DataFrame:
    """Convert raw Binance kline rows into a typed DataFrame with UTC timestamps.

    `timestamp` is the candle OPEN time, `close_time` is Binance's close time
    (open + 2h - 1 ms). `amount` is the quote asset volume (USDT traded), which is
    the "turnover" quantity Kronos calls `amount`.
    """
    if not rows:
        raise DataValidationError("Binance boş mum listesi döndürdü.")
    bad = [i for i, r in enumerate(rows) if not isinstance(r, (list, tuple)) or len(r) < 8]
    if bad:
        raise DataValidationError(f"{len(bad)} satır beklenen kline biçiminde değil (ilk: {bad[0]}).")

    raw = pd.DataFrame([r[:8] for r in rows], columns=[
        "open_time_ms", "open", "high", "low", "close", "volume", "close_time_ms", "amount",
    ])
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(pd.to_numeric(raw["open_time_ms"], errors="coerce"), unit="ms", utc=True),
        "close_time": pd.to_datetime(pd.to_numeric(raw["close_time_ms"], errors="coerce"), unit="ms", utc=True),
    })
    for col in VALUE_COLUMNS:
        # errors="coerce" turns non-numeric strings into NaN, which validation then reports.
        df[col] = pd.to_numeric(raw[col], errors="coerce")
    return df


# --------------------------------------------------------------------------- filter & validate
def drop_open_candles(df: pd.DataFrame, now_utc: pd.Timestamp | None = None) -> tuple[pd.DataFrame, int]:
    """Keep only candles whose Binance close_time is already in the past."""
    now_utc = now_utc or pd.Timestamp.now(tz="UTC")
    closed_mask = df["close_time"] < now_utc
    return df.loc[closed_mask].reset_index(drop=True), int((~closed_mask).sum())


def find_gaps(df: pd.DataFrame, interval: pd.Timedelta = INTERVAL_DELTA) -> pd.DataFrame:
    """List gaps as rows (gap_start = last candle before, gap_end = first candle after, missing)."""
    ts = df["timestamp"].reset_index(drop=True)
    diffs = ts.diff()
    idx = diffs[diffs > interval].index
    return pd.DataFrame({
        "gap_start": ts.iloc[idx - 1].to_numpy(),
        "gap_end": ts.iloc[idx].to_numpy(),
        "missing": [(int(d / interval) - 1) for d in diffs.iloc[idx]],
    })


def validate_candles(df: pd.DataFrame, interval: pd.Timedelta = INTERVAL_DELTA,
                     allow_gaps: bool = False) -> None:
    """Raise DataValidationError if the window is not a clean, contiguous candle series.

    Gaps are never filled: the model would see invented candles. allow_gaps=True is
    only for long histories, where callers must skip windows that cross a gap.
    """
    if df.empty:
        raise DataValidationError("Doğrulanacak mum yok.")

    if df["timestamp"].isna().any() or df["close_time"].isna().any():
        raise DataValidationError("Bazı mumların zaman damgası okunamadı.")

    values = df[VALUE_COLUMNS]
    if values.isna().any().any():
        cols = values.columns[values.isna().any()].tolist()
        raise DataValidationError(f"Eksik veya sayısal olmayan değer var: {cols}")
    if not np.isfinite(values.to_numpy()).all():
        raise DataValidationError("Sonsuz (inf) değer içeren mum var.")
    if (df[PRICE_COLUMNS] <= 0).any().any():
        raise DataValidationError("Sıfır veya negatif fiyat içeren mum var.")
    if (df[["volume", "amount"]] < 0).any().any():
        raise DataValidationError("Negatif hacim içeren mum var.")

    bad_ohlc = (df["high"] < df[["open", "close"]].max(axis=1)) | (df["low"] > df[["open", "close"]].min(axis=1))
    if bad_ohlc.any():
        t = df.loc[bad_ohlc, "timestamp"].iloc[0]
        raise DataValidationError(f"OHLC tutarsız mum var (high/low aralığı dışında), ilk: {t}")

    dup = df["timestamp"].duplicated()
    if dup.any():
        raise DataValidationError(f"Tekrarlanan mum var: {df.loc[dup, 'timestamp'].iloc[0]}")

    diffs = df["timestamp"].diff().dropna()
    if (diffs <= pd.Timedelta(0)).any():
        raise DataValidationError("Mumlar zaman sırasına göre artan değil.")
    if ((diffs % interval) != pd.Timedelta(0)).any():
        raise DataValidationError("2 saatlik ızgaraya oturmayan mum zamanı var.")
    gaps = diffs[diffs != interval]
    if not gaps.empty and not allow_gaps:
        idx = gaps.index[0]
        prev_t, next_t = df["timestamp"].iloc[idx - 1], df["timestamp"].iloc[idx]
        missing = int(gaps.iloc[0] / interval) - 1
        raise DataValidationError(
            f"Girdi penceresi kesintili: {prev_t:%Y-%m-%d %H:%M} UTC ile {next_t:%Y-%m-%d %H:%M} UTC "
            f"arasında {missing} mum eksik. Veri doldurulmadı; tahmin bu pencereyle yapılamaz."
        )

    expected_close = df["timestamp"] + interval - pd.Timedelta(milliseconds=1)
    if (df["close_time"] != expected_close).any():
        raise DataValidationError("Kapanış zamanı açılış + 2 saat ile uyuşmayan mum var.")


def prepare_closed_window(
    df: pd.DataFrame,
    source: str,
    now_utc: pd.Timestamp | None = None,
    context: int = CONTEXT_CANDLES,
    min_context: int = MIN_CONTEXT_CANDLES,
) -> CandleSet:
    """Drop open candles, take the last `context` closed ones, validate and wrap them.

    Behaviour with less data: between `min_context` and `context` closed candles we
    continue with a visible warning; below `min_context` we raise.
    """
    now_utc = now_utc or pd.Timestamp.now(tz="UTC")
    closed, dropped = drop_open_candles(df, now_utc)
    window = closed.tail(context).reset_index(drop=True)

    warnings: list[str] = []
    if len(window) < min_context:
        raise DataValidationError(
            f"Yalnızca {len(window)} kapanmış mum var; tahmin için en az {min_context} gerekli."
        )
    if len(window) < context:
        warnings.append(f"Beklenen {context} yerine {len(window)} kapanmış mum kullanılıyor.")

    validate_candles(window)
    return CandleSet(df=window, source=source, fetched_at=now_utc,
                     dropped_open_candles=dropped, warnings=warnings)


def load_live_candles(now_utc: pd.Timestamp | None = None) -> CandleSet:
    """Full live pipeline: Binance -> DataFrame -> closed, validated 256-candle window."""
    return load_candles("binance", now_utc=now_utc)


def fetch_history(start: pd.Timestamp, now_utc: pd.Timestamp | None = None,
                  session: requests.Session | None = None, max_pages: int = 100) -> pd.DataFrame:
    """All closed candles from `start` until now, fetched in pages of 1000 (oldest first).

    The result may contain gaps (exchange outages); they are validated but NOT filled.
    Use find_gaps() to report them. Without now_utc, Binance server time decides
    which candles are closed (see reference_now).
    """
    if now_utc is None:
        now_utc, _, _ = reference_now(session)
    start = pd.Timestamp(start)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    cursor = int(start.value // 1_000_000)
    rows: list[list] = []
    for _ in range(max_pages):
        batch = fetch_klines_raw(limit=MAX_REQUEST_LIMIT, start_ms=cursor, session=session)
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1][0]) + int(INTERVAL_DELTA / pd.Timedelta(milliseconds=1))
        if len(batch) < MAX_REQUEST_LIMIT:
            break
    else:
        raise DataFetchError(f"{max_pages} sayfadan fazla veri gerekiyor; başlangıç tarihini yaklaştırın.")
    df = klines_to_dataframe(rows)
    closed, _ = drop_open_candles(df, now_utc)
    validate_candles(closed, allow_gaps=True)
    return closed


# --------------------------------------------------------------------------- sample data
def make_sample_klines(n: int = REQUEST_LIMIT, now_utc: pd.Timestamp | None = None,
                       seed: int = 7, start_price: float = 90_000.0) -> list[list]:
    """Synthetic Binance-shaped rows (random walk). The last row is deliberately still open.

    This is NOT market data; it only exercises the pipeline when Binance is unreachable.
    """
    if n > MAX_REQUEST_LIMIT:
        raise ValueError(f"n en fazla {MAX_REQUEST_LIMIT} olabilir")
    now_utc = now_utc or pd.Timestamp.now(tz="UTC")
    current_open = now_utc.floor("2h")
    # Always generate the same full-length series and cut the tail, so the forecast
    # window and the (longer) backtest history are consistent with each other.
    total = MAX_REQUEST_LIMIT
    opens = pd.date_range(end=current_open, periods=total, freq="2h")
    rng = np.random.default_rng(seed)
    rets = rng.normal(0, 0.008, total)
    closes = start_price * np.exp(np.cumsum(rets))
    prev = np.concatenate([[start_price], closes[:-1]])
    rows = []
    for t, o, c in zip(opens, prev, closes):
        hi = max(o, c) * (1 + abs(rng.normal(0, 0.003)))
        lo = min(o, c) * (1 - abs(rng.normal(0, 0.003)))
        vol = float(rng.uniform(800, 2500))
        open_ms = int(t.value // 1_000_000)
        close_ms = open_ms + 2 * 3600 * 1000 - 1
        rows.append([open_ms, f"{o:.2f}", f"{hi:.2f}", f"{lo:.2f}", f"{c:.2f}", f"{vol:.5f}",
                     close_ms, f"{vol * (o + c) / 2:.2f}", 0, "0", "0", "0"])
    return rows[-n:]


SAMPLE_WARNING = "ÖRNEK VERİ: Gerçek piyasa verisi değildir, yalnızca uygulamayı denemek içindir."


def load_candles(source: str, n_closed: int = CONTEXT_CANDLES, strict: bool = False,
                 now_utc: pd.Timestamp | None = None,
                 session: requests.Session | None = None) -> CandleSet:
    """Load the last `n_closed` closed candles from "binance" or "sample".

    strict=True (used by the backtest) requires exactly `n_closed` candles.
    For "binance" without now_utc, the server clock decides which candles are closed.
    """
    limit = n_closed + 1
    if limit > MAX_REQUEST_LIMIT:
        raise ValueError(f"Binance tek istekte en fazla {MAX_REQUEST_LIMIT} mum verir.")
    clock_source, clock_warnings = "local", []
    if source == "binance":
        if now_utc is None:
            # Must happen before the klines request (see reference_now).
            now_utc, clock_source, clock_warnings = reference_now(session)
        rows = fetch_klines_raw(limit=limit, session=session)
    elif source == "sample":
        now_utc = now_utc or _local_now()
        rows = make_sample_klines(n=limit, now_utc=now_utc)
    else:
        raise ValueError(f"Bilinmeyen kaynak: {source}")
    df = klines_to_dataframe(rows)
    min_ctx = n_closed if strict else min(MIN_CONTEXT_CANDLES, n_closed)
    cs = prepare_closed_window(df, source=source, now_utc=now_utc, context=n_closed, min_context=min_ctx)
    cs.clock_source = clock_source
    cs.warnings.extend(clock_warnings)
    if source == "sample":
        cs.warnings.insert(0, SAMPLE_WARNING)
    return cs


def load_sample_candles(now_utc: pd.Timestamp | None = None) -> CandleSet:
    return load_candles("sample", now_utc=now_utc)


def to_display_time(ts: pd.Series | pd.Timestamp):
    """Convert UTC timestamps to Turkey time for display only."""
    return ts.dt.tz_convert(DISPLAY_TZ) if isinstance(ts, pd.Series) else ts.tz_convert(DISPLAY_TZ)
