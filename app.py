"""Kripto Tahmin Ekranı — Streamlit UI.

Only presentation and button handling live here. Data: market_data.py,
model: kronos_model.py, evaluation: backtest.py.

Run:  streamlit run app.py
"""

from __future__ import annotations

import traceback

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
import market_data as md

st.set_page_config(page_title="Kripto Tahmin Ekranı", layout="wide")

TZ_LABEL = "Türkiye saati (UTC+3)"


# --------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner=False)
def get_predictor():
    """Loaded once per Streamlit process; reruns reuse the same object."""
    import kronos_model as km  # imported lazily so the page renders before torch loads
    return km.load_predictor(device="cpu")


@st.cache_data(ttl=300, show_spinner=False)
def get_candles(source: str, n_closed: int, strict: bool, cache_bucket: str) -> md.CandleSet:
    # cache_bucket changes every 2h so a newly closed candle triggers a refetch.
    return md.load_candles(source, n_closed=n_closed, strict=strict)


def current_bucket() -> str:
    return pd.Timestamp.now(tz="UTC").floor("2h").isoformat()


def fmt_time(ts: pd.Timestamp) -> str:
    return md.to_display_time(ts).strftime("%d.%m.%Y %H:%M")


# --------------------------------------------------------------------------- chart
def build_chart(candles: pd.DataFrame, forecast: pd.DataFrame | None, show_last: int = 48) -> go.Figure:
    hist = candles.tail(show_last)
    x_hist = md.to_display_time(hist["timestamp"])
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=x_hist, open=hist["open"], high=hist["high"], low=hist["low"], close=hist["close"],
        name="Gerçek (kapanmış) mumlar",
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ))
    if forecast is not None:
        x_fc = md.to_display_time(forecast["timestamp"])
        fig.add_trace(go.Candlestick(
            x=x_fc, open=forecast["open"], high=forecast["high"], low=forecast["low"], close=forecast["close"],
            name="Kronos tahmini",
            increasing_line_color="#7e57c2", decreasing_line_color="#ffa726",
            increasing_fillcolor="rgba(126,87,194,0.35)", decreasing_fillcolor="rgba(255,167,38,0.35)",
        ))
    # Plotly centres each candle on its open time, so the visual border between the last
    # real candle and the first forecast candle is half an interval after the last open.
    boundary = md.to_display_time(candles["timestamp"].iloc[-1] + md.INTERVAL_DELTA / 2)
    fig.add_shape(type="line", x0=boundary, x1=boundary, y0=0, y1=1, yref="paper",
                  line=dict(color="gray", dash="dash"))
    fig.add_annotation(x=boundary, y=1, yref="paper", text="← gerçek | tahmin →",
                       showarrow=False, xanchor="center", yanchor="bottom", font=dict(size=11, color="gray"))
    fig.update_layout(
        height=560, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", y=1.08), yaxis_title="Fiyat (USDT)",
        xaxis_title=f"Mum açılış zamanı — {TZ_LABEL}",
    )
    return fig


# --------------------------------------------------------------------------- page
st.title("Kripto Tahmin Ekranı")
st.caption("BTC/USDT · 2 saatlik mumlar · Kronos-mini (CPU) · Bu ekran yatırım tavsiyesi veya al-sat sinyali değildir.")

with st.sidebar:
    st.header("Ayarlar")
    use_sample = st.toggle("Örnek veri modu", value=False,
                           help="Binance'e erişilemiyorsa sentetik veriyle uygulamayı dener. Gerçek piyasa verisi DEĞİLDİR.")
    horizon = st.radio("Tahmin ufku", options=[1, 3, 6], index=1,
                       format_func=lambda h: {1: "1 mum (2 saat)", 3: "3 mum (6 saat)", 6: "6 mum (12 saat)"}[h])
    show_last = st.slider("Grafikte gösterilecek gerçek mum", min_value=24, max_value=256, value=48, step=12)
    if st.button("Veriyi yenile"):
        get_candles.clear()

source = "sample" if use_sample else "binance"

try:
    with st.spinner("Binance'ten mumlar alınıyor..." if source == "binance" else "Örnek veri hazırlanıyor..."):
        cs = get_candles(source, md.CONTEXT_CANDLES, False, current_bucket())
except md.DataFetchError as exc:
    st.error(f"**Veri alınamadı:** {exc}")
    st.info("Kenar çubuğundaki **Örnek veri modu** ile uygulamayı sentetik veriyle deneyebilirsiniz.")
    st.stop()
except md.DataValidationError as exc:
    st.error(f"**Veri doğrulaması başarısız:** {exc}")
    st.stop()

if cs.is_sample:
    st.warning("⚠️ **ÖRNEK VERİ MODU** — Aşağıdaki mumlar sentetiktir, gerçek BTC/USDT fiyatı değildir.")
for w in cs.warnings:
    if w != md.SAMPLE_WARNING:
        st.warning(w)

# 2x2 instead of 4 in a row: four columns truncate values ("BTC/U…") on narrow windows.
c1, c2 = st.columns(2)
c3, c4 = st.columns(2)
c1.metric("Parite" + (" (ÖRNEK)" if cs.is_sample else ""), "BTC/USDT")
c2.metric("Mum aralığı", "2 saat")
c3.metric("Son kapanış (USDT)", f"{cs.last_close:,.2f}")
last_open = cs.last_open_time
c4.metric(f"Son kapanmış mum · {md.to_display_time(last_open):%d.%m.%Y}",
          f"{md.to_display_time(last_open):%H:%M}–{md.to_display_time(last_open + md.INTERVAL_DELTA):%H:%M}")
st.caption(f"Saatler {TZ_LABEL}. Modele verilen kapanmış mum sayısı: {len(cs.df)} · "
           f"Elenen açık mum: {cs.dropped_open_candles} "
           f"({'Binance sunucu saatine' if cs.clock_source == 'binance' else 'bilgisayar saatine'} göre) · "
           "Grafikte her mum açılış zamanına yerleşir.")

# ---- forecast
forecast_key = f"{cs.data_id}|h={horizon}"
if st.button("Tahmin oluştur", type="primary"):
    try:
        with st.spinner("Model yükleniyor (ilk açılışta ağırlıklar indirilir)..."):
            predictor = get_predictor()
        with st.spinner(f"Kronos {horizon} mum tahmin ediyor..."):
            import kronos_model as km
            result = km.predict_candles(predictor, cs.df, horizon, data_id=cs.data_id)
        st.session_state["forecast"] = {"key": forecast_key, "result": result}
    except Exception as exc:  # show actionable message; full traceback goes to the terminal
        traceback.print_exc()
        st.error(f"**Model hatası:** {type(exc).__name__}: {exc}\n\nİlk açılışta Hugging Face'e internet "
                 "erişimi gerekir; `vendor/Kronos` klasörünün var olduğunu kontrol edin. Ayrıntı terminalde.")

stored = st.session_state.get("forecast")
forecast_df = None
if stored and stored["key"] == forecast_key:
    res = stored["result"]
    forecast_df = res.candles
    st.success(
        f"Tahmin: son kapanmış mum **{fmt_time(res.last_input_time)}** verisiyle, **{res.horizon} mum** ufku "
        f"({res.horizon * 2} saat). Süre: {res.elapsed_s:.1f} sn · seed={res.sampling.seed}, "
        f"T={res.sampling.temperature}, top_p={res.sampling.top_p}, örnek sayısı={res.sampling.sample_count}"
    )
    if res.ohlc_fixed_rows:
        st.caption(f"{res.ohlc_fixed_rows} tahmin satırında high/low, open/close'u kapsayacak şekilde düzeltildi.")
elif stored:
    st.info("Ekrandaki seçim (ufuk veya veri) son tahminden farklı. Bu seçim için **Tahmin oluştur**'a basın.")

st.plotly_chart(build_chart(cs.df, forecast_df, show_last), use_container_width=True)

if forecast_df is not None:
    table = forecast_df[["timestamp", "open", "high", "low", "close"]].copy()
    table["timestamp"] = md.to_display_time(table["timestamp"]).dt.strftime("%d.%m.%Y %H:%M")
    table.columns = [f"Açılış zamanı ({TZ_LABEL})", "Açılış", "En yüksek", "En düşük", "Kapanış"]
    st.subheader("Tahmin tablosu")
    st.dataframe(table.style.format({c: "{:,.2f}" for c in table.columns[1:]}), hide_index=True,
                 use_container_width=True)

# ---- backtest
st.divider()
st.subheader("Geçmiş performans (walk-forward)")
st.caption("Model kapanış tahmini ile 'son kapanış sabit kalır' referansı aynı hedef mumlarda karşılaştırılır. "
           "Grafik güncellenirken çalışmaz; yalnızca aşağıdaki düğmeyle başlar.")
ec1, ec2 = st.columns(2)
n_points = ec1.number_input("Değerlendirme noktası sayısı", min_value=2, max_value=24, value=bt.DEFAULT_EVAL_POINTS)
stride = ec2.number_input("Noktalar arası mum", min_value=1, max_value=24, value=bt.DEFAULT_STRIDE)
bt_key = f"{source}|{current_bucket()}|h={horizon}|n={n_points}|s={stride}"

if st.button("Geçmiş performansı hesapla"):
    try:
        need = bt.required_history(int(n_points), horizon, int(stride))
        with st.spinner(f"{need} kapanmış mum alınıyor..."):
            hist = get_candles(source, need, True, current_bucket())
        points = bt.build_eval_points(hist.df, horizon, int(n_points), int(stride))
        with st.spinner("Model yükleniyor..."):
            predictor = get_predictor()
        import kronos_model as km
        with st.spinner(f"{len(points)} noktada tahmin yapılıyor..."):
            detail = bt.run_backtest(points, horizon, lambda ws, h: km.predict_many(predictor, ws, h))
        st.session_state["backtest"] = {"key": bt_key, "detail": detail, "summary": bt.summarize(detail),
                                        "n_points": len(points), "is_sample": hist.is_sample}
    except (md.DataFetchError, md.DataValidationError, ValueError) as exc:
        st.error(f"**Değerlendirme yapılamadı:** {exc}")

bt_state = st.session_state.get("backtest")
if bt_state and bt_state["key"] == bt_key:
    if bt_state["is_sample"]:
        st.warning("Bu sonuçlar ÖRNEK (sentetik) veriyle hesaplandı.")
    st.write(f"Kullanılan değerlendirme noktası: **{bt_state['n_points']}** · ufuk: **{horizon} mum** · "
             f"toplam gözlem: **{len(bt_state['detail'])}**")
    s = bt_state["summary"].rename(columns={
        "step": "Adım", "n_obs": "Gözlem", "model_mae": "Kronos MAE (USDT)",
        "reference_mae": "Referans MAE (USDT)", "model_better": "Kronos daha iyi mi?"})
    st.dataframe(s.style.format({"Kronos MAE (USDT)": "{:,.2f}", "Referans MAE (USDT)": "{:,.2f}"}),
                 hide_index=True, use_container_width=True)
    st.caption("Az sayıda gözlemle hesaplanan MAE gürültülüdür; bu tablo kesin performans iddiası değildir. "
               "Kullanılan ağırlıklar 2025-09-09 tarihlidir; bu tarihten sonraki mumlar ön eğitimde yer alamaz, "
               "ancak modelin benzer piyasa dönemlerini görmüş olduğu dışlanamaz.")
    with st.expander("Nokta bazında ayrıntı"):
        d = bt_state["detail"].copy()
        for c in ("origin_time", "target_time"):
            d[c] = md.to_display_time(d[c]).dt.strftime("%d.%m %H:%M")
        st.dataframe(d, hide_index=True, use_container_width=True)
elif bt_state:
    st.info("Ayarlar son değerlendirmeden farklı; yeniden hesaplamak için düğmeye basın.")
