# Kripto Tahmin Ekranı

BTC/USDT'nin iki saatlik (`2h`) mumlarını açık kaynak **Kronos-mini** modeliyle CPU üzerinde tahmin eden yerel bir Streamlit uygulaması.

> Bu uygulama piyasa verisini görüntüler, tahmin eder ve değerlendirir. İşlem emri, hesap bağlantısı veya al-sat sinyali **içermez**, yatırım tavsiyesi değildir.

## Kullanılan sürümler

| Bileşen | Sürüm |
|---|---|
| Kronos kodu | [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) commit `67b630e67f6a18c9e9be918d9b4337c960db1e9a` (2026-04-13), `vendor/Kronos` içinde |
| Model | [NeoQuasar/Kronos-mini](https://huggingface.co/NeoQuasar/Kronos-mini) revizyon `f4e68697…` (4.1M parametre, 2025-09-09) |
| Tokenizer | [NeoQuasar/Kronos-Tokenizer-2k](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k) revizyon `26966d00…` (Kronos-mini ile eşleşen tokenizer, upstream README tablosu) |
| Veri | Binance Spot `GET /api/v3/klines` (`symbol=BTCUSDT`, `interval=2h`, `limit=257`) |
| Python | 3.11 (3.11.9 ile denendi), Windows, CPU |

Revizyonlar `kronos_model.py` içinde sabitlendi. Hugging Face'te model güncellense bile aynı ağırlıklar kullanılır.

## Kurulum (Windows PowerShell)

Proje klasörü OneDrive içindeyse sanal ortamı **OneDrive dışında** oluşturun. PyTorch ~1 GB ve binlerce dosyadan oluşur; OneDrive'ın bunları senkronize etmeye çalışması kurulumu yavaşlatır ve bozabilir.

```powershell
py -3.11 -m venv $env:USERPROFILE\.venvs\kripto-tahmin
```

```powershell
& $env:USERPROFILE\.venvs\kripto-tahmin\Scripts\Activate.ps1
```

(`Activate.ps1` engellenirse bir kez çalıştırın: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`)

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install -r requirements.txt
```

Kronos kodu `vendor/Kronos` altında, `67b630e` commit'ine sabitlenmiş bir **git submodule** olarak durur. Depoyu klonlarken submodule'ü de indirin:

```powershell
git clone --recurse-submodules <bu-deponun-adresi>
```

Submodule olmadan klonladıysanız veya `vendor/Kronos` boşsa:

```powershell
git submodule update --init
```

## Çalıştırma

```powershell
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` açılır. Sırasıyla:

1. Sayfa son 256 kapanmış mumu çeker.
2. Kenar çubuğundan ufku seçin (1 / 3 / 6 mum = 2 / 6 / 12 saat, varsayılan 3).
3. **Tahmin oluştur**'a basın.
4. İsterseniz **Geçmiş performansı hesapla** ile walk-forward değerlendirmesini başlatın.

Arayüzsüz deneme ve testler:

```powershell
python scripts/smoke_inference.py            # canlı Binance verisi
```

```powershell
python scripts/smoke_inference.py --sample   # örnek (sentetik) veri
```

```powershell
python -m pytest -q                          # hızlı testler (internet ve model indirmesi gerekmez)
```

```powershell
python -m pytest -q -m model                 # gerçek Kronos modeliyle yavaş test (ilk seferde ağırlıkları indirir)
```

### Otomatik testler (GitHub Actions)

`.github/workflows/tests.yml` her push ve pull request'te Windows + Python 3.11 üzerinde hızlı testleri çalıştırır. Gerçek modelle yapılan test, Actions sekmesinden **Run workflow** ile elle başlatılabilir. Sonuçlar deponun **Actions** sekmesinde görünür.

### İlk açılış ve internet gereksinimi

- İlk **Tahmin oluştur** tıklamasında tokenizer ve model ağırlıkları (toplam ~31 MB) Hugging Face'ten indirilir ve `%USERPROFILE%\.cache\huggingface\hub` altına kaydedilir. Sonraki açılışlarda yeniden indirilmez.
- Canlı veri için `api.binance.com` adresine erişim gerekir. Erişim yoksa kenar çubuğundaki **Örnek veri modu** sentetik veriyle çalışır. Bu mod ekranda belirgin şekilde "ÖRNEK VERİ" olarak işaretlenir ve gerçek fiyat değildir.

## Klasör yapısı

```
Kripto/
├── app.py                  # Streamlit arayüzü: yalnızca gösterim, düğmeler, önbellek
├── market_data.py          # VERİ katmanı: Binance çekme, ayrıştırma, açık mum eleme, doğrulama, örnek veri
├── kronos_model.py         # MODEL katmanı: yükleme, gelecek zaman damgaları, tahmin, çıktı kontrolü
├── backtest.py             # DEĞERLENDİRME: walk-forward, referans tahmin, MAE
├── scripts/smoke_inference.py    # arayüzsüz tek tahmin
├── scripts/evaluate_history.py   # uzun geçmişte geniş değerlendirme (sonuçlar results/ altına)
├── tests/                  # pytest
├── .github/workflows/tests.yml   # GitHub Actions: her push'ta hızlı testler
├── vendor/Kronos/          # upstream Kronos kodu (sabit commit)
├── requirements.txt
└── pytest.ini
```

## Tasarım kararları

**Veri (`market_data.py`)**
- Binance kline satırı: `[açılış ms, open, high, low, close, volume, kapanış ms, quote volume, …]`. `timestamp` mumun **açılış** zamanıdır. `close_time = açılış + 2 saat − 1 ms`.
- `amount` = Binance **quote asset volume** (USDT cinsinden işlem tutarı). Kronos'taki `amount` işlem tutarı anlamına gelir. Bu sütun verilmezse upstream `volume × OHLC ortalaması` ile kaba bir tahmin yapar; biz gerçek değeri veriyoruz.
- 257 mum istenir. `close_time < şimdi` olmayan (henüz kapanmamış) mum elenir ve son 256 mum modele verilir. Kapanma kararı **Binance sunucu saatine** (`GET /api/v3/time`) göre verilir; böylece bilgisayar saati kaymış olsa bile açık mum modele giremez. Saat, mum isteğinden **önce** alınır: iki istek arasında kapanan bir mum güvenli tarafta kalıp elenir, yarım haliyle modele girmez. Bilgisayar saati Binance'ten 30 sn'den fazla farklıysa ekranda uyarı çıkar. Saat alınamazsa uyarıyla bilgisayar saatine dönülür.
- 128–255 kapanmış mum gelirse uyarıyla devam edilir; 128'in altındaysa tahmin yapılmaz.
- Sıra, tekrar, 2 saatlik süreklilik, NaN/sayısal olmayan değer, pozitif fiyat ve OHLC tutarlılığı kontrol edilir. **Boşluk doldurulmaz**; kesintili pencere hata verir.
- Zamanlar içeride UTC tutulur. `Europe/Istanbul` dönüşümü yalnızca gösterimde yapılır.

**Model (`kronos_model.py`)**
- `KronosPredictor(model, tokenizer, device="cpu", max_context=2048)`. Kronos-mini'nin bağlam sınırı 2048'dir; 256 mum rahatça sığar.
- Girdi sütunları: `open, high, low, close` (zorunlu), `volume, amount` (isteğe bağlı). Zaman damgaları **pandas Series** olarak verilir; model bunlardan `minute, hour, weekday, day, month` özelliklerini çıkarır. UTC saatleri kullanılır.
- Gelecek mum zamanları: son kapanmış mumun açılışı + 2h, + 4h, … (son mum 08:00–10:00 ise ilk tahmin 10:00–12:00).
- Örnekleme: `T=1.0`, `top_p=0.9`, `top_k=0`, `sample_count=1`, `seed=42` (`torch.manual_seed`). Aynı veri ve seed ile aynı sonuç alınır (testte doğrulandı). `sample_count` artırıldığında birden çok örnek yolun ortalaması alınır; CPU süresi yaklaşık doğrusal artar.
- `model.eval()` çağrılır: model config'inde dropout 0.2 vardır, eval olmadan çıkarım ek rastgelelik içerir.
- **Çıktı dönüşümü:** Model OHLC değerlerini ayrı ayrı ürettiği için `high < open` gibi tutarsızlıklar olabilir. `high = max(open, high, close)` ve `low = min(open, low, close)` uygulanır; düzeltilen satır sayısı ekranda gösterilir. Kapanış fiyatı değiştirilmez.

Ölçülen CPU süreleri (bu bilgisayar, 256 mum girdi): model yükleme ~13 sn (ilk indirme dahil); tahmin `sample_count=1` ile 1 mum 0.08 sn, 6 mum 0.23 sn; `sample_count=5` ile 6 mum 0.91 sn.

**Değerlendirme (`backtest.py`)**
- Varsayılan 8 nokta, aralarında 6 mum (12 saat). Gereken geçmiş `256 + (n−1)·6 + ufuk` mumdur (en fazla 1000, Binance sınırı).
- Her noktada modele yalnızca o anda kapanmış 256 mum verilir; hedef mumlar girdiye girmez (kodda `assert` ve testte kontrol edilir).
- Referans: bilinen son kapanış, ufuktaki her adım için sabit.
- Metrik: kapanış MAE (USDT), adım bazında ve toplam, gözlem sayısıyla birlikte.
- **Sınırlamalar:** Gözlem sayısı küçüktür (ör. 8 nokta × 3 adım = 24); sonuçlar gürültülüdür ve kesin performans iddiası değildir. Ağırlıklar 2025-09-09 tarihlidir, bu tarihten sonraki mumlar ön eğitimde yer alamaz; ancak modelin benzer piyasa dönemlerini görmüş olması dışlanamaz. Örnek veri bir rastgele yürüyüştür; orada hiçbir model referansı sistematik olarak geçemez, bu yüzden örnek verideki MAE farkı anlamsızdır.

## Canlı doğrulama sonuçları (2026-12-01)

Canlı Binance verisi ve gerçek Kronos-mini ile yapıldı (`sample_count=1`, varsayılan örnekleme ayarları).

**Veri ve tahmin hattı**
- 257 mum istendi, 1 açık mum elendi, modele 256 kapanmış mum verildi. Son kapanmış mum 01.12 08:00 UTC, ilk tahmin mumu 10:00 UTC.
- Girdi `(256, 6)`, çıktı `(3, 6)`. Çıkarım süresi 0.23 sn.
- Arayüzdeki tahmin tablosu ve değerlendirme tablosu, `scripts/smoke_inference.py` ve aynı ayarlarla çalıştırılan değerlendirmeyle birebir aynı değerleri gösterdi (aynı veri + aynı seed = aynı sonuç).

**Walk-forward değerlendirmesi** — 304 kapanmış mum (06.11–01.12 UTC), ufuk başına 8 nokta, noktalar arası 6 mum, seed 42, 1, 2, 3, 4:

| Ufuk | Gözlem | Kronos MAE (seed 42) | 5 seed'de Kronos MAE (en düşük / ort. / en yüksek) | Referans MAE | Kronos daha iyi |
|---|---|---|---|---|---|
| 1 mum | 8 | 707.8 | 607.8 / 653.8 / 707.8 | 460.5 | 0/5 seed |
| 3 mum | 24 | 455.7 | 455.7 / 494.1 / 564.0 | 330.8 | 0/5 seed |
| 6 mum | 48 | 900.1 | 779.1 / 895.6 / 1037.9 | 637.4 | 0/5 seed |

Değerler USDT cinsinden kapanış MAE'sidir.

**Yorum:** Bu dönemde ve bu ayarlarla Kronos-mini, "son kapanış sabit kalır" referansından daha yüksek hata verdi. Seed değiştirmek model hatasını yaklaşık ±%10–15 oynattı, ancak 15 denemenin hiçbirinde sıralamayı değiştirmedi. Kısa vadeli BTC fiyatı rastgele yürüyüşe yakın davrandığı için bu referansı geçmek zordur.

Sonuç tek başına kesin bir hüküm değildir: değerlendirme noktaları yaklaşık 3.5 günlük tek bir döneme (27.11–01.12) aittir ve birbirine yakın olduğu için gözlemler bağımsız sayılmaz. Daha geniş dönem ve `sample_count > 1` ile yapılan değerlendirme aşağıdadır.

## Geniş değerlendirme (2026-12-05)

`scripts/evaluate_history.py` ile, Binance'ten sayfalı olarak çekilen uzun geçmiş üzerinde yapıldı.

- **Veri:** 10.09.2025 – 05.12.2026, 5418 kapanmış mum, boşluk yok. Başlangıç tarihi, Kronos-mini ağırlıklarının yayımlandığı günün (2025-09-09) ertesi seçildi; böylece değerlendirilen hiçbir mum modelin ön eğitim verisinde yer alamaz. Fiyat bu dönemde 43k ile 125k USDT arasında değişti.
- **Kurulum:** ufuk 6 mum, her 12 mumda (24 saat) bir değerlendirme noktası → **430 nokta**, adım başına 430, toplam 2580 gözlem. Noktalar arası mesafe ufuktan büyük olduğu için hedef pencereleri örtüşmez.
- **Eşleştirilmiş karşılaştırma:** Her noktada `model hatası − referans hatası` hesaplandı (negatif = model daha iyi). Yaklaşık %95 güven aralığı `ortalama ± 1.96 · std / √n` ile verildi; fiyat hataları zamana bağlı olduğundan aralık yaklaşıktır.

| Ayar | Kronos MAE (tüm adımlar) | Referans MAE | Fark aralığı (adım 1…6, USDT) | Kronos'un daha iyi olduğu noktalar | Hüküm |
|---|---|---|---|---|---|
| `sample_count=1` | 863.2 | 585.1 | +207 … +329, tüm aralıklar > 0 | %31–34 | her adımda referans daha iyi |
| `sample_count=5` | 708.4 | 585.1 | +92 … +159, tüm aralıklar > 0 | %31–40 | her adımda referans daha iyi |

Adım bazında MAE (USDT):

| Adım | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Referans | 351.1 | 479.1 | 575.1 | 608.0 | 734.7 | 762.5 |
| Kronos, `sample_count=1` | 557.7 | 730.8 | 851.2 | 923.1 | 1024.8 | 1091.4 |
| Kronos, `sample_count=5` | 443.5 | 600.9 | 697.6 | 766.6 | 847.9 | 894.1 |

**Neden kaybediyor?** `sample_count=1` sonuçlarının ayrıntısına bakıldığında:
- Sistematik yön kayması yok: ortalama işaretli hata adım başına yalnızca 26–58 USDT.
- Model gerçeğe çok yakın büyüklükte hareketler öngörüyor (1. adımda tahmin edilen ortalama hareket 346 USDT, gerçek 351 USDT), ama yönü yalnızca %46–50 oranında tutturuyor. Tahmin edilen ve gerçek hareket arasındaki korelasyon 1. adımda −0.19, sonraki adımlarda sıfıra yakın.
- Yani tek örneklemli Kronos bir beklenen değer değil, gerçekçi ama yönü rastgele **bir senaryo** üretiyor. Böyle bir tahmin, "fiyat değişmez" demekten daha fazla hata yapar. 5 yolun ortalamasını almak tahmini yumuşatıp hatayı azaltıyor, ama farkı kapatmıyor.

**Sonuç:** Bu veride, bu ayarlarla ve ince ayar yapılmadan Kronos-mini'nin 2 saatlik BTC/USDT kapanış tahmini, "son kapanış sabit kalır" referansından istatistiksel olarak anlamlı biçimde daha kötüdür. Daha büyük Kronos modelleri, daha fazla örnek yol veya BTC verisiyle ince ayar denenmedi.

Tekrar üretmek için (sanal ortam etkin, proje klasöründe):

```powershell
python scripts/evaluate_history.py
```

```powershell
python scripts/evaluate_history.py --sample-count 5
```

Sonuçlar ekrana yazılır ve `results/` klasörüne CSV olarak kaydedilir (bu klasör git'e eklenmez). `sample_count=1` CPU'da ~80 sn, `sample_count=5` ~7.5 dk sürdü. Tahminler 32'lik parçalar halinde yapılır; aynı seed ile aynı sonucu almak için parça boyutu da aynı kalmalıdır.

## Lisans

Bu proje [MIT lisansı](LICENSE) ile yayımlanır. `vendor/Kronos` altındaki upstream Kronos kodu ve Hugging Face'teki model ağırlıkları da MIT lisanslıdır ve kendi lisans koşullarına tabidir.

## Hata hangi katmandan geliyor?

| Belirti | Katman | Bakılacak yer |
|---|---|---|
| "Veri alınamadı", TLS/zaman aşımı/HTTP kodu | Veri (ağ/API) | `market_data.fetch_klines_raw` |
| "Veri doğrulaması başarısız", "kesintili", "tekrarlanan" | Veri (içerik) | `market_data.validate_candles` |
| "Model hatası", indirme veya `ModuleNotFoundError: model` | Model | `kronos_model.load_predictor`, `vendor/Kronos` |
| Yanlış satır sayısı/zaman, NaN fiyat | Model çıktısı | `kronos_model.check_forecast` |
| Grafik/tablo yanlış görünüyor ama `smoke_inference.py` doğru | Arayüz | `app.build_chart` |

`scripts/smoke_inference.py` arayüzü hiç kullanmaz. O çalışıyor ama ekran çalışmıyorsa sorun arayüzdedir.

## Sorun giderme

- **`Binance ile güvenli (TLS) bağlantı kurulamadı`**: Ağınız (okul/iş/ISS) `api.binance.com` adresini engelliyor olabilir. Bu projenin geliştirildiği ağda istek, bir ara cihaz (filtre) tarafından yerel bir engelleme sayfasına yönlendiriliyordu. Başka bir ağda deneyin veya örnek veri modunu kullanın.
- **HTTP 429/418**: İstek sınırı aşıldı; birkaç dakika bekleyin.
- **Kod güncellendikten sonra `AttributeError` (ör. `'CandleSet' object has no attribute ...`)**: Streamlit çalışırken `app.py`'yi yeniden okur ama içe aktarılan modülleri bellekteki eski haliyle kullanmaya devam edebilir. Terminalde `Ctrl+C` ile durdurup `streamlit run app.py` ile yeniden başlatın.
- **`ModuleNotFoundError: No module named 'model'`**: `vendor/Kronos` klasörü boş; `git submodule update --init` çalıştırın.
- **Model indirilemiyor**: `huggingface.co` adresine erişimi kontrol edin. Ağırlıklar bir kez indirildikten sonra internetsiz de yüklenir.
- **`py -3.11` bulunamadı**: Python 3.11'i python.org'dan kurun; `py -0p` ile kurulu sürümleri listeleyin.
- **Bellek**: Kronos-mini küçüktür (4.1M parametre); 8 GB RAM yeterlidir. Değerlendirme noktası sayısını çok artırmayın.
