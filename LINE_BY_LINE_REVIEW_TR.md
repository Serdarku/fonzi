# FONZİ 1.0 – Dört dosyalık kod denetimi

İncelenen kaynak: `Serdarku/fonzi`, `main` dalı. Dosya içerikleri GitHub'dan okunmuştur.
Aşağıdaki satır aralıkları bu incelemede kullanılan dosya sürümüne göredir; dosya değişirse
satır numaraları kayabilir. Bu rapor kodun çalıştırıldığı anlamına gelmez.

Öncelik:
- **P0:** finansal sonuçları yanlış gösterebilir veya backtest güvenilirliğini bozar.
- **P1:** önemli matematik/veri kalitesi riski.
- **P2:** tasarım, okunabilirlik veya bakım iyileştirmesi.

---

## 1. `fonzi/analysis/master.py` (189 satır)

| Satırlar | Öncelik | Bulgu ve senaryo | Düzeltme |
|---|---|---|---|
| 16–37 | P2 | `_sentiment_score` öneri metnini yalnızca `.lower()` ile normalize ediyor. `"Strong Buy"`, `"strong-buy"` ve Türkçe değerler sözlükte yok; varsayılan 50 puan veriliyor. | Normalize fonksiyonu: boşluk/tireleri `_` yap, sağlayıcıya özgü enum eşlemesi tut; bilinmeyen değeri `None` yap. |
| 38–51 | P1 | Analist `upside_pct` puana sabit +6/+12/-15 ekliyor. Hedef fiyatların tarih, analist sayısı, dağılımı ve sağlayıcı kalitesi dikkate alınmıyor. Tek analistin eski hedefi skoru yapay biçimde yükseltebilir. | Hedef fiyatı sadece yeterli analist sayısı + güncellik varsa kullan; medyan, kapsama sayısı ve yayın tarihi raporla. |
| 54–60 | P2 | Verdict eşikleri sabit. Eşiklerin BIST evreni, vade ve piyasa rejimi bazında kalibre edildiğine dair mekanizma yok. | Eşikleri versiyonlu config'e taşı; out-of-sample kalibrasyon raporu üret. |
| 63–74 | **P0** | `_compute_kelly` kazanma olasılığını `0.30 + score*0.42` ile varsayıyor. Skorun gerçek kazanma olasılığı olduğuna dair kalibrasyon yok. Kelly formülü \(f=p-q/b\) ancak p ve net ödül/risk b gerçek dağılımdan tahmin edilmişse anlamlıdır. Skorun 70 olması p=0.594 demek değildir. | Kelly'yi varsayılan rapordan kaldır. Yalnızca walk-forward işlem sonuçlarından kalibre edilmiş p ve payoff dağılımı varsa, fractional Kelly + pozisyon tavanı + belirsizlik indirimi kullan. |
| 77–84 | P1 | `hist_src`, `info_src` ve finansal veri kaynağı ayrı; fakat tek `source` alanı bunları temsil edemez. `source` seçimi ile `build_snapshot(... source=hist_src)` farklı davranabilir. Örneğin fiyat demo, şirket bilgisi canlı ise rapor `source` ve snapshot farklı kaynakları gösterebilir. | `DataProvenance` nesnesinde `price_source`, `profile_source`, `financial_source`, `news_source` alanlarını ayrı tut. |
| 80–82 | P1 | `is_demo` yalnızca fiyat ve şirket bilgisini kontrol ediyor. Finansallar, analist ve haberler demo/eksik olabilir; kaynak bayrağı taşınmıyor. | Her alt veri kümesine `is_demo`, `observed_at`, `quality` ekle; raporun `is_demo` durumunu tüm bileşenlerden türet. |
| 81–85 | P1 | Finansal tablolar yalnızca `info_src != "demo"` ise alınıyor. Fiyat kaynağı demo olsa bile finansal profil canlı olabilir; tersine info canlı ama financials boş/eskimiş olabilir. | Provider'dan her veri setini bağımsız iste ve doğrula. |
| 89–95 | P1 | Kompozit skorun ağırlıkları `settings` üzerinden geliyor; ağırlıkların toplamının 1 olduğu doğrulanmıyor. Toplam 1 değilse 0–100 aralığı korunmayabilir. | Başlangıçta `sum(weights)>0` ve her ağırlık `>=0` kontrol et; mevcut bileşenlere göre normalize et. |
| 98–106 | P1 | Güven etiketi yalnızca teknik ve temel skor farkına bakıyor. Veri kalitesi, analist örneklemi ve skorun kapsadığı metrik sayısı yok. Aynı skor farkı, biri demo diğeri canlı veri olan raporlarda aynı güveni üretir. | `confidence` = veri kalitesi + kapsam + model uyumu + tarihsel kalibrasyon; bileşenleri ayrı göster. |
| 108–113 | P2 | Vade sınıflandırması iki skora ve kompozit skora dayanıyor; volatilite, likidite ve rejim göz ardı ediliyor. | Vade etiketi üretimini risk/rejim motoruna taşı; sinyalden bağımsız açıklama üret. |
| 121–130 | P2 | `if analyst.get("upside_pct")` ve `if fund.consensus_upside_pct` sıfır değerini yokmuş gibi ele alıyor. Sıfır yükseliş nötr bilgidir, yokluk değildir. | `is not None` kullan. |
| 143–149 | P2 | `kelly or 0` ile Kelly hesaplanamaması, sıfır Kelly gibi yazdırılıyor. Kullanıcı "hesaplanamadı" yerine "%0.0" görür. | `None` için “hesaplanamadı / kalibre edilmiş olasılık yok” yaz. |
| 155–188 | P1 | Rapor tek `source` ve tek `is_demo` ile tamamlanıyor; alt motorların eksik veri nedenleri, veri tarihleri ve model versiyonları yok. | Rapor şemasına `provenance`, `coverage`, `warnings`, `engine_version`, `config_hash` ekle. |

### Master matematik notu
Kelly'nin klasik binary formu:
\[
f^* = p - \frac{1-p}{b}
\]
Burada `p` gerçek kazanma olasılığı, `b` kaybedilen 1 birime karşı kazanılan net birimdir. Mevcut kod `b=RR` ve `p=score dönüşümü` kullanıyor. Formülün cebiri doğru; **p'nin skor üzerinden tahmin edilmesi kanıtsız**. Bu nedenle sorun matematiksel formül değil, girdinin istatistiksel geçerliliği.

---

## 2. `fonzi/analysis/technical.py` (659 satır)

| Satırlar | Öncelik | Bulgu ve hata senaryosu | Düzeltme |
|---|---|---|---|
| 24–27 | P2 | SMA fonksiyonu genel olarak doğru; fakat `n<=0` veya boş/tekrarlı index kontrolü yok. | Parametre doğrulaması ve OHLCV giriş sözleşmesi ekle. |
| 30–34 | P2 | EMA `adjust=False` ile recursive EMA kullanıyor. Yaygın bir tanım; ancak TA-Lib/TradingView başlangıç seed'i farklı olabilir. | Referans platform ile toleranslı test; engine metodolojisini raporla. |
| 37–40 | P2 | WMA her pencere için Python lambda çalıştırıyor; büyük BIST evreni taramalarında yavaş olabilir. | NumPy/Numba/vektörleştirilmiş uygulama veya hesaplama cache'i. |
| 43–58 | P2 | DEMA/TEMA/T3 zincirleri aynı EMA seed davranışını miras alıyor. Çok kısa seride NaN/warm-up uzar. | Minimum geçmiş bar şartını indikatör bazında belirt. |
| 61–69 | **P0** | `_rsi` satırlarında `rsi.fillna(100.0)` ilk warm-up dönemindeki NaN değerlerini 100 yapar. Örneğin 14 periyot RSI için ilk 14 barın önemli kısmı geçerli RSI olmamasına rağmen aşırı alım gibi görünür. `avg_gain==0 & avg_loss==0` kontrolü NaN warm-up'ı yakalamaz. | NaN'ları NaN bırak; yalnızca `avg_loss==0 & avg_gain>0` için 100, `avg_gain==0 & avg_loss>0` için 0, ikisi de sıfırsa 50 ata. |
| 72–76 | P2 | MACD EMA warm-up değerleri NaN olabilir; sonraki sinyal EMA da bu başlangıç NaN'larından etkilenir. | MACD/Signal için açık warm-up kuralı ve referans fixture. |
| 79–86 | P2 | Bollinger `%B` bant genişliği sıfırsa NaN; doğru koruma var. Ancak sıfır varyanslı seride `%B` yoktur, skor katmanında veri yokluğu olarak kalmalı. | Mevcut NaN korumasını koru; NaN'ı nötr oya çevirmeden açıklama ekle. |
| 89–99 | P1 | ATR Wilder benzeri EWM ile hesaplanıyor; fakat başlangıç değeri ilk TR'den EWM başlatılıyor. Wilder klasik başlangıç SMA'sı ile birebir aynı değil. | İstenen referans tanımını seç; ilk ATR'yi `mean(TR[0:n])`, sonrası Wilder recurrence ile hesapla. |
| 102–113 | P1 | ADX DI ve DX hesapları makul; fakat ADX ilk geçerli değeri ve sıfır `+DI + -DI` durumu ayrıca test edilmemiş. | Sabit seri, tek yönlü seri, yatay seri ve boşluk testleri ekle; warm-up NaN kalsın. |
| 116–122 | P1 | Stochastic'te `high_max == low_min` ise NaN doğru; ancak rapor motoru bu eksikliği açıkça göstermiyor. | `indicator_status` ile `INSUFFICIENT_RANGE` işaretle. |
| 125–170 | **P1** | SuperTrend `direction` serisini baştan `+1` ile dolduruyor. ATR henüz hazır değilken yön serisi yine 1. Son bar verisi de geçersizse yön varsayılan bullish kalabilir. | ATR oluşana kadar direction NaN olsun; ilk geçerli SuperTrend barında başlangıç yönünü açık kural ile ata. |
| 139–165 | P1 | SuperTrend final band/flip algoritması TradingView referansıyla karşılaştırılmamış. Sınırda `close == band`, gap ve ilk ATR barı davranışı sonucu değiştirir. | Altın test seti ve Pine/TA-Lib karşılaştırması; eşitlik durumunu dokümante et. |
| 173–175 | P2 | OBV hacim verisi NaN'ları sıfıra çeviriyor; negatif hacim veya duplicate bar kontrolü yok. | Girişte hacim `>=0`, index unique ve sıralı kontrolü. |
| 178–181 | P2 | `VWAP20` rolling 20 bar VWAP; seans içi VWAP değildir. İsim doğru biçimde “20 bar rolling VWAP” olarak açıklanmalı. | UI/rapor etiketini `Rolling VWAP (20 bar)` yap. |
| 184–190 | **P1** | `_last` son geçerli değeri alıyor; son bar indikatörü NaN ise önceki bar değerini döndürüyor. Böylece son kapanış fiyatı ile eski indikatör birlikte değerlendirilir. | `series.iloc[-1]` NaN ise `None` döndür; eski değer için ayrı `last_valid_value` ve timestamp taşı. |
| 214–245 | P1 | Pivot fonksiyonu her zaman `df.iloc[-2]` kullanıyor. Tamamlanmış günlük seride son kapanış da geçerli olabilir; intraday seride ise önceki bar, önceki günün pivotu değildir. | `interval`/session bilgisi al; günlük pivot için önceki tamamlanmış seansı grupla. |
| 248–264 | P2 | Fibonacci, lookback penceresindeki en yüksek/en düşük değerleri kullanıyor; trend yönü ve swing pivot sırası yok. Bu bir range ölçümüdür, her durumda klasik trend retracement değildir. | Swing-high/low pivotları ve trend yönünü belirle; hesaplanan seviyeye başlangıç/bitiş swing tarihini ekle. |
| 267–292 | P1 | `enrich_dataframe` sadece Close ve OHLCV sütunlarının var olduğunu varsayıyor. Kolon eksikliği, sıfır/negatif fiyat, sırasız tarih ve duplicate bar durumunda hata veya yanlış seri oluşabilir. | `validate_ohlcv()` ön koşulu ekle; input kopyasını normalize et. |
| 295–310 | **P1** | Analiz için minimum 20 bar deniyor; fakat SMA50/100/200, ADX, MACD ve T3 için çok daha fazla bar gerekir. Kısmi indikatörlerle 0–100 skor üretilir. | Her gösterge için minimum warm-up belirle; `coverage_pct` ve skor güveni raporla. |
| 313–338 | **P1** | `_last` kaynaklı stale indikatör problemi bu satırlarda rapora taşınır. `st_dir` son NaN ATR dönemlerinde 1 olabilir. | En son satır geçersizse oy üretme; eksik göstergeler için uyarı üret. |
| 343–390 | P1 | SMA/EMA/T3/SuperTrend/ADX oyları aynı trend faktörünü tekrar ölçüyor. Ağırlıklar gösterge sayısı üzerinden etkileniyor; korelasyon için düzeltme yok. | Oyları gösterge yerine faktör gruplarında birleştir: trend, momentum, hacim, volatilite. Her faktör tek üst ağırlık alsın. |
| 395–435 | P1 | RSI <30 için otomatik güçlü AL; güçlü düşüş trendinde RSI uzun süre aşırı satımda kalabilir. | RSI sinyalini trend/rejim filtresiyle koşullandır; dönüş teyidi olmadan güçlü al üretme. |
| 438–459 | P2 | MACD histogram eğimi yalnızca son iki değerle ölçülüyor; küçük gürültü sinyali değiştirebilir. | Histogram slope için birkaç bar, ATR normalize değer ve eşik kullan. |
| 462–481 | P2 | Stochastic kesişiminde önceki bar ile gerçek crossover aranmaz; yalnızca `%K > %D` durumu var. | Crossover tanımı: önceki `%K<=%D`, son `%K>%D` ve oversold koşulu. |
| 484–502 | P2 | Bollinger `%B` alt banda yakınlığı doğrudan AL sayıyor; trend aşağıysa band boyunca yürüyüşte tekrarlı erken al sinyali üretir. | Mean-reversion sinyalini trend filtresiyle birleştir; squeeze breakout ayrı faktör olsun. |
| 505–535 | P1 | Hacim oranı son 5/20 ortalamasını karşılaştırıyor; güncel barın kısmi hacmi veya seans uzunluğu farklılığı hesaba katılmıyor. | Günlük bar tamamlanma kontrolü; intraday ise aynı seans saatiyle normalize hacim. |
| 538–548 | P2 | Rolling VWAP için AL/SAT oyunun ağırlığı sabit; 20 bar rolling VWAP birikimli seans hacmini temsil etmez. | İsmi ve yorumunu düzelt; ağırlığını hacim faktöründe sınırla. |
| 551–560 | **P1** | `cat_weights` her oy için tekrar ekleniyor. Aynı kategoriye daha fazla indikatör eklemek o kategorinin toplam skor ağırlığını otomatik büyütür. | Önce kategori içi ortalama, sonra kategori ağırlıklı ortalama hesapla. |
| 579–594 | P2 | ATR yüzde ve Bollinger bandwidth eşikleri tüm BIST hisseleri/vadeler için sabit. | Sektör/likidite/vade koşullarına göre normalize et veya yüzdelik dilim kullan. |
| 597–613 | P1 | Pivot, Fibonacci, destek ve direnç listeleri farklı zaman ufuklarından geliyor; seviye kaynağı ve önem derecesi kayboluyor. | Her seviyeye `kind`, `timeframe`, `source`, `strength`, `observed_at` ekle. |
| 616–643 | **P1** | Stop ve hedefler son fiyat üzerinden hesaplanıyor; giriş aralığının hangi noktasında işlem yapıldığı hesaba katılmıyor. Ayrıca SuperTrend stop güncellemesinde `min(stop_loss, st_val*0.99)` kullanımı stopu sıkılaştırmak yerine daha aşağı çekebilir. | Giriş fiyatı seçimine göre risk/ödül hesapla. Long stop için mevcut stop ile geçerli trailing stop arasında `max()` mantığını kullan; stopun fiyattan aşağıda olduğunu doğrula. |
| 645–659 | P2 | `chart_bars` doğrulanmıyor; `chart_bars<=0` beklenmedik tail davranışı üretebilir. Grafik serisi son veri barının tamamlanmış olup olmadığını belirtmiyor. | Pozitif integer doğrulaması ve `is_final` metadata ekle. |

### Teknik matematik doğrulaması
- RSI: Wilder smoothing için `alpha=1/n`, `adjust=False` makul. Hata, warm-up NaN'larının 100'e çevrilmesi.
- ATR: True Range tanımı doğru; Wilder ilk seed'i referans platformla aynı değil.
- ADX: `+DM/-DM`, DI, DX ve ADX yapısı genel olarak doğru; warm-up ve zero-denominator davranışı test edilmeli.
- Bollinger: `ddof=1` pandas varsayılanıdır; bazı platformlar population std (`ddof=0`) kullanır. Aynı parametreyle birebir eşitlik beklenmemeli.
- SuperTrend: yaygın algoritma ailesi; referans platformun final-band güncelleme/eşitlik kurallarıyla doğrulanmalı.
- Pozisyon boyutu: risk bütçesi oranı ile stop mesafesi oranı ayrıştırılmalı; mevcut formülün `default_risk_per_trade` birimi config'te kesin olarak tanımlanmalı.

---

## 3. `fonzi/analysis/fundamental.py` (515 satır)

| Satırlar | Öncelik | Bulgu ve hata senaryosu | Düzeltme |
|---|---|---|---|
| 17–25 | P2 | `_sf` NaN/inf filtreliyor; fakat `bool`, string para birimleri veya sayısal metinlerde binlik/ondalık ayraç karmaşası için açık sözleşme yok. | Kaynak adapter'ında parse et; domain katmanına yalnızca Decimal/float ve unit gönder. |
| 28–34 | **P0** | `_pct`, `abs(value)<=2` ise 100 ile çarpıyor. Kaynak `%1.5` değerini 1.5 olarak veriyorsa 150% olur; `2.0` hem 2% hem 200% anlamına gelebilir. Kaynak birimi bilinmeden eşik sezgisi güvenilir değil. | `unit="fraction"` veya `unit="percent"` zorunlu olsun; tahmin etme. |
| 37–43 | **P0** | `_ratio_debt_equity`, değer 8'den büyükse 100'e bölüyor. Kaynak 12.0x kat oranı döndürürse 0.12x'e dönüşür; borçluluk 100 kat düşük gösterilir. | Provider'a özel mapping: yfinance `debtToEquity` yüzde formatındaysa yüzde olarak normalize et; başka kaynağın ratio değerini dokunmadan al. |
| 46–55 | P1 | `_find_row_val` ilk substring eşleşmesini seçiyor. `"Net Income Common Stockholders"` ve `"Net Income"` gibi satırlarda yanlış satır seçilebilir; kolonların tarih sırası da varsayılıyor. | Tam eşleşme önceliği + alias registry + period_end sıralaması. |
| 58–105 | **P0** | Piotroski F-Score'da eksik kriterler `details` içinde yok; `len(details)>=5` ise bulunan olumlu kriterler 9'a ölçekleniyor. Örneğin 5 kriterin 5'i olumluysa `round(5*9/5)=9` çıkar. Bu gerçek Piotroski 9/9 değildir. | 9 kriterin tamamı hesaplanamıyorsa `score=None` veya `available_criteria` ile kısmi skor ver; asla 9'a ölçekleyip tam skor gibi sunma. |
| 66–92 | P1 | `lt_debt_now = ... or 0.0` eksik borç satırını gerçek sıfır borç gibi ele alır; leverage improvement puanını yapay biçimde artırabilir. | Eksik değeri `None` bırak; karşılaştırmayı yalnızca iki dönem de varsa yap. |
| 72–100 | P1 | ROA ve varlık devir hızı hesaplarında dönem net kâr/ciro ile dönem sonu aktif kullanılıyor; ortalama aktif kullanımı daha doğru olabilir. | Başlangıç ve bitiş aktif ortalamasını kullan; dönem uzunluğu ve yıllıklandırmayı açıkla. |
| 108–139 | **P1** | Altman Z formülü klasik halka açık imalat şirketi modeli; tüm banka dışı sektörlere aynı katsayı ve eşiklerle uygulanması metodolojik olarak hatalı olabilir. | Şirket tipi/model varyantı seç: Z, Z' veya Z''; finansal kurumlarda uygun olmayan modeli kullanma. |
| 145–166 | P1 | `is_bank` yalnızca sektör metninde `"bank"` veya `"finans"` arıyor. `"Financial Services"`, `"Insurance"` gibi sınıflandırmalar eksik kalabilir. | GICS/ICB/yerel sektör kodu üzerinden açık sektör haritası. |
| 168–185 | P1 | EPS ve BVPS `or` ile seçiliyor. Sıfır değer yok sayılır; `trailingEps=0` iken forward EPS seçilebilir. Bu davranış veri anlamına göre bilinçli olmalı. | `is not None` ile seç; trailing/forward ayrımını ayrı raporla. |
| 174–185 | **P0** | EPS/PE ve BVPS/PB oranlarından türetilen değerler, farklı dönem ve tanımda olabilir. TTM EPS, forward PE ve book value karışırsa sentetik EPS/BVPS tutarsız olur. | Her metrikte dönem/tarih/forward flag taşı; türetilmiş rasyo için uyumlu dönem kontrolü. |
| 188–204 | P1 | PEG, büyüme oranı yüzde biriminde kullanıldığında `PE / growth_pct` tanımına yakın; büyüme 0.2 fractional gelirse `_pct` ile 20 olur. Ancak negatif/çok yüksek/tek dönem büyüme için PEG ekonomik olarak anlamlı değildir. | 3–5 yıllık sürdürülebilir EPS büyümesi, kaynak ve yüzde birimini açıkça kullan; negatif büyümede PEG üretme. |
| 222–260 | P1 | F/K, PD/DD ve FD/FAVÖK sabit eşiklerle puanlanıyor. Sektör, faiz, enflasyon, kârlılık kalitesi ve büyüme yok. Negatif FD/FAVÖK için de pahalı skoru veriliyor; ekonomik olarak anlamlı değil. | Sektör peer dağılımı ve pozitif EBITDA koşulu; negatif/çok küçük paydada metriği `N/M` yap. |
| 264–327 | P1 | ROE, marj, borç ve cari oran eşikleri her sektör için aynı. Banka ve sanayi şirketleri aynı likidite/borç ölçütleriyle kıyaslanmamalı. | Banka, holding, sigorta, sanayi, GYO için ayrı model. |
| 330–369 | P1 | FCF pozitifliği tek başına 80, negatifliği 28 puan. FCF ölçeği, capex döngüsü ve dönem uzunluğu hesaba katılmıyor. | FCF yield, FCF/net income, çok yıllı süreklilik ve sektör bağlamı. |
| 372–395 | P0 | Piotroski kısmi veri puanı, Altman model sınırlaması ve demo fallback aynı skor bileşenlerine giriyor; veri kalitesi/coverage puan içinde ayrıştırılmıyor. | Model uygunluğu ve kapsama alanı raporlanmalı; demo puanı canlı finansal puanla aynı güven düzeyinde sunulmamalı. |
| 398–420 | P1 | Buffett kalite skoru yalnızca mevcut kontrollerin ortalaması. 2 kriteri olan şirketin 100 puanı, 5 kriteri olan şirketin 80 puanıyla aynı güven düzeyinde sunulabilir. | `n_available`, kapsam oranı ve minimum kriter sayısı ile birlikte göster. |
| 423–440 | P1 | Graham sayısı formülü \(\sqrt{22.5 \times EPS \times BVPS}\) klasik kuraldır; fakat güncel faiz, büyüme, sektör ve sermaye yoğunluğu için tek başına içsel değer değildir. | “Heuristik gösterge” etiketi; sonuç konsensüsüne ağırlığı sınırla. |
| 442–458 | **P1** | Hedef F/K 8x banka, 11x diğer tüm sektörler için sabit. Bu çarpanların sektör/ROE/ülke riskine göre kalibrasyonu yok. | Sektör peer median/percentile ve ROE ile uyarlanmış çarpan. |
| 460–477 | **P1** | Peter Lynch çarpanında büyüme `earn_growth` değerinden 5–14 aralığına kırpılıyor. Bir dönemlik büyüme yüzdesini doğrudan hedef F/K çarpanı yapmak sürdürülebilir büyüme varsayımıdır. | Çok yıllı EPS CAGR ve borç/sermaye kalitesi filtresi; yöntem uygun değilse değer üretme. |
| 479–493 | P1 | ROE/12 ile hedef PD/DD belirleniyor; bu bağıntı teorik olarak cost of equity ve sürdürülebilir büyüme içermiyor. | Gordon residual income yaklaşımı: \(P/B=(ROE-g)/(k_e-g)\), geçerli varsayımlar ve `k_e>g` koşuluyla. |
| 495–500 | **P0** | Farklı ve birbirine korelasyonlu dört modelin basit aritmetik ortalaması `consensus_fv` yapılıyor. Graham, hedef P/E ve Lynch aynı EPS girdisini paylaşabilir; model sayısı arttıkça aynı veri tekrar ağırlık kazanır. | Model bazlı güven/uygunluk ağırlığı; bağımsız yöntemleri ayrı göster; medyan/dağılım ve senaryo aralığı ver. |
| 503–506 | P2 | Temel skorun ağırlıkları, skor bileşenlerinin veri kapsamı ve sektör uygunluğu raporlanmıyor. | Skor açıklama tablosu ve coverage. |
| 509–515 | P2 | Son raporda kaynak tarihi, para birimi, dönem, restatement ve hesaplama versiyonu yok. | `FinancialProvenance` ve `engine_version` ekle. |

### Fundamental matematik notları
- Piotroski F-Score 9 ayrı ikili koşuldan oluşur. Eksik kriterleri mevcut kriterlerin oranını 9'a ölçekleyerek tamamlamak orijinal F-Score değildir.
- Altman Z'nin katsayıları şirket tipi ve örneklemine bağlıdır; tek formülü her sektör için evrensel finansal sağlık skoru sayma.
- PEG büyüme birimi yüzde olmalıdır (ör. %20 için 20); 0.20 ile 20 karıştırılmamalıdır.
- Graham sayısı ve sabit F/K çarpanları tek başına adil değer kanıtı değildir.
- Konsensüs değerinin basit ortalaması korelasyon ve model belirsizliğini yok sayar.

---

## 4. `fonzi/analysis/backtest.py` (180 satır)

| Satırlar | Öncelik | Bulgu ve hata senaryosu | Düzeltme |
|---|---|---|---|
| 18–24 | P2 | `golden_cross` adı altında SMA20/SMA50 kullanılıyor. Klasik Golden Cross genellikle SMA50/SMA200 kesişimidir. | Strateji adını `sma20_50_trend` yap veya 50/200 uygula. |
| 27–45 | P1 | MACD/Golden Cross/SuperTrend boolean sinyalleri NaN warm-up döneminde False→0 olur; bu dönem nakit sayılır. Başlangıç tarihine göre benchmark ve strateji karşılaştırması etkilenir. | Warm-up dönemi `tradable=False` olsun; test başlangıcını ilk geçerli sinyalden başlat. |
| 29–34 | P2 | RSI mean-reversion `ffill` ile pozisyon durumunu koruyor; mantık anlaşılır, fakat sinyal üretimi ile emir yürütme katmanı ayrılmamış. | `target_position` sinyali ayrı, `execution` ayrı modül. |
| 48–59 | **P0** | `capital` ve `commission` doğrulanmıyor. Negatif sermaye, komisyon <0 veya >=1 gibi girdiler anlamsız pozisyon ve sonuç üretir. | `capital>0`, `0<=commission<1`, `slippage>=0` doğrula. |
| 63–74 | **P1** | `len(df)<35` iken sıfır getiri raporlanıyor. 35 bar, SMA50/200 için yeterli değildir; stratejiye göre warm-up farklı. Sıfır getiri veri yetersizliğini gerçek performans gibi gösterebilir. | `status="INSUFFICIENT_DATA"` ve gerçek başlangıç/bitış tarihi; sıfır performans uydurma. |
| 77–86 | **P0** | Sinyal `signals[i-1]` ile geciktiriliyor, look-ahead azaltılıyor; fakat işlem aynı günün `Close` fiyatından yapılıyor. Kapanışta oluşan sinyal, sonraki günün kapanışında yürütülmüş gibi modelleniyor. Gerçekçi varsayılan next-open olmalı. | `signal[t]` → `open[t+1]` emri; açılış gap'i ve kayma dahil. |
| 90–101 | P1 | Pozisyon tam sermayeyle, fractional shares ile açılıyor. Lot büyüklüğü, nakit rezervi, minimum işlem tutarı ve kısmi dolum yok. | Execution modelinde lot_size, max exposure, cash buffer ve fill policy. |
| 102–119 | P1 | Kapanan işlemlerde komisyon iki tarafta hesaba katılıyor; fakat kayma, vergi/diğer ücretler ve açık pozisyonun kapanış maliyeti yok. | Her fill için maliyet modeli; dönem sonunda forced close veya açık pozisyon ayrı değerle. |
| 123–128 | **P1** | Açık pozisyon son equity'ye dahil ama `trades` listesine eklenmiyor. `total_trades`, win rate ve profit factor açık pozisyonu dışarıda bırakıyor. | Forced liquidation veya `open_trade` alanı; performans metrikleri tutarlı olsun. |
| 130–137 | P1 | Buy & Hold ilk kapanıştan son kapanışa hesaplanıyor; komisyon/temettü/bedelsiz ve stratejinin ilk işlem tarihine göre eşleşme yok. | Aynı başlangıç sermayesi, aynı işlem takvimi, masraf ve corporate action ile benchmark. |
| 139–146 | P1 | Drawdown serisi ilk gözlenen equity'den başlıyor; başlangıç sermayesi ayrıca eklenmeli. İlk gün gap zararı varsa MDD eksik kalabilir. | Equity curve'e başlangıç noktası ekle; peak/trough timestamp raporla. |
| 148–154 | **P1** | Sharpe risk-free rate kullanmıyor; Sortino aşağı yönlü standart sapmayı yalnızca negatif getiriler alt kümesinde `std()` ile hesaplıyor. Standart downside deviation çoğunlukla tüm dönem getirilerinde `min(r,0)^2` ortalamasının kareköküdür. | RF serisi ve downside deviation tanımını açıkça uygula. |
| 156–157 | **P1** | CAGR için `len(edf)/252` kullanılıyor; gerçek takvim süresi yerine bar sayısı varsayılıyor. Eksik seans/haftalık veri veya farklı intervalde yanlış yıllıklandırır. | `first_timestamp` ve `last_timestamp` üzerinden actual/365.25. |
| 159–164 | P1 | Profit Factor yalnızca kapanmış işlemlerin TL PnL'ından hesaplanıyor; açık pozisyon dışarıda. Hiç zarar yoksa 99.0 sentinel kullanılıyor. | `None` veya `inf` + açık pozisyon tanımı; sentinel 99 kullanma. |
| 166–179 | P2 | Sonuç modelinde veri kaynağı var ama fill listesi, benchmark varsayımları, komisyon/kayma ve test metodolojisi yok. | Backtest report'a `execution_model`, `costs`, `benchmark`, `data_quality`, `warmup_bars` ekle. |

### Backtest matematik doğrulaması
- Komisyonlu alış miktarı: `shares = cash / (price*(1+commission))` cebirsel olarak alış komisyonunu nakitten düşer.
- Satış tahsilatı: `shares*price*(1-commission)` satış komisyonunu düşer.
- Ancak bu iki yönlü komisyon, açılış fiyatı/next-open, kayma, vergi ve açık pozisyon kapanış maliyetini çözmez.
- Sharpe: `(mean(excess_daily_return)/std(daily_return))*sqrt(252)` biçiminde risk-free excess return ile tanımlanmalı.
- Sortino: hedef getiri \(MAR\) seçilerek \(\sqrt{N^{-1}\sum \min(r_t-MAR,0)^2}\) downside deviation kullanılmalı.
- CAGR: \((V_T/V_0)^{365.25/\text{elapsed_days}}-1\).
