# FONZİ 2.0 – Hedef mimari

## Mimari ilkeleri
1. **Pure domain engines:** Teknik, temel, risk ve skor motorları veri sağlayıcısına veya web katmanına doğrudan bağlanmaz.
2. **Explicit data provenance:** Her fiyat/rasyo kaydı `source`, `observed_at`, `period_end`, `currency`, `unit`, `is_adjusted`, `is_demo`, `quality_flags` taşır.
3. **No silent fallback:** Canlı kaynak başarısızsa demo veri sessizce canlı gibi kullanılmaz. Sonuç `DEMO`, `STALE`, `PARTIAL` veya `LIVE` olarak işaretlenir.
4. **Point-in-time correctness:** Backtest yalnızca işlem tarihinde bilinen veriyi kullanır. Finansal tablolar yayınlanma tarihinden önce kullanılmaz.
5. **Explainability:** Her puanın hangi metriğe, hangi eşik ve ağırlıkla dayandığı raporlanır.
6. **Reproducibility:** Analiz sonucu `engine_version`, `config_hash`, `data_snapshot_id` ile tekrar üretilebilir.

## Katmanlar

```text
Web Terminal / CLI / REST API / MCP
                 |
          Application Services
                 |
       Analysis Orchestrator
       /        |        \
 Technical  Fundamental  Risk/Regime
 Engine       Engine       Engine
       \        |        /
          Scoring Engine
                 |
       Domain Models / Contracts
                 |
      Data Repository Interfaces
                 |
  Borsa İstanbul / TEFAS / KAP / EVDS
                 |
     Normalization + Validation
                 |
       PostgreSQL + Cache + Files
```

## Önerilen paket ağacı

```text
fonzi2/
  domain/
    market.py
    financials.py
    provenance.py
    reports.py
  data/
    contracts.py
    providers/
      borsapy.py
      yfinance.py
      tefas.py
      kap.py
      evds.py
    normalization/
    validation/
    repositories/
  engines/
    technical/
    fundamental/
    valuation/
    risk/
    regime/
    sentiment/
    scoring/
  backtesting/
    data.py
    execution.py
    costs.py
    engine.py
    metrics.py
    walk_forward.py
  application/
    analyze.py
    screen.py
    portfolio.py
  interfaces/
    api/
    cli/
    mcp/
  tests/
    unit/
    integration/
    regression/
    property/
```

## Master analiz motorunun yeni görevi
`master.py` hesaplama yapmamalı; orkestrasyon yapmalıdır:

1. Sembolü doğrula.
2. Veri snapshot'ını iste.
3. Snapshot kalite/freshness kontrolü yap.
4. Teknik, temel, risk, rejim ve duygu motorlarını bağımsız çağır.
5. Eksik motorları `None + reason` ile temsil et; sıfır puan veya nötr puan uydurma.
6. Skoru yalnızca mevcut ve güvenilir bileşenler üzerinden normalize et.
7. Kanıt/uyarı/versiyon bilgileriyle rapor oluştur.

## Önerilen kompozit skor
İlk kalibrasyon için örnek ağırlıklar; yatırım performansı kanıtı değildir:

| Bileşen | Ağırlık |
|---|---:|
| Teknik | 25% |
| Temel | 25% |
| Piyasa rejimi | 15% |
| Risk/kalite | 20% |
| Duygu/analist | 5% |
| Veri güveni | ayrı çarpan/etiket |

Duygu verisi yoksa kalan ağırlıklar normalize edilir. Veri güveni doğrudan al/sat sinyali değildir; sonucun güven seviyesini ve gösterim biçimini etkiler.

## Veri sözleşmesi
Her piyasa barı:
- `symbol`, `timestamp`, `open`, `high`, `low`, `close`, `volume`
- `currency`, `interval`, `adjustment`
- `source`, `observed_at`, `is_final`, `quality_flags`

Her finansal dönem:
- `period_start`, `period_end`, `published_at`
- `statement_type`, `metric`, `value`, `currency`, `unit`
- `source`, `restatement_id`

## Backtest protokolü
- Sinyal bar kapanışında hesaplanır.
- İşlem varsayılan olarak bir sonraki barın açılışında gerçekleşir.
- Komisyon + kayma + vergi/diğer masraflar ayrı parametrelerdir.
- Açık pozisyon dönem sonunda kapatılır veya ayrı açık pozisyon olarak raporlanır.
- Split/temettü/bedelli/bedelsiz işlemleri düzeltilir.
- Benchmark aynı tarih aralığında ve aynı masraf varsayımlarıyla hesaplanır.
- Walk-forward ve out-of-sample sonuçları zorunludur.
- Parametre optimizasyonu ile raporlanan test dönemi birbirinden ayrılır.

## Geçiş planı
1. Bu paketteki testleri çalıştır.
2. FONZİ 1.0 ve 2.0 indikatörlerini ortak OHLCV fixture'ında karşılaştır.
3. Fundamental oranlarını birim ve yayın tarihiyle normalize et.
4. Backtest'i next-open execution ve kurumsal aksiyonlarla doğrula.
5. Shadow mode: iki motoru paralel çalıştır; farkları logla.
6. Sonra API/MCP/web adaptörlerini bağla.
