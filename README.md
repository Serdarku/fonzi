# FONZİ — BIST 100 Teknik & Temel Analiz ve Borsa Üstadı Terminali

**Fonzi**, Borsa İstanbul (BIST 100 / BIST 30) hisseleri, TEFAS yatırım fonları ve Türkiye makroekonomik verileri üzerinde **teknik analiz**, **temel analiz**, **içsel değerleme**, **backtest**, **hisse tarama (screener/scanner)**, **portföy takibi**, **modern web terminali** ve **salt-okunur MCP sunucusu** sunan uçtan uca çalışan bir Python projesidir.

> **Yasal Uyarı:** Fonzi tarafından üretilen tüm skorlar, göstergeler, değerleme modelleri ve yorumlar yalnızca eğitim ve bilgilendirme amaçlıdır; SPK kapsamında yatırım danışmanlığı veya yatırım tavsiyesi değildir.

---

## Referans Repo Analizi (Nelerden İlham Alındı?)

| Repo / Kaynak | Öne Çıkan Yapı | Fonzi'de Nasıl Kullanıldı? |
| --- | --- | --- |
| [`saidsurucu/borsapy`](https://github.com/saidsurucu/borsapy) | BIST hisseleri, OHLCV, mali tablolar, KAP haberleri, TEFAS, FX, kripto, TCMB/enflasyon ve indikatörleri `yfinance` benzeri API ile sunan Python kütüphanesi. | Birincil canlı veri katmanı (`fonzi/data/provider.py`) olarak entegre edildi; `yfinance` ikincil fallback, açıkça etiketlenen demo veri ise çevrimdışı fallback olarak eklendi. |
| [`saidsurucu/borsa-mcp`](https://github.com/saidsurucu/borsa-mcp) | Yapay zeka asistanları için salt-okunur (read-only) BIST/TEFAS/makro araçlarını tek çatı altında toplayan MCP sunucusu mimarisi. | `fonzi/mcp_server.py` ile `mcp.server.MCPServer` tabanlı 10 read-only Borsa Üstadı aracı eklendi (`fonzi mcp`). |
| `aslangokcen/lowe` | İnceleme sırasında genel erişime açık veya indekslenmiş bir sayfa/README bulunamadı (özel/silinmiş/yeniden adlandırılmış olabilir). | Doğrulanmamış hiçbir özellik uydurulmadı; ileride erişim sağlanırsa modüler analiz katmanına eklenecek şekilde mimari açık bırakıldı. |
| [`github.com/topics/bist100`](https://github.com/topics/bist100) ekosistemi | `bugraguclu/hisse-analizi-dashboard`, `BeFun54/BIST100-Analyst`, `YunusEdizer/bist-hi` gibi projelerde öne çıkan çoklu indikatör teyitli skorlama (0–100), FastAPI karar destek paneli ve risk/portföy yönetimi. | 0–100 **Fonzi Üstad Skoru**, Piotroski F-Score, Altman Z-Score, Buffett Kalite, Graham/Lynch değerleme, ATR işlem planı, Yarım-Kelly pozisyon büyüklüğü ve sıfır-build karanlık mod web terminali olarak birleştirildi. |

---

## Mimari

```text
fonzi/
├── fonzi/
│   ├── config.py              # Ortam ayarları, ağırlıklar ve önbellek dizini
│   ├── models.py              # Pydantic v2 rapor ve veri şemaları
│   ├── cache.py               # Disk tabanlı JSON TTL önbelleği
│   ├── data/
│   │   ├── universe.py        # BIST30, çekirdek BIST100 ve popüler TEFAS fonları
│   │   ├── sample_data.py     # Açıkça etiketlenen çevrimdışı/demo fallback verileri
│   │   └── provider.py        # borsapy -> yfinance -> demo birleşik veri sağlayıcı
│   ├── analysis/
│   │   ├── technical.py       # SMA/EMA/WMA/DEMA/TEMA, Tilson T3, SuperTrend, RSI,
│   │   │                      # MACD, Bollinger, ADX, ATR, Stochastic, OBV, VWAP, Pivot, Fib
│   │   ├── fundamental.py     # Rasyolar, Piotroski (0-9), Altman Z, Buffett, Graham, Lynch
│   │   ├── master.py          # Borsa Üstadı sentez motoru, Boğa/Ayı tezi, Kelly, yorum
│   │   ├── backtest.py        # 5 strateji backtest (Sharpe, Sortino, Max DD, PF, Alpha)
│   │   ├── screener.py        # Hazır şablonlar ve güvenli AST tabanlı scanner
│   │   └── portfolio.py       # SQLite portföy & izleme listesi yöneticisi
│   ├── charts.py              # Karanlık tema PNG grafik üretimi (mum, SMA/BB/SuperTrend, hacim, RSI, MACD)
│   ├── api/server.py          # Starlette REST API + web arayüzü
│   ├── web/index.html         # Bağımsız karanlık tema terminal UI (Canvas mum/RSI/MACD)
│   ├── mcp_server.py          # Read-only MCP sunucusu (10 araç)
│   └── cli.py                 # Typer + Rich Türkçe terminal arayüzü
├── tests/                     # Birim ve API doğrulama testleri
└── scripts/smoke_test.py      # Uçtan uca hızlı doğrulama scripti
```

---

## Kurulum

Python 3.11+ önerilir.

```bash
cd fonzi
pip install -e .
```

İsteğe bağlı olarak `.env.example` dosyasını `.env` olarak kopyalayıp `EVDS_API_KEY` ekleyebilirsiniz.

> **Windows / Türkçe karakter:** Kaynak dosyalar UTF-8'dir ve CLI/smoke test çıktıyı UTF-8'e zorlar.
> Yine de eski bir konsolda karakterler bozulursa PowerShell'de `$env:PYTHONIOENCODING="utf-8"` çalıştırabilirsiniz.

---

## Hızlı Kullanım (CLI)

```bash
# Tam kapsamlı Borsa Üstadı analizi (canlı veri + otomatik fallback)
python -m fonzi analyze THYAO

# Çevrimdışı / demo veri ile hızlı test
python -m fonzi analyze THYAO --offline

# JSON çıktı (otomasyon / LLM için)
python -m fonzi analyze GARAN --json --offline

# Birden fazla hisseyi karşılaştır
python -m fonzi compare THYAO PGSUS GARAN ASELS --offline

# Hazır şablonlarla hisse tarama
python -m fonzi screen --preset ustad_pick --index XU030 --offline
python -m fonzi screen --preset value --index XU030 --offline

# Özel koşul ile teknik/temel tarama
python -m fonzi scan "pe < 12 and roe > 15" --offline

# Yüksek çözünürlüklü PNG grafik üret (mum + SMA/Bollinger/SuperTrend + işlem planı + hacim + RSI + MACD)
python -m fonzi chart THYAO --period 1y --offline
python -m fonzi chart GARAN --period 6mo --no-plan --output C:\grafikler

# Strateji backtest simülasyonu
python -m fonzi backtest THYAO --strategy supertrend_follow --period 1y --offline

# TEFAS yatırım fonu inceleme
python -m fonzi fund AAK --offline

# Makro & piyasa özeti
python -m fonzi macro --offline

# Yerel SQLite portföy yönetimi
python -m fonzi portfolio --add THYAO --shares 50 --cost 295 --offline
python -m fonzi portfolio --offline

# Karanlık mod Web Terminali başlat (http://127.0.0.1:8080)
python -m fonzi web

# Demo modda Web Terminali başlat
python -m fonzi web --offline

# Salt-okunur MCP sunucusunu başlat (stdio)
python -m fonzi mcp
```

---

## Web Terminali Özellikleri

`python -m fonzi web` komutuyla açılan tek sayfa terminal hiçbir Node/npm build adımı gerektirmez:

- **Üstad Analizi:** Bileşik/Teknik/Temel skor kartları, Canvas mum grafiği (`SMA20`, `SMA50`, `SuperTrend`, `Bollinger`), `RSI(14)` ve `MACD` alt grafikleri, Oyun Planı (Giriş / Stop-Loss / T1-T3 / R:R / Yarım-Kelly), Boğa & Ayı senaryoları, Piotroski/Altman Z/Buffett kalite göstergeleri, Değerleme Modelleri, Fibonacci ve KAP haberleri.
- **Tarayıcı & Scanner:** 6 hazır şablon + özel koşul filtresi.
- **Backtest:** 5 strateji karşılaştırması ve sermaye eğrisi grafiği.
- **TEFAS Fonlar:** Fon getirisi, Sharpe, volatilite ve varlık dağılımı.
- **Makro & Piyasalar:** TCMB faiz, enflasyon, döviz, altın, endeks ve kripto özeti.
- **Portföy:** SQLite kalıcı pozisyon takibi ve K/Z hesaplama.
- **PNG Grafiği:** analiz kartındaki `PNG Grafiği ↗` bağlantısı veya `GET /api/chart/THYAO?period=1y` ile mum/SMA/Bollinger/SuperTrend/işlem planı/hacim/RSI/MACD içeren yüksek çözünürlüklü grafik indirilebilir (`FONZI_CHARTS` ile çıktı klasörü değiştirilebilir).

---

## MCP Entegrasyonu

Claude Desktop / Antigravity / diğer MCP istemcileri için örnek yapılandırma:

```json
{
  "mcpServers": {
    "fonzi": {
      "command": "python",
      "args": ["-m", "fonzi", "mcp"]
    }
  }
}
```

Sunulan araçlar (`chart` yalnızca yerel PNG dosyası üretir, piyasa verisi değiştirmez): `get_ustad_report`, `get_technical_analysis`, `get_fundamental_analysis`, `search_symbol`, `screen_bist`, `scan_stocks`, `backtest_strategy`, `chart` (PNG üretir ve dosya yolunu döndürür), `get_tefas_fund`, `get_macro_snapshot`, `get_stock_news`.

---

## Test ve Doğrulama

```bash
python scripts/smoke_test.py
```

`pytest` kuruluysa:

```bash
pytest -q
```
