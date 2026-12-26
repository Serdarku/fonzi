# FONZİ 2.0 – Başlangıç Paketi

Bu paket, `Serdarku/fonzi` deposunun mevcut `main` dalında bulunan dört analiz dosyasının
incelemesine ve FONZİ 2.0 için önerilen ayrıştırılmış mimariye dayanır.

## Önemli kapsam notu
Bu bir **geçiş/başlangıç paketi**dir; mevcut FONZİ 1.0 deposunun birebir klonu veya
çalışır tam ürün değildir. Mevcut uygulama dosyaları değiştirilmemiştir. Yeni motor
örnekleri `fonzi2/` altında bağımsız tutulmuştur. Mevcut API, modeller ve web arayüzüyle
entegrasyon ayrı bir adaptör/geçiş aşamasıdır.

## İçerik
- `AUDIT/LINE_BY_LINE_REVIEW_TR.md`: dört dosyanın satır aralıklarına dayalı teknik denetimi.
- `ARCHITECTURE/FONZI_2_ARCHITECTURE_TR.md`: hedef mimari ve veri akışı.
- `fonzi2/technical/indicators.py`: RSI/ATR/ADX ve OHLCV doğrulama referansları.
- `fonzi2/fundamental/normalization.py`: kaynak birimi açıkça belirtilen finansal oran normalizasyonu.
- `fonzi2/scoring/ensemble.py`: veri güveni ve ağırlık normalizasyonu olan kompozit skor.
- `fonzi2/backtesting/engine.py`: sonraki açılışta işlem, komisyon/kayma ve dönem sonu pozisyon kapatma içeren referans backtest.
- `tests/`: bağımsız matematik ve hata senaryosu testleri.

## Kurulum
Python 3.11+ önerilir.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -e ".[dev]"
pytest -q
```

## Mevcut FONZİ'ye entegrasyon
1. Bu paketi ayrı bir dal/klasörde inceleyin.
2. `fonzi2` motorlarını mevcut `fonzi/models.py` Pydantic modellerine adaptörlerle bağlayın.
3. Eski ve yeni motoru aynı tarihsel veri üzerinde paralel çalıştırın.
4. Sinyal ve performans farklarını raporlayın.
5. Ancak doğrulama sonrasında eski motorun yerini alın.

**GitHub'a hiçbir değişiklik yapılmamıştır; commit veya push yoktur.**
