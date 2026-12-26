"""BIST 30 / BIST 100 sembol evreni ve sektör bilgileri."""

from __future__ import annotations

BIST30_SYMBOLS: list[str] = [
    "AKBNK", "ALARK", "ARCLK", "ASELS", "ASTOR", "BIMAS", "EKGYO", "ENKAI",
    "EREGL", "FROTO", "GARAN", "GUBRF", "HEKTS", "ISCTR", "KCHOL", "KONTR",
    "KOZAL", "KRDMD", "MGROS", "ODAS", "OYAKC", "PETKM", "PGSUS", "SAHOL",
    "SASA", "SISE", "TCELL", "THYAO", "TOASO", "TUPRS", "YKBNK",
]

# Çekirdek BIST 100 temsili liste (canlı modda borsapy.Index('XU100').component_symbols kullanılır)
BIST100_CORE: dict[str, dict[str, str]] = {
    "THYAO": {"name": "Türk Hava Yolları", "sector": "Ulaştırma"},
    "PGSUS": {"name": "Pegasus Hava Taşımacılığı", "sector": "Ulaştırma"},
    "TAVHL": {"name": "TAV Havalimanları", "sector": "Ulaştırma"},
    "GARAN": {"name": "Garanti BBVA", "sector": "Bankacılık"},
    "AKBNK": {"name": "Akbank", "sector": "Bankacılık"},
    "ISCTR": {"name": "İş Bankası (C)", "sector": "Bankacılık"},
    "YKBNK": {"name": "Yapı Kredi Bankası", "sector": "Bankacılık"},
    "VAKBN": {"name": "VakıfBank", "sector": "Bankacılık"},
    "HALKB": {"name": "Halkbank", "sector": "Bankacılık"},
    "ASELS": {"name": "Aselsan", "sector": "Savunma & Teknoloji"},
    "BIMAS": {"name": "BİM Mağazalar", "sector": "Perakende"},
    "MGROS": {"name": "Migros Ticaret", "sector": "Perakende"},
    "SOKM": {"name": "Şok Marketler", "sector": "Perakende"},
    "KCHOL": {"name": "Koç Holding", "sector": "Holding"},
    "SAHOL": {"name": "Sabancı Holding", "sector": "Holding"},
    "ALARK": {"name": "Alarko Holding", "sector": "Holding"},
    "SISE": {"name": "Şişecam", "sector": "Cam & Sanayi"},
    "EREGL": {"name": "Erdemir", "sector": "Demir-Çelik"},
    "KRDMD": {"name": "Kardemir (D)", "sector": "Demir-Çelik"},
    "TUPRS": {"name": "Tüpraş", "sector": "Enerji & Petrokimya"},
    "PETKM": {"name": "Petkim", "sector": "Enerji & Petrokimya"},
    "ASTOR": {"name": "Astor Enerji", "sector": "Enerji Ekipmanları"},
    "ENKAI": {"name": "Enka İnşaat", "sector": "İnşaat & Enerji"},
    "EKGYO": {"name": "Emlak Konut GYO", "sector": "GYO"},
    "FROTO": {"name": "Ford Otosan", "sector": "Otomotiv"},
    "TOASO": {"name": "Tofaş Oto. Fab.", "sector": "Otomotiv"},
    "DOAS": {"name": "Doğuş Otomotiv", "sector": "Otomotiv"},
    "TTRAK": {"name": "Türk Traktör", "sector": "Otomotiv"},
    "ARCLK": {"name": "Arçelik", "sector": "Dayanıklı Tüketim"},
    "VESTL": {"name": "Vestel", "sector": "Dayanıklı Tüketim"},
    "TCELL": {"name": "Turkcell", "sector": "Telekomünikasyon"},
    "TTKOM": {"name": "Türk Telekom", "sector": "Telekomünikasyon"},
    "HEKTS": {"name": "Hektaş", "sector": "Tarım & Kimya"},
    "SASA": {"name": "Sasa Polyester", "sector": "Kimya & Polyester"},
    "GUBRF": {"name": "Gübre Fabrikaları", "sector": "Tarım & Kimya"},
    "KOZAL": {"name": "Koza Altın", "sector": "Madencilik"},
    "OYAKC": {"name": "Oyak Çimento", "sector": "Çimento"},
    "CIMSA": {"name": "Çimsa", "sector": "Çimento"},
    "CCOLA": {"name": "Coca-Cola İçecek", "sector": "Gıda & İçecek"},
    "AEFES": {"name": "Anadolu Efes", "sector": "Gıda & İçecek"},
    "ULKER": {"name": "Ülker Bisküvi", "sector": "Gıda & İçecek"},
    "KONTR": {"name": "Kontrolmatik", "sector": "Teknoloji & Enerji"},
    "MIATK": {"name": "MIA Teknoloji", "sector": "Yazılım & Teknoloji"},
    "ODAS": {"name": "Odaş Elektrik", "sector": "Enerji"},
    "AKSEN": {"name": "Aksa Enerji", "sector": "Enerji"},
    "ENERY": {"name": "Enerya Enerji", "sector": "Enerji"},
    "AGHOL": {"name": "AG Anadolu Grubu", "sector": "Holding"},
    "BRSAN": {"name": "Borusan Boru", "sector": "Sanayi"},
    "OTKAR": {"name": "Otokar", "sector": "Savunma & Otomotiv"},
    "MPARK": {"name": "MLP Sağlık", "sector": "Sağlık"},
}

POPULAR_FUNDS: dict[str, str] = {
    "AAK": "Ata Portföy Çoklu Varlık Değişken Fon",
    "MAC": "Marmara Capital Hisse Senedi Fonu",
    "NNF": "Hedef Portföy Birinci Hisse Senedi Fonu",
    "TI2": "İş Portföy BIST 30 Endeks Fonu",
    "YAS": "Yapı Kredi Portföy Koç Holding İştirak Fonu",
    "AFT": "Ak Portföy Yeni Teknolojiler Yabancı Hisse Fonu",
    "TCD": "Tacirler Portföy Değişken Fon",
    "IDH": "İş Portföy BIST 100 Dışı Şirketler Hisse Fonu",
}


def normalize_symbol(symbol: str) -> str:
    """BIST sembolünü normalize eder (THYAO.IS -> THYAO)."""
    cleaned = symbol.strip().upper()
    if cleaned.endswith(".IS"):
        cleaned = cleaned[:-3]
    return cleaned


def get_symbol_meta(symbol: str) -> dict[str, str]:
    sym = normalize_symbol(symbol)
    return BIST100_CORE.get(sym, {"name": sym, "sector": "Diğer"})
