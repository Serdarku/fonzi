"""Fonzi yapılandırma ayarları."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    """Uygulama genel ayarları."""

    evds_api_key: str | None = field(default_factory=lambda: os.getenv("EVDS_API_KEY") or None)
    cache_ttl: int = field(default_factory=lambda: int(os.getenv("FONZI_CACHE_TTL", "900")))
    offline: bool = field(default_factory=lambda: os.getenv("FONZI_OFFLINE", "0") == "1")
    host: str = field(default_factory=lambda: os.getenv("FONZI_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("FONZI_PORT", "8080")))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("FONZI_DATA_DIR", ".fonzi_data")))
    default_period: str = "1y"
    default_interval: str = "1d"
    default_capital: float = 100_000.0
    default_commission: float = 0.002
    default_risk_per_trade: float = 0.02

    # Fonzi Borsa Üstadı ağırlıkları (toplam = 1.0)
    weight_technical: float = 0.45
    weight_fundamental: float = 0.45
    weight_sentiment: float = 0.10

    def ensure_dirs(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "cache").mkdir(parents=True, exist_ok=True)
        return self.data_dir

    @property
    def cache_dir(self) -> Path:
        self.ensure_dirs()
        return self.data_dir / "cache"

    @property
    def chart_dir(self) -> Path:
        """PNG grafiklerinin yazıldığı dizin (FONZI_CHARTS ile ezilebilir)."""
        path = Path(os.getenv("FONZI_CHARTS") or str(self.data_dir / "charts")).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def portfolio_db(self) -> Path:
        self.ensure_dirs()
        return self.data_dir / "fonzi_portfolio.db"


settings = Settings()
