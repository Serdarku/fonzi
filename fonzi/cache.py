"""Dosya tabanlı basit ve hızlı TTL önbellek katmanı."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from fonzi.config import settings


class FileCache:
    """JSON tabanlı disk önbelleği."""

    def __init__(self, cache_dir: Path | None = None, default_ttl: int | None = None) -> None:
        self.cache_dir = cache_dir or settings.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.default_ttl = default_ttl if default_ttl is not None else settings.cache_ttl

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in key)[:40]
        return self.cache_dir / f"{safe}_{digest}.json"

    def get(self, key: str, ttl: int | None = None) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            max_age = self.default_ttl if ttl is None else ttl
            if time.time() - float(payload.get("ts", 0)) > max_age:
                return None
            return payload.get("data")
        except Exception:
            return None

    def set(self, key: str, value: Any) -> None:
        path = self._path(key)
        try:
            payload = {"ts": time.time(), "key": key, "data": value}
            path.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
        except Exception:
            pass

    def clear(self) -> int:
        count = 0
        for item in self.cache_dir.glob("*.json"):
            try:
                item.unlink()
                count += 1
            except Exception:
                pass
        return count


cache = FileCache()
