"""Fonzi SQLite Portföy ve Takip Listesi Yöneticisi."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from fonzi.config import settings
from fonzi.data.provider import MarketDataProvider
from fonzi.data.universe import normalize_symbol


class PortfolioStore:
    """Yerel SQLite portföy ve izleme listesi deposu."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.portfolio_db
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS positions (
                    symbol TEXT PRIMARY KEY,
                    shares REAL NOT NULL,
                    avg_cost REAL NOT NULL,
                    notes TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS watchlist (
                    symbol TEXT PRIMARY KEY,
                    added_at TEXT NOT NULL
                )
                """
            )

    def add_position(self, symbol: str, shares: float, avg_cost: float, notes: str = "") -> dict[str, Any]:
        sym = normalize_symbol(symbol)
        if shares <= 0 or avg_cost <= 0:
            raise ValueError("Adet ve ortalama maliyet sıfırdan büyük olmalıdır.")
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            row = conn.execute("SELECT shares, avg_cost FROM positions WHERE symbol = ?", (sym,)).fetchone()
            if row:
                old_shares, old_cost = float(row["shares"]), float(row["avg_cost"])
                new_shares = old_shares + shares
                new_cost = ((old_shares * old_cost) + (shares * avg_cost)) / new_shares
                conn.execute(
                    "UPDATE positions SET shares=?, avg_cost=?, notes=?, updated_at=? WHERE symbol=?",
                    (new_shares, round(new_cost, 4), notes, now, sym),
                )
                return {"symbol": sym, "shares": new_shares, "avg_cost": round(new_cost, 2)}
            conn.execute(
                "INSERT INTO positions(symbol, shares, avg_cost, notes, updated_at) VALUES(?,?,?,?,?)",
                (sym, shares, avg_cost, notes, now),
            )
        return {"symbol": sym, "shares": shares, "avg_cost": round(avg_cost, 2)}

    def remove_position(self, symbol: str) -> bool:
        sym = normalize_symbol(symbol)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM positions WHERE symbol = ?", (sym,))
            return cur.rowcount > 0

    def add_watch(self, symbol: str) -> str:
        sym = normalize_symbol(symbol)
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO watchlist(symbol, added_at) VALUES(?,?)",
                (sym, now),
            )
        return sym

    def get_watchlist(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT symbol, added_at FROM watchlist ORDER BY added_at DESC").fetchall()
            return [dict(r) for r in rows]

    def summary(self, offline: bool | None = None) -> dict[str, Any]:
        prov = MarketDataProvider(offline=offline)
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM positions ORDER BY symbol").fetchall()

        items: list[dict[str, Any]] = []
        total_cost = 0.0
        total_value = 0.0
        any_demo = False

        for r in rows:
            sym = r["symbol"]
            shares = float(r["shares"])
            avg_cost = float(r["avg_cost"])
            hist, src = prov.get_history(sym, period="1mo")
            price = float(hist["Close"].iloc[-1]) if not hist.empty else avg_cost
            if src == "demo":
                any_demo = True
            cost = shares * avg_cost
            value = shares * price
            pnl = value - cost
            pnl_pct = ((value - cost) / cost * 100.0) if cost > 0 else 0.0
            total_cost += cost
            total_value += value
            items.append(
                {
                    "symbol": sym,
                    "shares": shares,
                    "avg_cost": round(avg_cost, 2),
                    "price": round(price, 2),
                    "cost": round(cost, 2),
                    "value": round(value, 2),
                    "pnl": round(pnl, 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "weight_pct": 0.0,
                    "notes": r["notes"],
                    "is_demo": src == "demo",
                }
            )

        for item in items:
            item["weight_pct"] = round((item["value"] / total_value) * 100.0, 1) if total_value > 0 else 0.0

        total_pnl = total_value - total_cost
        total_pnl_pct = ((total_pnl / total_cost) * 100.0) if total_cost > 0 else 0.0

        return {
            "positions": items,
            "total_cost": round(total_cost, 2),
            "total_value": round(total_value, 2),
            "total_pnl": round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl_pct, 2),
            "is_demo": any_demo,
        }
