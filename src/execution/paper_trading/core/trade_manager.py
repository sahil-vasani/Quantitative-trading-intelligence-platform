"""
Stage 24 — Trade Management Engine.

Responsibilities:
  - Read combined_signals.csv (project_root/data/signals/)
  - Convert signals → Orders
  - Manage position lifecycle (entry, SL, TP, time exit, signal exit)
  - Persist signals to SQLite DB
  - Return exit list to Stage 27

PATH STRATEGY:
  SIGNALS_PATH is resolved relative to this file so it works regardless of cwd.
"""

import logging
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import List, Dict, Tuple

import pandas as pd

from paper_trading.core.order_types import (
    Signal, Order, Position, OrderStatus, PositionStatus, ExitReason
)
from paper_trading.storage import trade_ledger
from paper_trading.storage.db_manager import get_connection

logger = logging.getLogger(__name__)

# Resolve signals path from project root
_THIS_FILE    = Path(__file__).resolve()
PROJECT_ROOT  = _THIS_FILE.parents[4]
SIGNALS_PATH  = PROJECT_ROOT / "data" / "signals" / "combined_signals.csv"


class TradeManager:
    """Stage 24 — converts CSV signals to orders and evaluates exit conditions."""

    # ── Signal ingestion ──────────────────────────────────────────────────

    def load_signals(self, signal_date: date = None) -> List[Signal]:
        """Read combined_signals.csv and filter to signal_date (default: today)."""
        signal_date = signal_date or date.today()

        if not SIGNALS_PATH.exists():
            logger.warning("Signals file not found: %s", SIGNALS_PATH)
            return []

        df = pd.read_csv(SIGNALS_PATH, parse_dates=["date"])
        df["date"] = df["date"].dt.date

        # Use the latest available date if today's data is not yet present
        available_dates = sorted(df["date"].unique())
        if signal_date not in available_dates and available_dates:
            fallback = available_dates[-1]
            logger.warning(
                "No signals for %s — falling back to latest available date: %s",
                signal_date, fallback
            )
            signal_date = fallback

        df = df[df["date"] == signal_date]

        signals = []
        for _, row in df.iterrows():
            try:
                s = Signal(
                    date          = row["date"],
                    stock         = str(row["stock"]),
                    signal        = str(row["signal"]),
                    direction     = str(row["direction"]),
                    position_pct  = float(row.get("position_pct", 0.05)),
                    entry_price   = float(row["entry_price"]),
                    stop_price    = float(row["stop_price"]),
                    target_price  = float(row["target_price"]),
                    max_hold_days = int(row.get("max_hold_days", 10)),
                    pred_ret_pct  = float(row.get("pred_ret_pct", 0.0)),
                    prob_up       = float(row.get("prob_up", 0.5)),
                    regime        = str(row.get("regime", "UNKNOWN")),
                )
                signals.append(s)
            except Exception as e:
                logger.error("Bad signal row for %s: %s", row.get("stock"), e)

        self._persist_signals(signals)
        logger.info("[Stage24] Loaded %d signals for %s", len(signals), signal_date)
        return signals

    def _persist_signals(self, signals: List[Signal]) -> None:
        sql = """
            INSERT OR IGNORE INTO signals
            (signal_date, stock, signal, direction, position_pct,
             entry_price, stop_price, target_price, max_hold_days,
             pred_ret_pct, prob_up, regime)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
        """
        rows = [(
            str(s.date), s.stock, s.signal, s.direction, s.position_pct,
            s.entry_price, s.stop_price, s.target_price, s.max_hold_days,
            s.pred_ret_pct, s.prob_up, s.regime,
        ) for s in signals]
        with get_connection() as conn:
            conn.executemany(sql, rows)

    # ── Order creation ────────────────────────────────────────────────────

    def signals_to_orders(
        self,
        signals: List[Signal],
        portfolio_value: float,
    ) -> List[Order]:
        """
        Convert actionable BUY signals into virtual orders.
        Position sizing: signal.position_pct × portfolio_value / entry_price
        """
        orders = []
        for s in signals:
            if s.signal not in ("BUY", "SELL"):
                continue

            pct = s.position_pct
            if pct > 1.0:
                pct = pct / 100.0

            quantity = max(1, int(
                (pct * portfolio_value) / s.entry_price
            ))

            order = Order(
                order_id      = f"ORD-{s.stock}-{s.date}-{uuid.uuid4().hex[:6].upper()}",
                signal_date   = s.date,
                stock         = s.stock,
                direction     = s.direction,
                quantity      = quantity,
                entry_price   = s.entry_price,
                stop_price    = s.stop_price,
                target_price  = s.target_price,
                max_hold_days = s.max_hold_days,
            )
            trade_ledger.insert_order(order)
            orders.append(order)

        logger.info(
            "[Stage24] Created %d orders from %d signals",
            len(orders), len(signals),
        )
        return orders

    # ── Exit evaluation ───────────────────────────────────────────────────

    def evaluate_exits(
        self,
        price_map: Dict[str, float],
        today: date = None,
        exit_signal_stocks: List[str] = None,
    ) -> List[Tuple[str, float, ExitReason]]:
        """
        Check all open positions for exit conditions.
        Priority order: Stop Loss > Take Profit > Signal Exit > Time Exit

        Returns list of (position_id, exit_price, ExitReason).
        """
        today              = today or date.today()
        exit_signal_stocks = exit_signal_stocks or []
        open_rows          = trade_ledger.get_open_positions()
        exits              = []

        for row in open_rows:
            stock = row["stock"]
            price = price_map.get(stock)
            if price is None:
                logger.debug("No live price for %s — using entry price for exit check", stock)
                price = row["entry_price"]

            direction  = row["direction"]
            stop       = row["stop_price"]
            target     = row["target_price"]
            entry_date = datetime.strptime(str(row["entry_date"]), "%Y-%m-%d").date()
            days_held  = (today - entry_date).days
            max_hold   = row["max_hold_days"]
            pos_id     = row["position_id"]
            reason     = None

            # 1. Stop Loss
            if direction == "BUY" and price <= stop:
                reason = ExitReason.STOP_LOSS
            elif direction == "SELL" and price >= stop:
                reason = ExitReason.STOP_LOSS

            # 2. Take Profit
            if reason is None:
                if direction == "BUY" and price >= target:
                    reason = ExitReason.TAKE_PROFIT
                elif direction == "SELL" and price <= target:
                    reason = ExitReason.TAKE_PROFIT

            # 3. Signal Exit (fresh SELL signal for this stock)
            if reason is None and stock in exit_signal_stocks:
                reason = ExitReason.SIGNAL_EXIT

            # 4. Time Exit
            if reason is None and days_held >= max_hold:
                reason = ExitReason.TIME_EXIT

            if reason:
                exits.append((pos_id, price, reason))
                logger.info(
                    "[Stage24] EXIT %s | %s | price=%.2f | reason=%s | days=%d",
                    stock, pos_id, price, reason.value, days_held,
                )

        return exits

    # ── Duplicate guard ───────────────────────────────────────────────────

    def already_open(self, stock: str) -> bool:
        """Prevent duplicate positions in the same stock."""
        rows = trade_ledger.get_open_positions()
        return any(r["stock"] == stock for r in rows)
