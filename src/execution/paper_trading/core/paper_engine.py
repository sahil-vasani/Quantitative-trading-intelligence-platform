"""
Stage 27 — Paper Trading Engine.

Orchestrates:
  - Virtual order execution (entry fills with slippage + commission)
  - Exit processing with PnL calculation
  - Ledger updates via Stage 25 cash accounting
  - Trade record creation
"""

import logging
import uuid
from datetime import date, datetime
from typing import Dict, List, Tuple

from paper_trading.core.order_types import (
    Order, Position, PositionStatus, OrderStatus, ExitReason
)
from paper_trading.core.portfolio_state import PortfolioStateEngine
from paper_trading.storage import trade_ledger

logger = logging.getLogger(__name__)

COMMISSION_RATE = 0.0003   # 0.03% per side (NSE brokerage approximate)
SLIPPAGE_RATE   = 0.0005   # 0.05% slippage on fills


class PaperTradingEngine:
    """Stage 27 — virtual order execution and PnL accounting."""

    def __init__(self, portfolio: PortfolioStateEngine):
        self.portfolio = portfolio

    # ── Entry ──────────────────────────────────────────────────────────────

    def execute_entries(
        self,
        orders: List[Order],
        price_map: Dict[str, float],
        today: date = None,
    ) -> List[Position]:
        """
        Virtually fill pending orders.
        - Applies slippage on fill price
        - Deducts cash + commission
        - Creates position records in DB
        """
        today     = today or date.today()
        positions = []

        for order in orders:
            stock  = order.stock
            price  = price_map.get(stock, order.entry_price)
            fill_p = price * (1 + SLIPPAGE_RATE)   # buy slightly higher
            cost   = fill_p * order.quantity
            commission = cost * COMMISSION_RATE

            try:
                self.portfolio.debit_cash(cost + commission, description=f"BUY {stock}")
            except ValueError as e:
                logger.warning("[Stage27] Skipping %s — %s", stock, e)
                continue

            trade_ledger.update_order_fill(order.order_id, fill_p, today)

            pos = Position(
                position_id   = f"POS-{stock}-{today}-{uuid.uuid4().hex[:6].upper()}",
                order_id      = order.order_id,
                stock         = stock,
                direction     = order.direction,
                quantity      = order.quantity,
                entry_price   = fill_p,
                entry_date    = today,
                stop_price    = order.stop_price,
                target_price  = order.target_price,
                max_hold_days = order.max_hold_days,
            )
            trade_ledger.insert_position(pos)
            positions.append(pos)

            logger.info(
                "[Stage27] ENTRY %s | qty=%d | fill=%.2f | cost=₹%.0f",
                stock, order.quantity, fill_p, cost + commission,
            )

        return positions

    # ── Exit ───────────────────────────────────────────────────────────────

    def execute_exits(
        self,
        exits: List[Tuple[str, float, ExitReason]],
        today: date = None,
    ) -> List[dict]:
        """
        Process exit list from TradeManager.evaluate_exits().

        Args:
            exits: List of (position_id, exit_price, ExitReason)

        Returns:
            List of closed trade dicts for the daily report.
        """
        today  = today or date.today()
        closed = []

        for position_id, exit_price, exit_reason in exits:
            open_rows = trade_ledger.get_open_positions()
            row = next((r for r in open_rows if r["position_id"] == position_id), None)
            if row is None:
                logger.warning("[Stage27] Position %s not found in open list", position_id)
                continue

            exit_p     = exit_price * (1 - SLIPPAGE_RATE)   # sell slightly lower
            proceeds   = exit_p * row["quantity"]
            commission = proceeds * COMMISSION_RATE
            sign       = 1 if row["direction"] == "BUY" else -1
            entry_date = datetime.strptime(str(row["entry_date"]), "%Y-%m-%d").date()
            days_held  = (today - entry_date).days

            cost         = row["entry_price"] * row["quantity"]
            realized_pnl = sign * (proceeds - cost) - commission * 2
            pnl_pct      = realized_pnl / cost if cost else 0.0

            trade_ledger.close_position(
                position_id, exit_p, today,
                exit_reason.value, realized_pnl, days_held,
            )

            self.portfolio.credit_cash(
                proceeds - commission,
                realized_pnl,
                description=f"SELL {row['stock']}",
            )

            trade_id  = f"TRD-{row['stock']}-{today}-{uuid.uuid4().hex[:6].upper()}"
            trade_row = {
                "trade_id":     trade_id,
                "position_id":  position_id,
                "stock":        row["stock"],
                "direction":    row["direction"],
                "quantity":     row["quantity"],
                "entry_price":  row["entry_price"],
                "entry_date":   entry_date,
                "exit_price":   exit_p,
                "exit_date":    today,
                "exit_reason":  exit_reason.value,
                "realized_pnl": realized_pnl,
                "pnl_pct":      pnl_pct,
                "days_held":    days_held,
            }
            trade_ledger.insert_trade(trade_row)
            closed.append(trade_row)

            logger.info(
                "[Stage27] EXIT %s | qty=%d | exit=%.2f | PnL=₹%.0f (%.2f%%) | %s",
                row["stock"], row["quantity"], exit_p,
                realized_pnl, pnl_pct * 100, exit_reason.value,
            )

        return closed
