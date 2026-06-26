"""
CRUD operations for orders, positions, and trades tables.
Used by Stage 24 (Trade Manager) and Stage 27 (Paper Engine).
"""

import sqlite3
import logging
from datetime import date
from typing import List, Optional

from paper_trading.storage.db_manager import get_connection
from paper_trading.core.order_types import Order, Position, OrderStatus, PositionStatus

logger = logging.getLogger(__name__)


# ── Orders ────────────────────────────────────────────────────────────────────

def insert_order(order: Order) -> None:
    sql = """
        INSERT OR IGNORE INTO orders
        (order_id, signal_date, stock, direction, quantity,
         entry_price, stop_price, target_price, max_hold_days, status)
        VALUES (?,?,?,?,?,?,?,?,?,?)
    """
    with get_connection() as conn:
        conn.execute(sql, (
            order.order_id, str(order.signal_date), order.stock,
            order.direction, order.quantity, order.entry_price,
            order.stop_price, order.target_price, order.max_hold_days,
            order.status.value,
        ))


def update_order_fill(order_id: str, fill_price: float, fill_date: date) -> None:
    sql = """
        UPDATE orders
        SET status='FILLED', fill_price=?, fill_date=?
        WHERE order_id=?
    """
    with get_connection() as conn:
        conn.execute(sql, (fill_price, str(fill_date), order_id))


# ── Positions ─────────────────────────────────────────────────────────────────

def insert_position(pos: Position) -> None:
    sql = """
        INSERT OR IGNORE INTO positions
        (position_id, order_id, stock, direction, quantity,
         entry_price, entry_date, stop_price, target_price,
         max_hold_days, status)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
    """
    with get_connection() as conn:
        conn.execute(sql, (
            pos.position_id, pos.order_id, pos.stock, pos.direction,
            pos.quantity, pos.entry_price, str(pos.entry_date),
            pos.stop_price, pos.target_price, pos.max_hold_days,
            pos.status.value,
        ))


def get_open_positions() -> List[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM positions WHERE status='OPEN' ORDER BY entry_date"
        ).fetchall()


def get_closed_positions() -> List[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM positions WHERE status='CLOSED' ORDER BY exit_date DESC"
        ).fetchall()


def close_position(
    position_id: str,
    exit_price: float,
    exit_date: date,
    exit_reason: str,
    realized_pnl: float,
    days_held: int,
) -> None:
    sql = """
        UPDATE positions
        SET status='CLOSED', exit_price=?, exit_date=?,
            exit_reason=?, realized_pnl=?, days_held=?,
            updated_at=CURRENT_TIMESTAMP
        WHERE position_id=?
    """
    with get_connection() as conn:
        conn.execute(sql, (
            exit_price, str(exit_date), exit_reason,
            realized_pnl, days_held, position_id,
        ))


# ── Trades ────────────────────────────────────────────────────────────────────

def insert_trade(row: dict) -> None:
    sql = """
        INSERT OR IGNORE INTO trades
        (trade_id, position_id, stock, direction, quantity,
         entry_price, entry_date, exit_price, exit_date,
         exit_reason, realized_pnl, pnl_pct, days_held, regime)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """
    with get_connection() as conn:
        conn.execute(sql, (
            row["trade_id"], row["position_id"], row["stock"],
            row["direction"], row["quantity"], row["entry_price"],
            str(row["entry_date"]), row["exit_price"], str(row["exit_date"]),
            row["exit_reason"], row["realized_pnl"], row["pnl_pct"],
            row["days_held"], row.get("regime"),
        ))


def get_all_trades() -> List[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM trades ORDER BY exit_date DESC"
        ).fetchall()


def get_trade_stats() -> dict:
    """Aggregate win-rate / PnL stats for the dashboard."""
    with get_connection() as conn:
        row = conn.execute("""
            SELECT
                COUNT(*)                         AS total_trades,
                SUM(CASE WHEN realized_pnl > 0 THEN 1 ELSE 0 END) AS wins,
                SUM(realized_pnl)                AS total_pnl,
                AVG(realized_pnl)                AS avg_pnl,
                MAX(realized_pnl)                AS best_trade,
                MIN(realized_pnl)                AS worst_trade
            FROM trades
        """).fetchone()
    return dict(row) if row else {}
