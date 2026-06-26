"""
CRUD for portfolio_snapshots and daily_pnl tables.
Used by Stage 25 (Portfolio State Engine) and Stage 28 (Dashboard).
"""

import logging
from datetime import date
from typing import List, Optional
import sqlite3

from paper_trading.storage.db_manager import get_connection

logger = logging.getLogger(__name__)


def upsert_snapshot(snap: dict) -> None:
    sql = """
        INSERT INTO portfolio_snapshots
        (snapshot_date, cash, open_positions_value, total_value,
         realized_pnl, unrealized_pnl, total_pnl,
         num_open_positions, gross_exposure, net_exposure)
        VALUES (?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(snapshot_date) DO UPDATE SET
            cash=excluded.cash,
            open_positions_value=excluded.open_positions_value,
            total_value=excluded.total_value,
            realized_pnl=excluded.realized_pnl,
            unrealized_pnl=excluded.unrealized_pnl,
            total_pnl=excluded.total_pnl,
            num_open_positions=excluded.num_open_positions,
            gross_exposure=excluded.gross_exposure,
            net_exposure=excluded.net_exposure,
            created_at=CURRENT_TIMESTAMP
    """
    with get_connection() as conn:
        conn.execute(sql, (
            str(snap["snapshot_date"]), snap["cash"],
            snap["open_positions_value"], snap["total_value"],
            snap["realized_pnl"], snap["unrealized_pnl"], snap["total_pnl"],
            snap["num_open_positions"], snap["gross_exposure"], snap["net_exposure"],
        ))


def get_latest_snapshot() -> Optional[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM portfolio_snapshots ORDER BY snapshot_date DESC LIMIT 1"
        ).fetchone()


def get_equity_curve() -> List[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            "SELECT snapshot_date, total_value, cash, realized_pnl, unrealized_pnl "
            "FROM portfolio_snapshots ORDER BY snapshot_date"
        ).fetchall()


def upsert_daily_pnl(rows: List[dict]) -> None:
    sql = """
        INSERT INTO daily_pnl
        (pnl_date, stock, position_id, unrealized_pnl, realized_pnl, daily_return, current_price)
        VALUES (?,?,?,?,?,?,?)
        ON CONFLICT(pnl_date, stock) DO UPDATE SET
            unrealized_pnl=excluded.unrealized_pnl,
            realized_pnl=excluded.realized_pnl,
            daily_return=excluded.daily_return,
            current_price=excluded.current_price
    """
    with get_connection() as conn:
        conn.executemany(sql, [
            (str(r["pnl_date"]), r["stock"], r.get("position_id"),
             r["unrealized_pnl"], r["realized_pnl"],
             r["daily_return"], r.get("current_price"))
            for r in rows
        ])


def get_daily_pnl_summary() -> List[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute("""
            SELECT pnl_date,
                   SUM(unrealized_pnl) AS total_unrealized,
                   SUM(realized_pnl)   AS total_realized,
                   SUM(unrealized_pnl + realized_pnl) AS total_pnl
            FROM daily_pnl
            GROUP BY pnl_date
            ORDER BY pnl_date
        """).fetchall()
