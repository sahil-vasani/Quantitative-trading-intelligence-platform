"""
Stage 25 — Storage foundation.
SQLite schema creation and connection management.
All tables are defined here — nowhere else.

PATH STRATEGY:
  DB_PATH is resolved relative to this file's location so the database
  is always found at  <project_root>/data/paper_trading.db  regardless
  of which directory the user runs the script from.
"""

import sqlite3
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Resolve project root = 5 levels up from this file:
# this file  → core → paper_trading → execution → src → project_root
_THIS_FILE   = Path(__file__).resolve()
PROJECT_ROOT = _THIS_FILE.parents[4]          # d:/Project/Quantitative trading
DB_PATH      = PROJECT_ROOT / "data" / "paper_trading.db"


def get_connection() -> sqlite3.Connection:
    """Return a WAL-mode SQLite connection with Row factory."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def initialise_db() -> None:
    """Create all tables if they do not exist. Idempotent — safe to call every run."""
    ddl = """
    -- Raw signals consumed from Stage 16 output
    CREATE TABLE IF NOT EXISTS signals (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        signal_date   DATE    NOT NULL,
        stock         TEXT    NOT NULL,
        signal        TEXT    NOT NULL,
        direction     TEXT    NOT NULL,
        position_pct  REAL    NOT NULL,
        entry_price   REAL    NOT NULL,
        stop_price    REAL    NOT NULL,
        target_price  REAL    NOT NULL,
        max_hold_days INTEGER NOT NULL,
        pred_ret_pct  REAL,
        prob_up       REAL,
        regime        TEXT,
        ingested_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(signal_date, stock)
    );

    -- Virtual orders generated from signals
    CREATE TABLE IF NOT EXISTS orders (
        order_id      TEXT PRIMARY KEY,
        signal_date   DATE NOT NULL,
        stock         TEXT NOT NULL,
        direction     TEXT NOT NULL,
        quantity      INTEGER NOT NULL,
        entry_price   REAL    NOT NULL,
        stop_price    REAL    NOT NULL,
        target_price  REAL    NOT NULL,
        max_hold_days INTEGER NOT NULL,
        status        TEXT    NOT NULL DEFAULT 'PENDING',
        fill_price    REAL,
        fill_date     DATE,
        created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- Open and closed positions
    CREATE TABLE IF NOT EXISTS positions (
        position_id   TEXT PRIMARY KEY,
        order_id      TEXT NOT NULL REFERENCES orders(order_id),
        stock         TEXT NOT NULL,
        direction     TEXT NOT NULL,
        quantity      INTEGER NOT NULL,
        entry_price   REAL    NOT NULL,
        entry_date    DATE    NOT NULL,
        stop_price    REAL    NOT NULL,
        target_price  REAL    NOT NULL,
        max_hold_days INTEGER NOT NULL,
        status        TEXT    NOT NULL DEFAULT 'OPEN',
        exit_price    REAL,
        exit_date     DATE,
        exit_reason   TEXT,
        realized_pnl  REAL    NOT NULL DEFAULT 0.0,
        days_held     INTEGER NOT NULL DEFAULT 0,
        updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- Closed trade records (one row per completed trade)
    CREATE TABLE IF NOT EXISTS trades (
        trade_id      TEXT PRIMARY KEY,
        position_id   TEXT NOT NULL REFERENCES positions(position_id),
        stock         TEXT NOT NULL,
        direction     TEXT NOT NULL,
        quantity      INTEGER NOT NULL,
        entry_price   REAL    NOT NULL,
        entry_date    DATE    NOT NULL,
        exit_price    REAL    NOT NULL,
        exit_date     DATE    NOT NULL,
        exit_reason   TEXT    NOT NULL,
        realized_pnl  REAL    NOT NULL,
        pnl_pct       REAL    NOT NULL,
        days_held     INTEGER NOT NULL,
        regime        TEXT,
        closed_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- Daily portfolio snapshots (equity curve source)
    CREATE TABLE IF NOT EXISTS portfolio_snapshots (
        snapshot_date        DATE PRIMARY KEY,
        cash                 REAL NOT NULL,
        open_positions_value REAL NOT NULL,
        total_value          REAL NOT NULL,
        realized_pnl         REAL NOT NULL,
        unrealized_pnl       REAL NOT NULL,
        total_pnl            REAL NOT NULL,
        num_open_positions   INTEGER NOT NULL,
        gross_exposure       REAL NOT NULL,
        net_exposure         REAL NOT NULL,
        created_at           TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- Daily PnL breakdown per stock
    CREATE TABLE IF NOT EXISTS daily_pnl (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        pnl_date       DATE NOT NULL,
        stock          TEXT NOT NULL,
        position_id    TEXT,
        unrealized_pnl REAL NOT NULL DEFAULT 0.0,
        realized_pnl   REAL NOT NULL DEFAULT 0.0,
        daily_return   REAL NOT NULL DEFAULT 0.0,
        current_price  REAL,
        UNIQUE(pnl_date, stock)
    );

    CREATE INDEX IF NOT EXISTS idx_positions_status  ON positions(status);
    CREATE INDEX IF NOT EXISTS idx_positions_stock   ON positions(stock);
    CREATE INDEX IF NOT EXISTS idx_trades_exit_date  ON trades(exit_date);
    CREATE INDEX IF NOT EXISTS idx_daily_pnl_date    ON daily_pnl(pnl_date);
    CREATE INDEX IF NOT EXISTS idx_signals_date      ON signals(signal_date);
    """

    with get_connection() as conn:
        conn.executescript(ddl)

    logger.info("SQLite DB initialised at %s", DB_PATH)
