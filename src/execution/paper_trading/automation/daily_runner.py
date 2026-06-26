"""
Stage 26 — Daily Automation Engine.

Called from  run_daily.py  at the project root.
Sequence:
  1. Initialise DB (idempotent)
  2. [Optional] Run research pipeline scripts
  3. Load today's signals via Stage 24 (TradeManager)
  4. Evaluate exits on open positions
  5. Execute exits via Stage 27 (PaperTradingEngine)
  6. Create new entry orders from BUY signals
  7. Execute entries
  8. Mark-to-market and save portfolio snapshot (Stage 25)
  9. Generate daily HTML report

PATH STRATEGY:
  All script paths in RESEARCH_PIPELINE are resolved from PROJECT_ROOT
  so they work regardless of which directory you run from.
"""

import logging
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Dict

import pandas as pd

from paper_trading.core.trade_manager   import TradeManager
from paper_trading.core.portfolio_state import PortfolioStateEngine
from paper_trading.core.paper_engine    import PaperTradingEngine
from paper_trading.storage.db_manager   import initialise_db
from paper_trading.reports.daily_report import generate_daily_report

# ── Path resolution ─────────────────────────────────────────────────────────

_THIS_FILE   = Path(__file__).resolve()
PROJECT_ROOT = _THIS_FILE.parents[4]   # .../Quantitative trading/

LOGS_DIR     = PROJECT_ROOT / "logs"
PRICES_PATH  = PROJECT_ROOT / "data" / "processed" / "prices_latest.csv"

# Research pipeline scripts (relative to PROJECT_ROOT).
# Add/remove scripts as your pipeline grows.
RESEARCH_PIPELINE = [
    PROJECT_ROOT / "src" / "data"               / "collect_data.py",
    PROJECT_ROOT / "src" / "data"               / "MergeDataset.py",
    PROJECT_ROOT / "src" / "data"               / "preprocess.py",
    PROJECT_ROOT / "src" / "feature_engineering"/ "feature_engineering.py",
    PROJECT_ROOT / "src" / "forecasting"        / "Ensemble_part1.py",
    PROJECT_ROOT / "src" / "forecasting"        / "Ensemble_part2.py",
    PROJECT_ROOT / "src" / "trading"            / "signal_generation.py",
]


# ── Logging setup ────────────────────────────────────────────────────────────

def _setup_logging() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(LOGS_DIR / "daily_runner.log"), mode="a", encoding="utf-8"),
        ],
    )


logger = logging.getLogger("daily_runner")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _run_script(script_path: Path) -> bool:
    """Run a pipeline stage script and return True on success."""
    if not script_path.exists():
        logger.warning("Script not found (skipping): %s", script_path)
        return True   # non-fatal: skip missing scripts

    logger.info("▶  Running %s", script_path.name)
    import os
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),   # always run from project root
        env=env,
        encoding="utf-8",
    )
    if result.returncode != 0:
        logger.error("✗  %s FAILED:\n%s", script_path.name, result.stderr[-3000:])
        return False
    logger.info("✓  %s completed", script_path.name)
    return True


def _run_research_pipeline() -> bool:
    """Run all upstream stages in order."""
    for script in RESEARCH_PIPELINE:
        if not _run_script(script):
            return False
    return True


def _load_price_map(today: date) -> Dict[str, float]:
    """
    Load today's closing prices.
    Checks data/raw/{stock}.csv files if prices_latest.csv is missing.
    Falls back to signal entry prices if no files are found.
    """
    price_map = {}
    
    # 1. Try to load from prices_latest.csv if it exists
    if PRICES_PATH.exists():
        try:
            df = pd.read_csv(str(PRICES_PATH), parse_dates=["date"])
            df["date"] = df["date"].dt.date
            today_df = df[df["date"] == today]
            if today_df.empty:
                latest = df["date"].max()
                today_df = df[df["date"] == latest]
            if not today_df.empty:
                return dict(zip(today_df["stock"], today_df["close"]))
        except Exception as e:
            logger.warning("Error reading %s: %s", PRICES_PATH, e)

    # 2. Fall back to loading from data/raw/{stock}.csv
    raw_dir = PROJECT_ROOT / "data" / "raw"
    if raw_dir.exists():
        stocks = ["tata_power", "ntpc", "nhpc", "sjvn", "jsw_energy", "suzlon"]
        for stock in stocks:
            csv_path = raw_dir / f"{stock}.csv"
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path, parse_dates=["Date"])
                    df["Date"] = df["Date"].dt.date
                    today_df = df[df["Date"] == today]
                    if today_df.empty:
                        latest = df["Date"].max()
                        today_df = df[df["Date"] == latest]
                    if not today_df.empty:
                        price_map[stock] = float(today_df["Close"].iloc[-1])
                except Exception as e:
                    logger.warning("Error reading %s: %s", csv_path, e)
                    
    if price_map:
        logger.info("Loaded closing prices from raw data files for %d stocks", len(price_map))
        return price_map

    logger.warning("No price files found — entries/exits will use signal prices")
    return {}


# ── Main daily run ───────────────────────────────────────────────────────────

def run_daily(today: date = None, skip_research: bool = False) -> None:
    """
    Full daily pipeline.  Called from project_root/run_daily.py.

    Args:
        today:         Override the run date (default: date.today())
        skip_research: Skip upstream research stages; run paper trading only
    """
    _setup_logging()
    today = today or date.today()

    logger.info("=" * 65)
    logger.info("DAILY RUNNER — %s", today)
    logger.info("=" * 65)

    # Step 0: Initialise SQLite schema (idempotent)
    initialise_db()

    # Steps 1–6: Research pipeline
    if not skip_research:
        logger.info("── Running research pipeline ──")
        ok = _run_research_pipeline()
        if not ok:
            logger.error("Research pipeline FAILED — aborting paper trading update")
            return
        logger.info("── Research pipeline complete ──")
    else:
        logger.info("Skipping research pipeline (--no-research flag set)")

    # Step 6: Initialise engine objects
    portfolio = PortfolioStateEngine()
    trade_mgr = TradeManager()
    paper_eng = PaperTradingEngine(portfolio)

    # Load today's prices (used for mark-to-market & exit evaluation)
    price_map = _load_price_map(today)
    logger.info("Loaded prices for %d stocks", len(price_map))

    # Step 7: Load signals (Stage 24)
    signals = trade_mgr.load_signals(today)

    # Step 8: Evaluate exits — SELL signals act as exit triggers
    logger.info("── Evaluating exits ──")
    sell_stocks  = [s.stock for s in signals if s.signal == "SELL"]
    exits        = trade_mgr.evaluate_exits(price_map, today, sell_stocks)
    closed_trades = paper_eng.execute_exits(exits, today)
    logger.info("Closed %d positions", len(closed_trades))

    # Step 9: Process new entries (BUY signals only, no duplicates)
    logger.info("── Processing new entries ──")
    portfolio_value = portfolio.get_cash()
    buy_signals     = [
        s for s in signals
        if s.signal == "BUY" and not trade_mgr.already_open(s.stock)
    ]
    orders        = trade_mgr.signals_to_orders(buy_signals, portfolio_value)
    new_positions = paper_eng.execute_entries(orders, price_map, today)
    logger.info("Opened %d new positions", len(new_positions))

    # Step 10: Mark-to-market and save snapshot (Stage 25)
    logger.info("── Saving portfolio snapshot ──")
    snapshot = portfolio.save_daily_snapshot(price_map, today)

    # Step 11: Generate daily HTML report
    logger.info("── Generating daily report ──")
    generate_daily_report(today, snapshot, closed_trades, new_positions)

    logger.info("=" * 65)
    logger.info(
        "DONE | Portfolio ₹%.0f | Open=%d | Exits=%d | Entries=%d",
        snapshot["total_value"],
        snapshot["num_open_positions"],
        len(closed_trades),
        len(new_positions),
    )
    logger.info("=" * 65)
