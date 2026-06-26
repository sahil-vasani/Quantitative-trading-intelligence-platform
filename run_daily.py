"""
run_daily.py — Single-command entry point for the full daily pipeline.

USAGE:
    python run_daily.py                        # run everything (research + paper trading)
    python run_daily.py --no-research          # paper trading only (skips stages 1-16)
    python run_daily.py --date 2024-06-14      # override the run date

HOW IT WORKS:
    This file sits at the project root.
    It adds  src/execution/  to sys.path so that 'paper_trading' package is importable,
    then delegates to paper_trading.automation.daily_runner.run_daily().

WINDOWS TASK SCHEDULER (after you are satisfied with manual runs):
    Action: python  C:\\...\\Quantitative trading\\run_daily.py
    Start in: C:\\...\\Quantitative trading
    Trigger: Daily at 15:45 IST (after NSE close)
"""

import sys
import argparse
from pathlib import Path
from datetime import date, datetime

# Force UTF-8 encoding for standard output and error streams on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# ── Make 'paper_trading' package importable ───────────────────────────────────
# Adds  <project_root>/src/execution  to the Python path so that
# 'from paper_trading.xxx import ...' works from anywhere.
_ROOT = Path(__file__).resolve().parent
_EXEC = _ROOT / "src" / "execution"
if str(_EXEC) not in sys.path:
    sys.path.insert(0, str(_EXEC))

# ── Import and run ────────────────────────────────────────────────────────────
from src.execution.paper_trading.automation.daily_runner import run_daily   # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NSE Quant Platform — Daily Pipeline Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--no-research",
        action="store_true",
        help="Skip research pipeline (data collection through signal generation). "
             "Useful when signals already exist and you only want to update paper trading.",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="Override today's date. Useful for replaying historical data.",
    )
    args = parser.parse_args()

    run_date = (
        datetime.strptime(args.date, "%Y-%m-%d").date()
        if args.date
        else date.today()
    )

    run_daily(today=run_date, skip_research=args.no_research)
