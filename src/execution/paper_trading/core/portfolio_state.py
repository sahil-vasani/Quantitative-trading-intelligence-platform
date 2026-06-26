"""
Stage 25 — Portfolio State Engine.

Responsibilities:
  - Track cash balance
  - Track open position values (mark-to-market)
  - Compute realized and unrealized PnL
  - Generate daily equity curve snapshot
  - Compute exposure metrics
"""

import logging
from datetime import date
from typing import Dict, List

import pandas as pd

from paper_trading.storage import portfolio_ledger, trade_ledger

logger = logging.getLogger(__name__)

INITIAL_CAPITAL = 1_000_000.0   # ₹10 lakh — override in config.py if needed


class PortfolioStateEngine:
    """Stage 25 — tracks cash, positions, and generates equity curve."""

    def __init__(self, initial_capital: float = INITIAL_CAPITAL):
        self.initial_capital = initial_capital

    # ── Cash ──────────────────────────────────────────────────────────────

    def get_cash(self) -> float:
        snap = portfolio_ledger.get_latest_snapshot()
        return snap["cash"] if snap else self.initial_capital

    def get_total_realized_pnl(self) -> float:
        snap = portfolio_ledger.get_latest_snapshot()
        return snap["realized_pnl"] if snap else 0.0

    # ── Mark-to-market ────────────────────────────────────────────────────

    def mark_to_market(self, price_map: Dict[str, float]) -> Dict:
        """
        Compute unrealized PnL for all open positions given today's prices.

        Args:
            price_map: {stock_symbol: current_close_price}

        Returns:
            Full portfolio metrics dict including pnl_rows for DB upsert.
        """
        open_rows      = trade_ledger.get_open_positions()
        cash           = self.get_cash()
        total_realized = self.get_total_realized_pnl()

        unrealized_pnl = 0.0
        open_value     = 0.0
        long_exposure  = 0.0
        short_exposure = 0.0
        pnl_rows       = []

        for row in open_rows:
            stock = row["stock"]
            price = price_map.get(stock)
            if price is None:
                # Fall back to entry price (no change) when price is missing
                logger.warning(
                    "No price for %s — using entry price for mark-to-market", stock
                )
                price = row["entry_price"]

            cost  = row["entry_price"] * row["quantity"]
            mkt   = price * row["quantity"]
            sign  = 1 if row["direction"] == "BUY" else -1
            upnl  = sign * (mkt - cost)

            unrealized_pnl += upnl
            open_value     += mkt

            if row["direction"] == "BUY":
                long_exposure  += mkt
            else:
                short_exposure += mkt

            pnl_rows.append({
                "pnl_date":       date.today(),
                "stock":          stock,
                "position_id":    row["position_id"],
                "unrealized_pnl": upnl,
                "realized_pnl":   0.0,
                "daily_return":   (price - row["entry_price"]) / row["entry_price"],
                "current_price":  price,
            })

        total_value    = cash + open_value
        total_pnl      = total_realized + unrealized_pnl
        gross_exposure = (long_exposure + short_exposure) / total_value if total_value else 0.0
        net_exposure   = (long_exposure - short_exposure) / total_value if total_value else 0.0

        return {
            "cash":                  cash,
            "open_positions_value":  open_value,
            "total_value":           total_value,
            "realized_pnl":          total_realized,
            "unrealized_pnl":        unrealized_pnl,
            "total_pnl":             total_pnl,
            "num_open_positions":    len(open_rows),
            "gross_exposure":        gross_exposure,
            "net_exposure":          net_exposure,
            "pnl_rows":              pnl_rows,
        }

    # ── Daily snapshot ────────────────────────────────────────────────────

    def save_daily_snapshot(
        self,
        price_map: Dict[str, float],
        snapshot_date: date = None,
    ) -> Dict:
        """Mark-to-market all positions and persist today's portfolio snapshot."""
        snapshot_date = snapshot_date or date.today()
        metrics = self.mark_to_market(price_map)
        metrics["snapshot_date"] = snapshot_date

        portfolio_ledger.upsert_snapshot(metrics)
        if metrics["pnl_rows"]:
            portfolio_ledger.upsert_daily_pnl(metrics["pnl_rows"])

        logger.info(
            "[Stage25] Snapshot %s | Total=₹%.0f | Unrealized=₹%.0f | "
            "Open=%d | Exposure=%.1f%%",
            snapshot_date, metrics["total_value"],
            metrics["unrealized_pnl"], metrics["num_open_positions"],
            metrics["gross_exposure"] * 100,
        )
        return metrics

    # ── Debit / Credit cash (called by Stage 27) ──────────────────────────

    def debit_cash(self, amount: float, description: str = "") -> None:
        """Called on trade entry — reduce available cash."""
        current  = self.get_cash()
        new_cash = current - amount
        if new_cash < 0:
            raise ValueError(
                f"Insufficient cash: need ₹{amount:.0f}, have ₹{current:.0f}"
            )
        self._update_cash(new_cash)
        logger.debug(
            "Cash debit ₹%.0f (%s) | Balance ₹%.0f", amount, description, new_cash
        )

    def credit_cash(
        self, amount: float, realized_pnl: float, description: str = ""
    ) -> None:
        """Called on trade exit — return capital + PnL."""
        current  = self.get_cash()
        new_cash = current + amount
        self._update_cash(new_cash, extra_realized=realized_pnl)
        logger.debug(
            "Cash credit ₹%.0f (%s) | Balance ₹%.0f", amount, description, new_cash
        )

    def _update_cash(self, new_cash: float, extra_realized: float = 0.0) -> None:
        """Persist a lightweight snapshot update when only cash changes."""
        snap = portfolio_ledger.get_latest_snapshot()
        if snap:
            portfolio_ledger.upsert_snapshot({
                "snapshot_date":        date.today(),
                "cash":                 new_cash,
                "open_positions_value": snap["open_positions_value"],
                "total_value":          new_cash + snap["open_positions_value"],
                "realized_pnl":         snap["realized_pnl"] + extra_realized,
                "unrealized_pnl":       snap["unrealized_pnl"],
                "total_pnl":            snap["realized_pnl"] + extra_realized + snap["unrealized_pnl"],
                "num_open_positions":   snap["num_open_positions"],
                "gross_exposure":       snap["gross_exposure"],
                "net_exposure":         snap["net_exposure"],
            })
        else:
            # First ever snapshot — seed the DB
            portfolio_ledger.upsert_snapshot({
                "snapshot_date":        date.today(),
                "cash":                 new_cash,
                "open_positions_value": 0.0,
                "total_value":          new_cash,
                "realized_pnl":         extra_realized,
                "unrealized_pnl":       0.0,
                "total_pnl":            extra_realized,
                "num_open_positions":   0,
                "gross_exposure":       0.0,
                "net_exposure":         0.0,
            })

    # ── Equity curve ──────────────────────────────────────────────────────

    def get_equity_curve_df(self) -> pd.DataFrame:
        """Return equity curve as a DataFrame indexed by snapshot_date."""
        rows = portfolio_ledger.get_equity_curve()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame([dict(r) for r in rows])
        df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
        df["drawdown"] = df["total_value"] / df["total_value"].cummax() - 1
        return df.set_index("snapshot_date")
