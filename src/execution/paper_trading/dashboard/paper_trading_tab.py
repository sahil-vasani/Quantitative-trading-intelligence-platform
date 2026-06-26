"""
Stage 28 — Paper Trading Dashboard Tab.

Integration:
    In your existing Streamlit app, add one tab:

        from paper_trading.dashboard.paper_trading_tab import render_paper_trading_tab

        tab1, tab2, ..., tab_pt = st.tabs([..., "📊 Paper Trading"])
        with tab_pt:
            render_paper_trading_tab()

Displays:
  - Portfolio summary metrics
  - Equity curve + drawdown
  - Daily PnL bar chart
  - Open positions table
  - Closed trade history with per-trade stats
  - Risk metrics (Sharpe, max drawdown)
  - Current signals table
"""

import logging
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from paper_trading.core.portfolio_state import PortfolioStateEngine
from paper_trading.storage import trade_ledger, portfolio_ledger
from paper_trading.storage.db_manager import get_connection, PROJECT_ROOT

logger = logging.getLogger(__name__)

SIGNALS_PATH = PROJECT_ROOT / "data" / "signals" / "combined_signals.csv"


# ── Cached data loaders ───────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def _load_equity_curve() -> pd.DataFrame:
    rows = portfolio_ledger.get_equity_curve()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([dict(r) for r in rows])
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["drawdown"]      = df["total_value"] / df["total_value"].cummax() - 1
    return df.set_index("snapshot_date")


@st.cache_data(ttl=300)
def _load_open_positions() -> pd.DataFrame:
    rows = trade_ledger.get_open_positions()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


@st.cache_data(ttl=300)
def _load_trade_history() -> pd.DataFrame:
    rows = trade_ledger.get_all_trades()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


@st.cache_data(ttl=300)
def _load_daily_pnl() -> pd.DataFrame:
    rows = portfolio_ledger.get_daily_pnl_summary()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([dict(r) for r in rows])
    df["pnl_date"] = pd.to_datetime(df["pnl_date"])
    return df.set_index("pnl_date")


@st.cache_data(ttl=300)
def _load_snapshot() -> dict:
    snap = portfolio_ledger.get_latest_snapshot()
    return dict(snap) if snap else {}


@st.cache_data(ttl=300)
def _load_signals() -> pd.DataFrame:
    if not SIGNALS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(str(SIGNALS_PATH))
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        latest = df["date"].max()
        df = df[df["date"] == latest]
    return df


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fmt_inr(val: float) -> str:
    return f"₹{val:,.0f}"


def _pnl_delta_color(val: float):
    return "normal" if val >= 0 else "inverse"


# ── Main render function ──────────────────────────────────────────────────────

def render_paper_trading_tab() -> None:
    """Render the full paper trading dashboard tab."""

    st.header("📊 Paper Trading Platform")
    st.caption(f"NSE Power & Renewable Energy  |  as of {date.today()}")

    snap = _load_snapshot()
    if not snap:
        st.info(
            "🚀 No paper trading data yet.  \n"
            "Run `python run_daily.py --no-research` from the project root to start."
        )
        return

    # ── Row 1: Portfolio headline metrics ─────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Portfolio Value",  _fmt_inr(snap["total_value"]))
    c2.metric("Available Cash",   _fmt_inr(snap["cash"]))
    c3.metric(
        "Total PnL",
        _fmt_inr(snap["total_pnl"]),
        delta=_fmt_inr(snap["total_pnl"]),
        delta_color=_pnl_delta_color(snap["total_pnl"]),
    )
    c4.metric(
        "Unrealized PnL",
        _fmt_inr(snap["unrealized_pnl"]),
        delta_color=_pnl_delta_color(snap["unrealized_pnl"]),
    )
    c5.metric("Open Positions",   int(snap["num_open_positions"]))
    c6.metric("Gross Exposure",   f"{snap['gross_exposure']*100:.1f}%")

    st.divider()

    # ── Row 2: Equity curve + Drawdown ────────────────────────────────────
    ec = _load_equity_curve()
    if not ec.empty:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("📈 Equity Curve")
            st.line_chart(ec["total_value"], use_container_width=True)
        with col_b:
            st.subheader("📉 Drawdown (%)")
            st.area_chart(ec["drawdown"] * 100, use_container_width=True)

    st.divider()

    # ── Row 3: Daily PnL ─────────────────────────────────────────────────
    dpnl = _load_daily_pnl()
    if not dpnl.empty:
        st.subheader("📅 Daily PnL")
        st.bar_chart(dpnl["total_pnl"], use_container_width=True)

    st.divider()

    # ── Row 4: Open positions ─────────────────────────────────────────────
    st.subheader("🔓 Open Positions")
    open_df = _load_open_positions()
    if open_df.empty:
        st.info("No open positions.")
    else:
        display_cols = [
            "stock", "direction", "quantity", "entry_price",
            "entry_date", "stop_price", "target_price", "max_hold_days",
        ]
        cols = [c for c in display_cols if c in open_df.columns]
        st.dataframe(open_df[cols], use_container_width=True, hide_index=True)

    st.divider()

    # ── Row 5: Trade history ──────────────────────────────────────────────
    st.subheader("📜 Trade History")
    trades_df = _load_trade_history()
    if trades_df.empty:
        st.info("No closed trades yet.")
    else:
        display_cols = [
            "stock", "direction", "quantity", "entry_price", "entry_date",
            "exit_price", "exit_date", "realized_pnl", "pnl_pct",
            "exit_reason", "days_held",
        ]
        cols = [c for c in display_cols if c in trades_df.columns]
        st.dataframe(
            trades_df[cols].style.format({
                "entry_price":  "₹{:.2f}",
                "exit_price":   "₹{:.2f}",
                "realized_pnl": "₹{:.0f}",
                "pnl_pct":      "{:.2%}",
            }).map(
                lambda v: "color: #22c55e" if isinstance(v, (int, float)) and v > 0
                else ("color: #ef4444" if isinstance(v, (int, float)) and v < 0 else ""),
                subset=["realized_pnl", "pnl_pct"],
            ),
            use_container_width=True,
            hide_index=True,
        )

        # Trade statistics summary
        st.subheader("🏆 Trade Statistics")
        total  = len(trades_df)
        wins   = (trades_df["realized_pnl"] > 0).sum()
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Total Trades",   total)
        s2.metric("Win Rate",        f"{wins/total*100:.1f}%" if total else "—")
        s3.metric("Avg PnL/Trade",   _fmt_inr(trades_df["realized_pnl"].mean()))
        s4.metric("Best Trade",      _fmt_inr(trades_df["realized_pnl"].max()))
        s5.metric("Worst Trade",     _fmt_inr(trades_df["realized_pnl"].min()))

    st.divider()

    # ── Row 6: Risk metrics ───────────────────────────────────────────────
    if not ec.empty and len(ec) > 1:
        st.subheader("⚠️ Risk Metrics")
        returns = ec["total_value"].pct_change().dropna()
        sharpe  = (returns.mean() / returns.std() * (252 ** 0.5)) if returns.std() > 0 else 0
        max_dd  = ec["drawdown"].min() * 100
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Annualised Sharpe",  f"{sharpe:.2f}")
        r2.metric("Max Drawdown",       f"{max_dd:.2f}%")
        r3.metric("Realized PnL",       _fmt_inr(snap["realized_pnl"]))
        r4.metric("Net Exposure",       f"{snap['net_exposure']*100:.1f}%")

    st.divider()

    # ── Row 7: Current signals ────────────────────────────────────────────
    st.subheader("🔔 Current Signals (Latest)")
    sig_df = _load_signals()
    if sig_df.empty:
        st.info("No signal data found.")
    else:
        cols_to_show = [
            "date", "stock", "signal", "direction",
            "entry_price", "stop_price", "target_price",
            "pred_ret_pct", "prob_up", "regime",
        ]
        sig_cols = [c for c in cols_to_show if c in sig_df.columns]
        st.dataframe(
            sig_df[sig_cols].style.map(
                lambda v: (
                    "color: #22c55e" if v == "BUY"
                    else "color: #ef4444" if v == "SELL"
                    else ""
                ),
                subset=["signal"] if "signal" in sig_cols else [],
            ),
            use_container_width=True,
            hide_index=True,
        )

    # ── Refresh button ────────────────────────────────────────────────────
    st.divider()
    if st.button("🔄 Refresh Dashboard", key="pt_refresh"):
        st.cache_data.clear()
        st.rerun()
