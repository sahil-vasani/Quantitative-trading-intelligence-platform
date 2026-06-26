"""
paper_trading — Production-style paper trading engine.
Stages 24-28 of the NSE Quant Research Platform.

Sub-packages:
  core        Stage 24/25/27  — TradeManager, PortfolioStateEngine, PaperTradingEngine
  storage     Stage 25        — SQLite CRUD (db_manager, trade_ledger, portfolio_ledger)
  automation  Stage 26        — Daily automation runner
  reports     Stage 26        — HTML report generation
  dashboard   Stage 28        — Streamlit tab
"""
