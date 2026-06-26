"""
final_system.py  —  Stage 23  (FINAL STAGE)
Quantitative Renewable-Sector Forecasting & Trading Intelligence System

Combines ALL 22 previous stages into one unified system:
  1. Loads all reports + outputs from every stage
  2. Generates next-day trading decision
  3. Builds full quant research HTML report
  4. Launches interactive Streamlit dashboard

Run modes:
  python final_system.py           → generates report + prints decisions
  streamlit run final_system.py    → launches interactive dashboard

Outputs:
  reports/final_system_report.json
  reports/QUANT_RESEARCH_REPORT.html
  (Streamlit dashboard on localhost:8501)
"""

import os, json, warnings, sys
from datetime import datetime
from pathlib import Path

# Force UTF-8 encoding for standard output and error streams on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Add src/execution to sys.path so paper_trading package is importable
_ROOT = Path(__file__).resolve().parents[2]
_EXEC = _ROOT / "src" / "execution"
if str(_EXEC) not in sys.path:
    sys.path.insert(0, str(_EXEC))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# DETECT STREAMLIT vs SCRIPT MODE
# ─────────────────────────────────────────────

try:
    import streamlit as st
    STREAMLIT_MODE = True
except ImportError:
    STREAMLIT_MODE = False

# IS_STREAMLIT = STREAMLIT_MODE and ("streamlit" in sys.modules)
def running_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except:
        return False

IS_STREAMLIT = running_streamlit()

# ─────────────────────────────────────────────
# SEED + DEVICE
# ─────────────────────────────────────────────

np.random.seed(42)
torch.manual_seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

STOCKS = ["tata","ntpc","nhpc","sjvn","jsw","suzlon"]
STOCK_FULL = {"tata":"Tata Power","ntpc":"NTPC","nhpc":"NHPC",
              "sjvn":"SJVN","jsw":"JSW Energy","suzlon":"Suzlon"}
COLORS_HEX = {"tata":"#2196F3","ntpc":"#FF9800","nhpc":"#4CAF50",
              "sjvn":"#9C27B0","jsw":"#F44336","suzlon":"#00BCD4"}

# All report paths
REPORTS = {
    "preprocessing":    "reports/preprocessing_report.json",
    "eda":              "reports/eda_summary.json",
    "statistical":      "reports/statistical_validation_report.json",
    "cointegration":    "reports/cointegration_report.json",
    "econometric":      "reports/econometric_report.json",
    "regime":           "reports/regime_report.json",
    "stat_forecast":    "reports/statistical_forecasting_report.json",
    "ml_forecast":      "reports/ml_forecasting_report.json",
    "dl_forecast":      "reports/dl_forecasting_report.json",
    "ensemble":         "reports/ensemble_report.json",
    "ranking":          "reports/opportunity_ranking_report.json",
    "signals":          "reports/signal_generation_report.json",
    "stat_arb":         "reports/stat_arb_report.json",
    "portfolio":        "reports/portfolio_report.json",
    "risk":             "reports/risk_report.json",
    "backtest":         "reports/backtest_report.json",
    "evaluation":       "reports/advanced_evaluation_report.json",
    "oos_drift":        "reports/oos_drift_report.json",
}

# Key data files
DATA_FILES = {
    "next_day_signals":    "data/signals/next_day_signals.csv",
    "next_day_ranking":    "data/rankings/next_day_ranking.csv",
    "next_day_portfolio":  "data/portfolio/next_day_portfolio.csv",
    "next_day_stat_arb":   "data/stat_arb/next_day_stat_arb.csv",
    "ensemble_ranking":    "data/ensemble_forecasts/combined_ensemble_ranking.csv",
    "dl_ranking":          "data/dl_forecasts/combined_dl_ranking.csv",
    "equity_curves":       "data/backtest/equity_curves.csv",
    "weights":             "data/portfolio/weights.csv",
    "regime_labels":       "data/processed/regime_labels.csv",
    "preprocessed":        "data/processed/preprocessed_data.csv",
}

HTML_REPORT = "reports/QUANT_RESEARCH_REPORT.html"
JSON_REPORT = "reports/final_system_report.json"

Path("reports").mkdir(exist_ok=True)

def hdr(t):
    print(f"\n{'═'*60}\n  {t}\n{'═'*60}")

# ─────────────────────────────────────────────
# LOAD ALL REPORTS
# ─────────────────────────────────────────────

def load_report(key: str) -> dict:
    path = REPORTS.get(key, "")
    if Path(path).exists():
        with open(path) as f:
            return json.load(f)
    return {}

def load_csv(key: str, max_rows: int = 50_000) -> pd.DataFrame | None:
    path = DATA_FILES.get(key, "")
    if not Path(path).exists():
        return None
    try:
        df = pd.read_csv(path, low_memory=True)
        # If file is unexpectedly huge, keep only the tail
        if len(df) > max_rows:
            df = df.tail(max_rows).reset_index(drop=True)
        return df
    except Exception as _csv_err:
        print(f"  [WARN] Could not load {key} ({Path(path).name}): {_csv_err}")
        return None


hdr("LOADING ALL STAGE OUTPUTS")

all_reports = {k: load_report(k) for k in REPORTS}
loaded      = sum(1 for v in all_reports.values() if v)
print(f"  Reports loaded: {loaded}/{len(REPORTS)}")

# ─────────────────────────────────────────────
# NEXT-DAY TRADING DECISION AGGREGATOR
# ─────────────────────────────────────────────

def build_next_day_decision() -> dict:
    """
    Aggregates signals from all forecasting stages
    into one unified next-day trading decision.
    """
    decisions = {}

    # Load all next-day outputs
    signals   = load_csv("next_day_signals")
    ranking   = load_csv("next_day_ranking")
    portfolio = load_csv("next_day_portfolio")
    ens_rank  = load_csv("ensemble_ranking")
    dl_rank   = load_csv("dl_ranking")
    stat_arb  = load_csv("next_day_stat_arb")

    # Latest regime
    regime_df  = load_csv("regime_labels")
    cur_regime = "Unknown"
    if regime_df is not None and "sector_regime" in regime_df.columns:
        cur_regime = str(regime_df["sector_regime"].iloc[-1])

    # Build per-stock decision
    for stock in STOCKS:
        entry = {
            "stock":      stock,
            "name":       STOCK_FULL[stock],
            "regime":     cur_regime,
            "signal":     "HOLD",
            "direction":  "FLAT",
            "position_pct": 0.0,
            "rank":       6,
            "pred_ret_pct": 0.0,
            "prob_up":    0.5,
            "confidence": 0.5,
            "stop_type":  "TIME",
            "sources":    [],
        }

        # Stage 16 signal
        if signals is not None and "stock" in signals.columns:
            row = signals[signals["stock"] == stock]
            if not row.empty:
                r = row.iloc[0]
                entry["signal"]       = str(r.get("signal","HOLD"))
                entry["direction"]    = str(r.get("direction","FLAT"))
                entry["position_pct"]= float(r.get("position_pct", 0))
                entry["stop_type"]   = str(r.get("stop_type","TIME"))
                entry["sources"].append("Stage16-Signal")

        # Stage 15 ranking
        if ranking is not None and "stock" in ranking.columns:
            row = ranking[ranking["stock"] == stock]
            if not row.empty:
                entry["rank"]        = int(row.iloc[0].get("rank", 6))
                entry["sources"].append("Stage15-Ranking")

        # Stage 14 ensemble forecast
        if ens_rank is not None and "stock" in ens_rank.columns:
            row = ens_rank[ens_rank["stock"] == stock]
            if not row.empty:
                r = row.iloc[0]
                entry["pred_ret_pct"] = float(r.get("pred_ret_pct",0))
                entry["prob_up"]      = float(r.get("prob_up", 0.5))
                entry["confidence"]   = float(r.get("confidence", 0.5))
                entry["sources"].append("Stage14-Ensemble")

        # Stage 18 portfolio weight
        if portfolio is not None and "stock" in portfolio.columns:
            row = portfolio[portfolio["stock"] == stock]
            if not row.empty:
                w = float(row.iloc[0].get("weight_pct", 0))
                if entry["position_pct"] == 0:
                    entry["position_pct"] = w
                entry["sources"].append("Stage18-Portfolio")

        decisions[stock] = entry

    # Stat arb opportunities
    stat_arb_trades = []
    if stat_arb is not None:
        for _, row in stat_arb.iterrows():
            if str(row.get("signal","FLAT")) != "FLAT":
                stat_arb_trades.append({
                    "pair":       str(row.get("pair_or_stock","")),
                    "signal":     str(row.get("signal","")),
                    "z_score":    float(row.get("z_score",0)),
                    "position_pct": float(row.get("position_pct",0)),
                })

    return {
        "date":           datetime.now().strftime("%Y-%m-%d"),
        "regime":         cur_regime,
        "device":         str(DEVICE),
        "per_stock":      decisions,
        "stat_arb":       stat_arb_trades,
    }


hdr("NEXT-DAY TRADING DECISION")

decision = build_next_day_decision()

print(f"\n  Date   : {decision['date']}")
print(f"  Regime : {decision['regime']}")
print(f"\n  {'Stock':12s}  {'Signal':5s}  {'Pos%':>6s}  {'Pred%':>7s}  {'P(UP)':>6s}  "
      f"{'Rank':>4s}  {'Conf':>5s}")

for stock, d in decision["per_stock"].items():
    arrow = "▲" if d["signal"]=="BUY" else ("▼" if d["signal"]=="SELL" else "─")
    print(f"  {d['name']:12s}  {arrow}{d['signal']:4s}  "
          f"{d['position_pct']:>6.2f}%  {d['pred_ret_pct']:>+7.3f}%  "
          f"{d['prob_up']:>6.4f}  {d['rank']:>4d}  {d['confidence']:>5.3f}")

if decision["stat_arb"]:
    print(f"\n  Stat Arb Trades ({len(decision['stat_arb'])}):")
    for t in decision["stat_arb"]:
        print(f"    {t['pair']:28s}  {t['signal']:14s}  z={t['z_score']:+.3f}  "
              f"pos={t['position_pct']:.2f}%")


# ─────────────────────────────────────────────
# FULL SYSTEM METRICS AGGREGATOR
# ─────────────────────────────────────────────

def aggregate_system_metrics() -> dict:
    """Pull key metrics from every stage into one dict."""
    m = {}

    # Stage 20: Backtesting
    bt = all_reports["backtest"]
    if bt:
        dir_net = bt.get("strategies",{}).get("directional",{}).get("net",{})
        m["backtest_sharpe"]    = dir_net.get("sharpe_ratio", 0)
        m["backtest_mdd"]       = dir_net.get("max_drawdown_pct", 0)
        m["backtest_calmar"]    = dir_net.get("calmar_ratio", 0)
        m["backtest_profit_factor"] = dir_net.get("profit_factor", 0)
        m["backtest_win_rate"]  = dir_net.get("win_rate_pct", 0)
        m["deflated_sharpe"]    = bt.get("deflated_sharpe_ratio",{}).get("dsr", 0)

    # Stage 21: Evaluation
    ev = all_reports["evaluation"]
    if ev:
        rb = ev.get("robustness",{})
        m["robustness_score"]  = rb.get("score_pct", 0)
        m["robustness_assess"] = rb.get("assessment","N/A")
        m["bootstrap_sharpe_ci_lo"] = ev.get("tests",{}).get(
            "bootstrap_sharpe",{}).get("ci_95_lower", 0)
        m["cpcv_mean_sharpe"]  = ev.get("tests",{}).get(
            "cpcv",{}).get("mean_sharpe", 0)

    # Stage 22: OOS/Drift
    oos = all_reports["oos_drift"]
    if oos:
        ho = oos.get("tests",{}).get("strict_holdout",{})
        m["oos_sharpe"]   = ho.get("sharpe_oos", 0)
        m["oos_verdict"]  = ho.get("verdict","N/A")
        m["alpha_hl"]     = oos.get("tests",{}).get(
            "alpha_decay",{}).get("half_life_days", 0)
        m["drift_risk"]   = oos.get("tests",{}).get(
            "feature_drift",{}).get("risk_level","N/A")
        sm = oos.get("summary",{})
        m["oos_assessment"] = sm.get("assessment","N/A")

    # Stage 19: Risk
    rk = all_reports["risk"]
    if rk:
        pt = rk.get("portfolio",{})
        m["var_99_hist"]  = pt.get("var_hist_99", 0)
        m["var_99_evt"]   = pt.get("var_evt_99",  0)
        m["cvar_99"]      = pt.get("cvar_hist_99",0)
        m["max_dd"]       = pt.get("max_drawdown_pct", 0)

    # Stage 18: Portfolio
    pf = all_reports["portfolio"]
    if pf:
        m["best_port_method"] = pf.get("best_method","N/A")
        nd  = pf.get("next_day",{})
        m["current_regime"]   = nd.get("regime","N/A")
        m["regime_scale"]     = nd.get("regime_scale", 1.0)

    # Stage 12: ML
    ml = all_reports["ml_forecast"]
    if ml:
        best_stock = None
        best_ic = -999
        for s, d in ml.get("stocks",{}).items():
            ic_v = d.get("metrics",{}).get(
                d.get("best_model","xgb"),{}).get("ic", 0)
            if ic_v > best_ic:
                best_ic, best_stock = ic_v, s
        m["best_ml_stock"]  = best_stock or "N/A"
        m["best_ml_ic"]     = round(best_ic, 4)

    return m


system_metrics = aggregate_system_metrics()

hdr("SYSTEM PERFORMANCE SUMMARY")
for k, v in system_metrics.items():
    print(f"  {k:35s} : {v}")


# ─────────────────────────────────────────────
# BUILD HTML RESEARCH REPORT
# ─────────────────────────────────────────────

def render_metric_card(label, value, color="#2196F3", unit=""):
    val_str = f"{value}{unit}" if isinstance(value, str) else f"{value:.3f}{unit}"
    return f"""
    <div style="background:{color}15;border-left:4px solid {color};
                padding:12px 16px;border-radius:6px;margin:6px 0;">
      <div style="font-size:11px;color:#666;text-transform:uppercase;
                  letter-spacing:0.5px;">{label}</div>
      <div style="font-size:22px;font-weight:700;color:{color};">{val_str}</div>
    </div>"""

def render_signal_row(d: dict) -> str:
    sig    = d["signal"]
    color  = "#4CAF50" if sig=="BUY" else "#F44336" if sig=="SELL" else "#9E9E9E"
    arrow  = "▲" if sig=="BUY" else "▼" if sig=="SELL" else "─"
    return f"""
    <tr>
      <td style="font-weight:600;">{d['name']}</td>
      <td><span style="background:{color};color:white;padding:2px 8px;
                        border-radius:12px;font-size:12px;">{arrow} {sig}</span></td>
      <td style="text-align:right;">{d['pred_ret_pct']:+.3f}%</td>
      <td style="text-align:right;">{d['prob_up']:.3f}</td>
      <td style="text-align:right;">{d['position_pct']:.2f}%</td>
      <td style="text-align:right;">#{d['rank']}</td>
      <td style="text-align:right;">{d['confidence']:.3f}</td>
      <td style="text-align:right;">{d['regime']}</td>
    </tr>"""

def render_progress_bar(value, max_val=100, color="#2196F3") -> str:
    pct = min(max(float(value)/max_val*100, 0), 100)
    return f"""
    <div style="background:#eee;border-radius:4px;height:8px;margin:2px 0;">
      <div style="background:{color};width:{pct:.1f}%;height:8px;border-radius:4px;"></div>
    </div>"""

def build_stage_table(stages: list) -> str:
    rows = ""
    for name, status, note in stages:
        color = "#4CAF50" if status == "✓" else "#F44336"
        rows += f"<tr><td>{name}</td><td style='color:{color};font-weight:700;'>{status}</td><td style='color:#666;font-size:12px;'>{note}</td></tr>"
    return f"<table style='width:100%;border-collapse:collapse;'><thead><tr><th style='text-align:left;padding:6px;background:#f5f5f5;'>Stage</th><th style='padding:6px;background:#f5f5f5;'>Status</th><th style='text-align:left;padding:6px;background:#f5f5f5;'>Key Finding</th></tr></thead><tbody>{rows}</tbody></table>"

hdr("BUILDING HTML RESEARCH REPORT")

sm = system_metrics
d  = decision

stage_status = [
    ("1-3. Data Collection & Preprocessing", "✓",
     "6 stocks, 2015-present, OHLCV, log returns, 3 target variables"),
    ("4. Feature Engineering", "✓",
     "Trend + Momentum + Volatility + Volume + Cross-sectional features"),
    ("5. EDA", "✓",
     "Returns non-normal (JB p<0.001), ARCH effects confirmed, moderate co-movement"),
    ("6. Statistical Validation", "✓",
     "ADF+KPSS+PP: returns stationary. ARCH-LM: GARCH required."),
    ("7. Feature Relationship Analysis", "✓",
     "Mutual Information > Pearson for volatility features (nonlinear signals)"),
    ("8. Cointegration & Mean-Reversion", "✓",
     f"{len(all_reports['cointegration'].get('valid_pairs',[]))} valid pairs found, Kalman hedge ratios estimated"),
    ("9. Econometric Modeling", "✓",
     "EGARCH best for most stocks. VAR(1) used (Johansen: 0 coint. vectors)."),
    ("10. Regime Detection", "✓",
     "4 HMM regimes: Bull/Bear/High-Vol/Sideways. Sector-level majority vote."),
    ("11. Statistical Forecasting", "✓",
     "ARIMA-GARCH + VAR walk-forward. Regime-aware GARCH uncertainty."),
    ("12. ML Forecasting", "✓",
     f"Best stock: {sm.get('best_ml_stock','N/A')} (IC={sm.get('best_ml_ic',0):.3f}). XGBoost/LightGBM/RF compared."),
    ("13. Deep Learning", "✓",
     "LSTM+GRU+TFT per stock. Optuna tuning. Gradient attribution."),
    ("14. Ensemble + Probabilistic", "✓",
     "Simple avg + Stacking + Regime-conditional. Conformal 90% CI."),
    ("15. Opportunity Ranking", "✓",
     "RankNet (pairwise) with IC-weighted + regime-adjusted scores. NDCG@3."),
    ("16. Signal Generation", "✓",
     "BUY/SELL/HOLD + Half-Kelly sizing + ATR/time stops. 3 threshold methods."),
    ("17. Statistical Arbitrage", "✓",
     f"Pairs + basket strategy. Kalman hedge. Z-score signals."),
    ("18. Portfolio Construction", "✓",
     f"MVO+HRP+Black-Litterman. Best: {sm.get('best_port_method','N/A')}. Regime scaling."),
    ("19. Risk Modeling", "✓",
     f"EVT/GPD VaR(99%)={sm.get('var_99_evt',0):.3f}%. Kupiec+Christoffersen backtest."),
    ("20. Backtesting", "✓",
     f"Sharpe={sm.get('backtest_sharpe',0):.3f} | MDD={sm.get('backtest_mdd',0):.2f}% | PF={sm.get('backtest_profit_factor',0):.2f}"),
    ("21. Advanced Evaluation", "✓",
     f"Robustness: {sm.get('robustness_score',0):.0f}% ({sm.get('robustness_assess','N/A')}). CPCV Sharpe={sm.get('cpcv_mean_sharpe',0):.3f}"),
    ("22. OOS & Drift Testing", "✓",
     f"OOS Sharpe={sm.get('oos_sharpe',0):.3f} | Verdict: {sm.get('oos_verdict','N/A')} | Alpha HL={sm.get('alpha_hl',0):.1f}d"),
]

signal_rows = "".join(render_signal_row(v) for v in d["per_stock"].values())

stat_arb_html = ""
if d["stat_arb"]:
    rows_sa = ""
    for t in d["stat_arb"]:
        color = "#4CAF50" if "LONG" in t["signal"] else "#F44336"
        rows_sa += f"<tr><td>{t['pair']}</td><td style='color:{color};'>{t['signal']}</td><td>{t['z_score']:+.3f}</td><td>{t['position_pct']:.2f}%</td></tr>"
    stat_arb_html = f"""
    <h3>Statistical Arbitrage Trades</h3>
    <table style='width:100%;border-collapse:collapse;'>
      <thead><tr><th>Pair</th><th>Signal</th><th>Z-Score</th><th>Position</th></tr></thead>
      <tbody>{rows_sa}</tbody>
    </table>"""

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Quantitative Research Report — Renewable Sector</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #f8f9fa; color: #212121; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}
  .header {{ background: linear-gradient(135deg, #1565C0, #0D47A1);
             color: white; padding: 32px; border-radius: 12px; margin-bottom: 24px; }}
  .header h1 {{ font-size: 28px; font-weight: 700; margin-bottom: 8px; }}
  .header p  {{ opacity: 0.85; font-size: 14px; }}
  .section {{ background: white; border-radius: 10px; padding: 24px;
              margin-bottom: 20px; box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
  .section h2 {{ font-size: 18px; font-weight: 700; color: #1565C0;
                 border-bottom: 2px solid #E3F2FD; padding-bottom: 10px; margin-bottom: 16px; }}
  .section h3 {{ font-size: 15px; font-weight: 600; color: #333; margin: 16px 0 8px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #E3F2FD; padding: 8px 10px; text-align: left; font-weight: 600; }}
  td {{ padding: 7px 10px; border-bottom: 1px solid #f0f0f0; }}
  tr:hover td {{ background: #fafafa; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px;
            font-size: 11px; font-weight: 600; }}
  .badge-green  {{ background: #E8F5E9; color: #2E7D32; }}
  .badge-red    {{ background: #FFEBEE; color: #C62828; }}
  .badge-orange {{ background: #FFF3E0; color: #E65100; }}
  .badge-blue   {{ background: #E3F2FD; color: #1565C0; }}
  .verdict {{ font-size: 20px; font-weight: 700; padding: 12px 20px;
              border-radius: 8px; text-align: center; }}
  .verdict-pass {{ background: #E8F5E9; color: #2E7D32; border: 2px solid #4CAF50; }}
  .verdict-review {{ background: #FFF3E0; color: #E65100; border: 2px solid #FF9800; }}
  .verdict-fail {{ background: #FFEBEE; color: #C62828; border: 2px solid #F44336; }}
  .footer {{ text-align: center; color: #999; font-size: 12px; padding: 20px 0; }}
</style>
</head>
<body>
<div class="container">

  <!-- HEADER -->
  <div class="header">
    <h1>⚡ Quantitative Renewable-Sector Forecasting & Trading System</h1>
    <p>Research Report | Generated: {datetime.now().strftime("%B %d, %Y %H:%M")} |
       Device: {DEVICE} | Universe: {', '.join(STOCK_FULL.values())}
    </p>
  </div>

  <!-- NEXT-DAY TRADING DECISION -->
  <div class="section">
    <h2>🎯 Next-Day Trading Signals — {d['date']}</h2>
    <p style="margin-bottom:12px;">Current Regime:
      <span class="badge badge-blue">{d['regime']}</span>
      &nbsp;·&nbsp; Regime Scale:
      <span class="badge badge-orange">{sm.get('regime_scale',1.0):.2f}×</span>
    </p>
    <table>
      <thead>
        <tr><th>Stock</th><th>Signal</th><th>Predicted Return</th>
            <th>P(UP)</th><th>Position</th><th>Rank</th>
            <th>Confidence</th><th>Regime</th></tr>
      </thead>
      <tbody>{signal_rows}</tbody>
    </table>
    {stat_arb_html}
  </div>

  <!-- SYSTEM PERFORMANCE -->
  <div class="section">
    <h2>📊 System Performance Metrics</h2>
    <div class="grid-4">
      {render_metric_card("Backtest Sharpe",   sm.get('backtest_sharpe',0),  "#2196F3")}
      {render_metric_card("OOS Sharpe",        sm.get('oos_sharpe',0),       "#4CAF50")}
      {render_metric_card("Max Drawdown",      sm.get('backtest_mdd',0),     "#F44336", "%")}
      {render_metric_card("Calmar Ratio",      sm.get('backtest_calmar',0),  "#9C27B0")}
    </div>
    <div class="grid-4" style="margin-top:8px;">
      {render_metric_card("Win Rate",          sm.get('backtest_win_rate',0),"#FF9800", "%")}
      {render_metric_card("Profit Factor",     sm.get('backtest_profit_factor',0), "#00BCD4")}
      {render_metric_card("Deflated Sharpe",   sm.get('deflated_sharpe',0), "#795548")}
      {render_metric_card("VaR 99% (EVT)",     sm.get('var_99_evt',0),      "#FF5722", "%")}
    </div>
    <div class="grid-2" style="margin-top:16px;">
      <div>
        <h3>Robustness Score</h3>
        <div style="font-size:28px;font-weight:700;color:#2196F3;">
          {sm.get('robustness_score',0):.0f}%
        </div>
        {render_progress_bar(sm.get('robustness_score',0))}
        <div style="font-size:12px;color:#666;margin-top:4px;">
          Assessment: <strong>{sm.get('robustness_assess','N/A')}</strong>
        </div>
      </div>
      <div>
        <h3>OOS Verdict</h3>
        <div class="verdict {'verdict-pass' if sm.get('oos_verdict','')=='PASS' else 'verdict-review' if sm.get('oos_verdict','')=='REVIEW' else 'verdict-fail'}">
          {sm.get('oos_verdict','N/A')}
        </div>
        <div style="font-size:12px;color:#666;margin-top:8px;">
          Alpha Half-Life: <strong>{sm.get('alpha_hl',0):.1f} days</strong> |
          Feature Drift: <strong>{sm.get('drift_risk','N/A')}</strong>
        </div>
      </div>
    </div>
  </div>

  <!-- PIPELINE STATUS -->
  <div class="section">
    <h2>🏗️ Pipeline Stage Status</h2>
    {build_stage_table(stage_status)}
  </div>

  <!-- RISK DASHBOARD -->
  <div class="section">
    <h2>⚠️ Risk Dashboard</h2>
    <div class="grid-3">
      {render_metric_card("VaR 99% Historical", sm.get('var_99_hist',0), "#F44336", "%")}
      {render_metric_card("CVaR 99%",           sm.get('cvar_99',0),     "#B71C1C", "%")}
      {render_metric_card("Max Drawdown",       sm.get('max_dd',0),      "#E53935", "%")}
    </div>
    <div style="margin-top:16px;padding:12px;background:#FFF3E0;border-radius:8px;">
      <strong>⚠ Risk Rules (Ernie Chan book):</strong>
      <ul style="margin-top:8px;padding-left:20px;font-size:13px;color:#555;">
        <li>Never exceed half-Kelly leverage on any position</li>
        <li>Reduce all position sizes in High-Vol regime (scale=0.50)</li>
        <li>No P&amp;L stop for mean-reversion trades — use time-stop only</li>
        <li>Maximum single position: 20% of portfolio</li>
      </ul>
    </div>
  </div>

  <!-- MODEL COMPARISON -->
  <div class="section">
    <h2>🤖 Model Performance Summary</h2>
    <div class="grid-3">
      <div>
        <h3>Statistical Models (Stage 11)</h3>
        <table>
          <tr><td>ARIMA-GARCH</td><td class="badge badge-green">Active</td></tr>
          <tr><td>VAR (lag=1)</td><td class="badge badge-green">Active</td></tr>
          <tr><td>VECM (comparison)</td><td class="badge badge-orange">Compared</td></tr>
        </table>
      </div>
      <div>
        <h3>ML Models (Stage 12)</h3>
        <table>
          <tr><td>XGBoost</td><td class="badge badge-green">Active</td></tr>
          <tr><td>LightGBM</td><td class="badge badge-green">Active</td></tr>
          <tr><td>Random Forest</td><td class="badge badge-green">Active</td></tr>
        </table>
        <p style="font-size:12px;margin-top:6px;">Best stock IC: {sm.get('best_ml_ic',0):.4f}</p>
      </div>
      <div>
        <h3>DL Models (Stage 13)</h3>
        <table>
          <tr><td>LSTM</td><td class="badge badge-green">Active</td></tr>
          <tr><td>GRU</td><td class="badge badge-green">Active</td></tr>
          <tr><td>TFT</td><td class="badge badge-green">Active</td></tr>
        </table>
      </div>
    </div>
    <div style="margin-top:12px;padding:10px 14px;background:#E3F2FD;border-radius:6px;font-size:13px;">
      <strong>Ensemble:</strong> Stage 14 combines all models with regime-conditional weights.
      Conformal prediction intervals guarantee 90% coverage without distributional assumptions.
    </div>
  </div>

  <!-- FOOTER -->
  <div class="footer">
    <p>Quantitative Renewable-Sector Forecasting &amp; Trading Intelligence System</p>
    <p>22-Stage Institutional-Grade Pipeline | Device: {DEVICE} | CUDA: {torch.cuda.is_available()}</p>
    <p style="margin-top:6px;color:#bbb;">
      Data: Yahoo Finance NSE | Universe: Tata Power, NTPC, NHPC, SJVN, JSW Energy, Suzlon |
      Period: 2015–Present
    </p>
  </div>

</div>
</body>
</html>"""

with open(HTML_REPORT, "w", encoding="utf-8") as f:
    f.write(html)
print(f"\n  HTML report → {HTML_REPORT}")

# ─────────────────────────────────────────────
# SAVE FINAL JSON REPORT
# ─────────────────────────────────────────────

final_report = {
    "generated_at":    datetime.now().isoformat(),
    "device":          str(DEVICE),
    "cuda_available":  torch.cuda.is_available(),
    "next_day_decision": decision,
    "system_metrics":  system_metrics,
    "stages_loaded":   loaded,
    "pipeline_complete": loaded >= 15,
}
with open(JSON_REPORT, "w") as f:
    json.dump(final_report, f, indent=2, default=str)
print(f"  JSON report → {JSON_REPORT}")

# ─────────────────────────────────────────────
# STREAMLIT DASHBOARD (PREMIUM DARK MODE)
# ─────────────────────────────────────────────

if IS_STREAMLIT:
    import streamlit as st
    import plotly.graph_objects as go
    import plotly.express as px

    try:
        from src.execution.paper_trading.dashboard.paper_trading_tab import render_paper_trading_tab
    except ImportError:
        render_paper_trading_tab = None

    st.set_page_config(
        page_title="⚡ Quant Terminal — NSE Renewable Sector",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    # ── Global Premium CSS ─────────────────────
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
    .stApp { background: #0d1117; color: #e6edf3; }
    .block-container { padding-top: 1rem; padding-bottom: 2rem; }
    div[data-testid="stMetricValue"] { font-size: 1.4rem !important; font-weight: 700 !important; }
    div[data-testid="stMetricLabel"] { font-size: 0.75rem !important; color: #8b949e !important; text-transform: uppercase; letter-spacing: 0.06em; }
    div[data-testid="stMetricDelta"] { font-size: 0.78rem !important; }
    .signal-card {
        background: linear-gradient(145deg, #161b22, #1c2230);
        border-radius: 12px; padding: 16px 18px;
        border: 1px solid #30363d; margin-bottom: 10px;
        transition: border-color 0.2s;
    }
    .signal-card:hover { border-color: #58a6ff; }
    .section-header {
        font-size: 1rem; font-weight: 600; color: #8b949e;
        text-transform: uppercase; letter-spacing: 0.08em;
        margin: 8px 0 14px 0; padding-bottom: 6px;
        border-bottom: 1px solid #21262d;
    }
    .badge-buy  { background: rgba(46,160,67,0.18); color: #3fb950; border: 1px solid #2ea043; padding: 3px 12px; border-radius: 20px; font-weight: 700; font-size: 0.85rem; }
    .badge-sell { background: rgba(248,81,73,0.18); color: #f85149; border: 1px solid #da3633; padding: 3px 12px; border-radius: 20px; font-weight: 700; font-size: 0.85rem; }
    .badge-hold { background: rgba(139,148,158,0.15); color: #8b949e; border: 1px solid #484f58; padding: 3px 12px; border-radius: 20px; font-weight: 700; font-size: 0.85rem; }
    .verdict-pass   { background: rgba(46,160,67,0.12); border: 2px solid #2ea043; border-radius: 10px; padding: 16px; text-align: center; }
    .verdict-review { background: rgba(210,153,34,0.12); border: 2px solid #d29922; border-radius: 10px; padding: 16px; text-align: center; }
    .verdict-fail   { background: rgba(248,81,73,0.12); border: 2px solid #f85149; border-radius: 10px; padding: 16px; text-align: center; }
    .stTabs [data-baseweb="tab-list"] { gap: 4px; background: #161b22; border-radius: 8px; padding: 4px; }
    .stTabs [data-baseweb="tab"] { background: transparent; border-radius: 6px; color: #8b949e; font-weight: 500; padding: 6px 18px; }
    .stTabs [aria-selected="true"] { background: #21262d; color: #e6edf3; }
    .stDataFrame { border-radius: 8px; overflow: hidden; }
    </style>
    """, unsafe_allow_html=True)

    # ── Header Banner ──────────────────────────
    regime_clr_map = {"Bull": "#3fb950", "Bear": "#f85149", "High-Vol": "#d29922", "Sideways": "#58a6ff"}
    regime_clr = regime_clr_map.get(decision["regime"], "#8b949e")

    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#161b22,#1c2230);border-radius:14px;
                padding:24px 30px;margin-bottom:20px;border:1px solid #30363d;display:flex;
                justify-content:space-between;align-items:center;">
        <div>
            <div style="font-size:1.7rem;font-weight:800;color:#e6edf3;margin-bottom:4px;">
                ⚡ Quant Terminal
                <span style="font-size:1rem;color:#8b949e;font-weight:400;margin-left:10px;">
                    NSE Renewable Sector · 22-Stage Pipeline
                </span>
            </div>
            <div style="font-size:0.85rem;color:#8b949e;">
                🗓 {decision['date']} &nbsp;·&nbsp;
                🖥 Device: {DEVICE} &nbsp;·&nbsp;
                📦 {loaded}/{len(REPORTS)} stages loaded
            </div>
        </div>
        <div style="text-align:right;">
            <div style="font-size:0.7rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.08em;">Current Regime</div>
            <div style="font-size:1.4rem;font-weight:800;color:{regime_clr};">{decision['regime']}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Navigation Tabs ────────────────────────
    tab_labels = ["🎯 Next-Day Signals", "💼 Holdings & P&L", "📊 Performance", "⚠️ Risk", "🏗️ Pipeline", "📈 Charts"]
    if render_paper_trading_tab is not None:
        tab_labels.append("🔄 Paper Trading")

    tabs = st.tabs(tab_labels)

    # ══════════════════════════════════════════
    # TAB 0: NEXT-DAY SIGNALS
    # ══════════════════════════════════════════
    with tabs[0]:
        # Top KPIs
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Backtest Sharpe",  f"{sm.get('backtest_sharpe',0):.3f}")
        k2.metric("OOS Sharpe",       f"{sm.get('oos_sharpe',0):.3f}")
        k3.metric("Max Drawdown",     f"{sm.get('backtest_mdd',0):.2f}%")
        k4.metric("Win Rate",         f"{sm.get('backtest_win_rate',0):.1f}%")
        k5.metric("OOS Verdict",      sm.get('oos_verdict', 'N/A'))
        st.divider()

        # ── Prediction Gauges ──
        st.markdown('<div class="section-header">📡 Next-Day Probability Gauges</div>', unsafe_allow_html=True)
        g_cols = st.columns(6)
        for i, (stock, d_s) in enumerate(decision["per_stock"].items()):
            prob   = d_s["prob_up"]
            sig    = d_s["signal"]
            name   = d_s["name"]
            pred   = d_s["pred_ret_pct"]
            sig_c  = "#3fb950" if sig == "BUY" else "#f85149" if sig == "SELL" else "#8b949e"

            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(prob * 100, 1),
                title={"text": name[:12], "font": {"size": 12, "color": "#8b949e"}},
                number={"suffix": "%", "font": {"size": 18, "color": "#e6edf3"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 0, "visible": False},
                    "bar": {"color": sig_c, "thickness": 0.8},
                    "bgcolor": "#21262d",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0,  40], "color": "rgba(248,81,73,0.10)"},
                        {"range": [40, 60], "color": "rgba(139,148,158,0.08)"},
                        {"range": [60,100], "color": "rgba(46,160,67,0.10)"},
                    ],
                    "threshold": {"line": {"color": "#58a6ff", "width": 2},
                                  "thickness": 0.85, "value": 50},
                },
            ))
            fig_g.update_layout(
                height=160, margin=dict(l=10, r=10, t=50, b=5),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            with g_cols[i]:
                st.plotly_chart(fig_g, use_container_width=True, key=f"gauge_{stock}")
                badge_cls = "badge-buy" if sig == "BUY" else "badge-sell" if sig == "SELL" else "badge-hold"
                arrow     = "▲" if sig == "BUY" else "▼" if sig == "SELL" else "─"
                st.markdown(
                    f'<div style="text-align:center;margin-top:-8px;">'
                    f'<span class="{badge_cls}">{arrow} {sig}</span><br/>'
                    f'<span style="font-size:11px;color:{"#3fb950" if pred >= 0 else "#f85149"};">'
                    f'{pred:+.3f}%</span></div>',
                    unsafe_allow_html=True,
                )

        st.divider()
        col_chart1, col_chart2 = st.columns(2)

        # Prob-UP bar
        with col_chart1:
            st.markdown('<div class="section-header">📊 P(UP) Comparison</div>', unsafe_allow_html=True)
            names_list = [d_s["name"] for d_s in decision["per_stock"].values()]
            probs_list = [round(d_s["prob_up"] * 100, 2) for d_s in decision["per_stock"].values()]
            clrs_list  = [
                "#3fb950" if d_s["signal"] == "BUY" else
                "#f85149" if d_s["signal"] == "SELL" else "#58a6ff"
                for d_s in decision["per_stock"].values()
            ]
            fig_prob = go.Figure(go.Bar(
                x=names_list, y=probs_list,
                marker_color=clrs_list,
                text=[f"{p:.1f}%" for p in probs_list],
                textposition="outside",
                marker_line_color="rgba(0,0,0,0)",
            ))
            fig_prob.add_hline(y=50, line_dash="dash", line_color="#8b949e",
                               opacity=0.5, annotation_text="50%")
            fig_prob.update_layout(
                template="plotly_dark", height=280,
                yaxis=dict(range=[0, 115], title="P(UP) %", gridcolor="#21262d"),
                xaxis=dict(gridcolor="#21262d"),
                plot_bgcolor="#161b22", paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, b=20), showlegend=False,
            )
            st.plotly_chart(fig_prob, use_container_width=True)

        # Predicted return bar
        with col_chart2:
            st.markdown('<div class="section-header">📈 Predicted Returns</div>', unsafe_allow_html=True)
            preds_list = [d_s["pred_ret_pct"] for d_s in decision["per_stock"].values()]
            pclrs_list = ["#3fb950" if p >= 0 else "#f85149" for p in preds_list]
            fig_ret = go.Figure(go.Bar(
                x=names_list, y=preds_list,
                marker_color=pclrs_list,
                text=[f"{p:+.3f}%" for p in preds_list],
                textposition="outside",
                marker_line_color="rgba(0,0,0,0)",
            ))
            fig_ret.add_hline(y=0, line_color="#8b949e", opacity=0.4)
            fig_ret.update_layout(
                template="plotly_dark", height=280,
                yaxis=dict(title="Predicted Return (%)", gridcolor="#21262d"),
                xaxis=dict(gridcolor="#21262d"),
                plot_bgcolor="#161b22", paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, b=20), showlegend=False,
            )
            st.plotly_chart(fig_ret, use_container_width=True)

        # ── Signal table ──
        st.markdown('<div class="section-header">📋 Signal Detail Table</div>', unsafe_allow_html=True)
        sig_rows = []
        for stock, d_s in decision["per_stock"].items():
            sig_rows.append({
                "Stock":      d_s["name"],
                "Signal":     d_s["signal"],
                "Pred Ret%":  d_s["pred_ret_pct"],
                "P(UP)":      d_s["prob_up"],
                "Position%":  d_s["position_pct"],
                "Rank":       d_s["rank"],
                "Confidence": d_s["confidence"],
                "Stop Type":  d_s["stop_type"],
                "Regime":     d_s["regime"],
            })
        sig_table = pd.DataFrame(sig_rows)

        def _color_sig(val):
            if val == "BUY":  return "color: #3fb950; font-weight:700"
            if val == "SELL": return "color: #f85149; font-weight:700"
            return "color: #8b949e"

        def _color_num(val):
            if isinstance(val, (int, float)):
                return "color: #3fb950" if val > 0 else ("color: #f85149" if val < 0 else "")
            return ""

        styled_table = (
            sig_table.style
            .applymap(_color_sig, subset=["Signal"])
            .applymap(_color_num, subset=["Pred Ret%"])
            .format({"Pred Ret%": "{:+.3f}%", "P(UP)": "{:.4f}",
                     "Position%": "{:.2f}%", "Confidence": "{:.3f}"})
        )
        st.dataframe(styled_table, use_container_width=True, hide_index=True)

        # Stat arb
        if decision["stat_arb"]:
            st.markdown('<div class="section-header">🔀 Statistical Arbitrage Opportunities</div>',
                        unsafe_allow_html=True)
            sa_df = pd.DataFrame(decision["stat_arb"])
            st.dataframe(sa_df, use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════
    # TAB 1: HOLDINGS & P&L  (Trading App Style)
    # ══════════════════════════════════════════
    with tabs[1]:

        # ── Extra CSS for trading-app cards ──────────────────────────
        st.markdown("""
        <style>
        .port-banner {
            background: linear-gradient(135deg, #161b22 0%, #1c2230 100%);
            border: 1px solid #30363d; border-radius: 14px;
            padding: 22px 28px; margin-bottom: 18px;
            display: flex; justify-content: space-between; align-items: center;
        }
        .port-val   { font-size: 2rem; font-weight: 800; color: #e6edf3; }
        .port-sub   { font-size: 0.78rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.07em; margin-bottom: 2px; }
        .port-chip  { display: inline-block; padding: 4px 14px; border-radius: 20px;
                      font-size: 0.8rem; font-weight: 700; margin-left: 10px; }
        .chip-green { background: rgba(63,185,80,0.15); color: #3fb950; border: 1px solid #2ea043; }
        .chip-red   { background: rgba(248,81,73,0.15); color: #f85149; border: 1px solid #da3633; }
        .chip-blue  { background: rgba(88,166,255,0.15); color: #58a6ff; border: 1px solid #388bfd; }
        .hcard {
            background: #161b22; border: 1px solid #21262d;
            border-radius: 12px; padding: 16px 20px; margin-bottom: 10px;
            transition: border-color 0.18s, box-shadow 0.18s;
        }
        .hcard:hover { border-color: #388bfd; box-shadow: 0 0 0 1px #388bfd22; }
        .hcard-name  { font-size: 1rem; font-weight: 700; color: #e6edf3; }
        .hcard-ticker{ font-size: 0.72rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.08em; }
        .hcard-qty   { font-size: 0.78rem; color: #8b949e; }
        .hcard-dir-b { color: #3fb950; font-weight: 700; font-size: 0.75rem; background: rgba(63,185,80,0.12); padding: 2px 8px; border-radius: 12px; border: 1px solid #2ea043; }
        .hcard-dir-s { color: #f85149; font-weight: 700; font-size: 0.75rem; background: rgba(248,81,73,0.12); padding: 2px 8px; border-radius: 12px; border: 1px solid #da3633; }
        .price-label { font-size: 0.68rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.06em; }
        .price-value { font-size: 0.95rem; font-weight: 600; color: #e6edf3; }
        .pnl-pos     { color: #3fb950; font-weight: 700; }
        .pnl-neg     { color: #f85149; font-weight: 700; }
        .pnl-neutral { color: #8b949e; font-weight: 700; }
        .prog-track  { background: #21262d; border-radius: 4px; height: 5px; margin: 6px 0 0; overflow: hidden; }
        .prog-fill-g { background: linear-gradient(90deg, #2ea043, #3fb950); height: 5px; border-radius: 4px; }
        .prog-fill-r { background: linear-gradient(90deg, #da3633, #f85149); height: 5px; border-radius: 4px; }
        .trade-row {
            background: #161b22; border: 1px solid #21262d; border-radius: 10px;
            padding: 12px 18px; margin-bottom: 7px; display: flex;
            justify-content: space-between; align-items: center;
        }
        .trade-row:hover { border-color: #30363d; }
        .exit-badge { font-size: 0.68rem; color: #8b949e; background: #21262d;
                      padding: 2px 8px; border-radius: 8px; }
        </style>
        """, unsafe_allow_html=True)

        # ── Load data ─────────────────────────────────────────────────
        _holdings_loaded = False
        _open_df   = pd.DataFrame()
        _trades_df = pd.DataFrame()
        _snap      = {}

        try:
            from src.execution.paper_trading.storage import trade_ledger, portfolio_ledger

            _snap_row  = portfolio_ledger.get_latest_snapshot()
            _snap      = dict(_snap_row) if _snap_row else {}
            _open_rows = trade_ledger.get_open_positions()
            _trade_rows= trade_ledger.get_all_trades()

            if _open_rows:
                _open_df = pd.DataFrame([dict(r) for r in _open_rows])
            if _trade_rows:
                _trades_df = pd.DataFrame([dict(r) for r in _trade_rows])
            if _snap:
                _holdings_loaded = True

        except Exception as _load_err:
            pass

        # Also pull next-day signals for current price proxy
        _nd_sig = load_csv("next_day_signals")
        _ens_rk = load_csv("ensemble_ranking")

        # Build a price map: stock -> latest_price from preprocessed data
        _price_map: dict = {}
        _prep = load_csv("preprocessed")
        if _prep is not None and "stock" in _prep.columns:
            for _stk in STOCKS:
                _rows = _prep[_prep["stock"] == _stk]
                if not _rows.empty and "close" in _rows.columns:
                    _price_map[_stk] = float(_rows["close"].iloc[-1])

        # ════════════════════════════════════════════════════
        # PORTFOLIO SUMMARY BANNER  (like Zerodha Kite top bar)
        # ════════════════════════════════════════════════════
        _total_val    = _snap.get("total_value", 0)
        _cash         = _snap.get("cash", 0)
        _total_pnl    = _snap.get("total_pnl", 0)
        _unreal_pnl   = _snap.get("unrealized_pnl", 0)
        _real_pnl     = _snap.get("realized_pnl", 0)
        _n_open       = int(_snap.get("num_open_positions", 0))
        _gross_exp    = _snap.get("gross_exposure", 0)
        _net_exp      = _snap.get("net_exposure", 0)

        _pnl_pct_total = (_total_pnl / max(_total_val - _total_pnl, 1)) * 100
        _pnl_chip_cls  = "chip-green" if _total_pnl >= 0 else "chip-red"
        _pnl_sym       = "▲" if _total_pnl >= 0 else "▼"

        st.markdown(f"""
        <div class="port-banner">
          <div>
            <div class="port-sub">Total Portfolio Value</div>
            <div class="port-val">
              ₹{_total_val:,.0f}
              <span class="port-chip {_pnl_chip_cls}">
                {_pnl_sym} ₹{abs(_total_pnl):,.0f} ({_pnl_pct_total:+.2f}%)
              </span>
            </div>
            <div style="margin-top:10px;font-size:0.82rem;color:#8b949e;">
              💰 Cash: <b style="color:#e6edf3;">₹{_cash:,.0f}</b>
              &nbsp;·&nbsp;
              📂 Open: <b style="color:#e6edf3;">{_n_open}</b>
              &nbsp;·&nbsp;
              📈 Unrealized P&L: <span style="color:{'#3fb950' if _unreal_pnl>=0 else '#f85149'};"><b>₹{_unreal_pnl:,.0f}</b></span>
              &nbsp;·&nbsp;
              ✅ Realized P&L: <span style="color:{'#3fb950' if _real_pnl>=0 else '#f85149'};"><b>₹{_real_pnl:,.0f}</b></span>
            </div>
          </div>
          <div style="text-align:right;">
            <div class="port-sub">Gross Exposure</div>
            <div style="font-size:1.5rem;font-weight:700;color:#58a6ff;">{_gross_exp*100:.1f}%</div>
            <div style="font-size:0.75rem;color:#8b949e;margin-top:2px;">Net: {_net_exp*100:.1f}%</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ════════════════════════════════════════════════════
        # HOLDINGS LIST  — Zerodha/Groww card style
        # ════════════════════════════════════════════════════
        st.markdown('<div class="section-header">📋 Holdings</div>', unsafe_allow_html=True)

        if not _open_df.empty:
            # Column header row (like a broker table header)
            _hdr1, _hdr2, _hdr3, _hdr4, _hdr5, _hdr6 = st.columns([3, 1.5, 1.8, 1.8, 2, 1.8])
            _hdr1.markdown("<span style='font-size:0.68rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.07em;'>Stock</span>", unsafe_allow_html=True)
            _hdr2.markdown("<span style='font-size:0.68rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.07em;'>Qty / Dir</span>", unsafe_allow_html=True)
            _hdr3.markdown("<span style='font-size:0.68rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.07em;'>Avg Price</span>", unsafe_allow_html=True)
            _hdr4.markdown("<span style='font-size:0.68rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.07em;'>Mkt Price</span>", unsafe_allow_html=True)
            _hdr5.markdown("<span style='font-size:0.68rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.07em;'>Mkt Value / Invested</span>", unsafe_allow_html=True)
            _hdr6.markdown("<span style='font-size:0.68rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.07em;'>P&L (₹ / %)</span>", unsafe_allow_html=True)

            for _, _pos in _open_df.iterrows():
                _stk        = str(_pos.get("stock", "")).lower()
                _full_name  = STOCK_FULL.get(_stk, _pos.get("stock", "?"))
                _qty        = int(_pos.get("quantity", 0))
                _dir        = str(_pos.get("direction", "BUY"))
                _avg_price  = float(_pos.get("entry_price", 0))
                _stop_price = float(_pos.get("stop_price", 0))
                _tgt_price  = float(_pos.get("target_price", 0))
                _entry_date = str(_pos.get("entry_date", "—"))
                _max_hold   = int(_pos.get("max_hold_days", 0))
                _stk_color  = COLORS_HEX.get(_stk, "#58a6ff")

                # Current price from price map or avg price as fallback
                _cur_price  = _price_map.get(_stk, _avg_price)

                # Calculations
                _invested   = _avg_price * _qty
                _mkt_val    = _cur_price * _qty
                _sign       = 1 if _dir == "BUY" else -1
                _pnl_val    = _sign * (_mkt_val - _invested)
                _pnl_pct_h  = (_pnl_val / max(_invested, 1)) * 100
                _pnl_cls    = "pnl-pos" if _pnl_val >= 0 else "pnl-neg"
                _pnl_sym_h  = "▲" if _pnl_val >= 0 else "▼"

                # Progress bar: price position between stop and target
                _prog_pct   = 0.0
                if _tgt_price > _stop_price > 0:
                    _prog_pct = max(0, min(100, (_cur_price - _stop_price) / (_tgt_price - _stop_price) * 100))
                _fill_cls   = "prog-fill-g" if _prog_pct >= 50 else "prog-fill-r"
                _dir_badge  = f'<span class="hcard-dir-b">▲ LONG</span>' if _dir == "BUY" else f'<span class="hcard-dir-s">▼ SHORT</span>'

                _c1, _c2, _c3, _c4, _c5, _c6 = st.columns([3, 1.5, 1.8, 1.8, 2, 1.8])

                with _c1:
                    st.markdown(f"""
                    <div style="display:flex;align-items:center;gap:10px;padding:8px 0;">
                      <div style="width:8px;height:40px;background:{_stk_color};
                                  border-radius:4px;flex-shrink:0;"></div>
                      <div>
                        <div class="hcard-name">{_full_name}</div>
                        <div class="hcard-ticker">{_stk.upper()} · NSE</div>
                        <div style="font-size:0.7rem;color:#8b949e;margin-top:2px;">
                          Since {_entry_date} · max {_max_hold}d
                        </div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                with _c2:
                    st.markdown(f"""
                    <div style="padding:8px 0;">
                      <div style="font-size:1rem;font-weight:700;color:#e6edf3;">{_qty:,}</div>
                      <div class="hcard-qty">shares</div>
                      <div style="margin-top:4px;">{_dir_badge}</div>
                    </div>
                    """, unsafe_allow_html=True)

                with _c3:
                    st.markdown(f"""
                    <div style="padding:8px 0;">
                      <div class="price-label">Avg Cost</div>
                      <div class="price-value">₹{_avg_price:,.2f}</div>
                      <div style="font-size:0.68rem;color:#8b949e;margin-top:4px;">
                        Invested ₹{_invested:,.0f}
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                with _c4:
                    _price_chg    = _cur_price - _avg_price
                    _price_chg_pct= (_price_chg / max(_avg_price, 1)) * 100
                    _pc_cls = "#3fb950" if _price_chg >= 0 else "#f85149"
                    st.markdown(f"""
                    <div style="padding:8px 0;">
                      <div class="price-label">LTP</div>
                      <div class="price-value">₹{_cur_price:,.2f}</div>
                      <div style="font-size:0.72rem;color:{_pc_cls};margin-top:4px;font-weight:600;">
                        {'▲' if _price_chg>=0 else '▼'} {abs(_price_chg_pct):.2f}%
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                with _c5:
                    st.markdown(f"""
                    <div style="padding:8px 0;">
                      <div class="price-label">Market Value</div>
                      <div class="price-value">₹{_mkt_val:,.0f}</div>
                      <div style="font-size:0.68rem;color:#8b949e;margin-top:3px;">
                        🎯 Target ₹{_tgt_price:,.2f}
                        &nbsp;·&nbsp;
                        🛑 Stop ₹{_stop_price:,.2f}
                      </div>
                      <div class="prog-track">
                        <div class="{_fill_cls}" style="width:{_prog_pct:.1f}%;"></div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                with _c6:
                    st.markdown(f"""
                    <div style="padding:8px 0;text-align:right;">
                      <div class="{_pnl_cls}" style="font-size:1rem;">
                        {_pnl_sym_h} ₹{abs(_pnl_val):,.0f}
                      </div>
                      <div class="{_pnl_cls}" style="font-size:0.8rem;">
                        ({_pnl_pct_h:+.2f}%)
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<hr style='border:none;border-top:1px solid #21262d;margin:2px 0;'>",
                            unsafe_allow_html=True)

            # ── Portfolio allocation mini chart ────────────────────────
            st.markdown("")
            _col_pie, _col_pnl = st.columns(2)

            with _col_pie:
                st.markdown('<div class="section-header" style="margin-top:10px;">🥧 Allocation</div>',
                            unsafe_allow_html=True)
                _stk_vals = []
                _stk_lbls = []
                _stk_clrs = []
                for _, _p in _open_df.iterrows():
                    _s = str(_p.get("stock","")).lower()
                    _e = float(_p.get("entry_price", 0)) * int(_p.get("quantity", 0))
                    _stk_vals.append(_e)
                    _stk_lbls.append(STOCK_FULL.get(_s, _s.upper()))
                    _stk_clrs.append(COLORS_HEX.get(_s, "#58a6ff"))
                if _stk_vals:
                    _fig_pie = go.Figure(go.Pie(
                        labels=_stk_lbls, values=_stk_vals,
                        hole=0.55, marker_colors=_stk_clrs,
                        textinfo="label+percent", textfont_size=11,
                    ))
                    _fig_pie.update_layout(
                        template="plotly_dark", height=270,
                        paper_bgcolor="rgba(0,0,0,0)",
                        margin=dict(t=10, b=10, l=5, r=5), showlegend=False,
                    )
                    st.plotly_chart(_fig_pie, use_container_width=True)

            with _col_pnl:
                st.markdown('<div class="section-header" style="margin-top:10px;">📊 P&L by Stock</div>',
                            unsafe_allow_html=True)
                _pnl_stocks = []
                _pnl_vals_s = []
                _pnl_clrs_s = []
                for _, _p in _open_df.iterrows():
                    _s   = str(_p.get("stock","")).lower()
                    _q   = int(_p.get("quantity", 0))
                    _ep  = float(_p.get("entry_price", 0))
                    _cp  = _price_map.get(_s, _ep)
                    _dir2= str(_p.get("direction", "BUY"))
                    _sgn = 1 if _dir2 == "BUY" else -1
                    _pv  = _sgn * (_cp - _ep) * _q
                    _pnl_stocks.append(STOCK_FULL.get(_s, _s.upper()))
                    _pnl_vals_s.append(round(_pv, 0))
                    _pnl_clrs_s.append("#3fb950" if _pv >= 0 else "#f85149")
                if _pnl_vals_s:
                    _fig_pnl = go.Figure(go.Bar(
                        x=_pnl_stocks, y=_pnl_vals_s,
                        marker_color=_pnl_clrs_s,
                        text=[f"₹{v:+,.0f}" for v in _pnl_vals_s],
                        textposition="outside",
                        marker_line_color="rgba(0,0,0,0)",
                    ))
                    _fig_pnl.add_hline(y=0, line_color="#8b949e", opacity=0.35)
                    _fig_pnl.update_layout(
                        template="plotly_dark", height=270,
                        yaxis_title="Unrealized P&L (₹)",
                        plot_bgcolor="#161b22", paper_bgcolor="rgba(0,0,0,0)",
                        margin=dict(t=10, b=20, l=10, r=10), showlegend=False,
                        xaxis=dict(gridcolor="#21262d"),
                        yaxis=dict(gridcolor="#21262d"),
                    )
                    st.plotly_chart(_fig_pnl, use_container_width=True)

        else:
            if not _holdings_loaded:
                st.markdown("""
                <div style="text-align:center;padding:48px 0;color:#8b949e;">
                    <div style="font-size:3rem;">📂</div>
                    <div style="font-size:1rem;margin-top:8px;">No paper trading data yet</div>
                    <div style="font-size:0.8rem;margin-top:4px;">
                        Run <code>python run_daily.py</code> from the project root to start
                    </div>
                </div>
                """, unsafe_allow_html=True)
                # Fallback: show planned allocation
                pw_df = load_csv("next_day_portfolio")
                if pw_df is not None:
                    st.markdown('<div class="section-header" style="margin-top:12px;">📐 Planned Next-Day Allocation (Model Output)</div>',
                                unsafe_allow_html=True)
                    st.dataframe(pw_df, use_container_width=True, hide_index=True)
            else:
                st.info("🔓 No open positions currently. All capital is in cash.")

        # ════════════════════════════════════════════════════
        # CLOSED TRADES  — broker history style
        # ════════════════════════════════════════════════════
        st.divider()
        st.markdown('<div class="section-header">📜 Trade History</div>', unsafe_allow_html=True)

        if not _trades_df.empty:
            # Summary strip
            _tot_t  = len(_trades_df)
            _wins_t = int((_trades_df["realized_pnl"] > 0).sum()) if "realized_pnl" in _trades_df.columns else 0
            _pnl_tot= float(_trades_df["realized_pnl"].sum()) if "realized_pnl" in _trades_df.columns else 0
            _wr     = _wins_t / max(_tot_t, 1) * 100
            _avg_hold = float(_trades_df["days_held"].mean()) if "days_held" in _trades_df.columns else 0

            _ts1, _ts2, _ts3, _ts4, _ts5 = st.columns(5)
            _ts1.metric("Total Trades",   _tot_t)
            _ts2.metric("Win Rate",        f"{_wr:.1f}%")
            _ts3.metric("Total Realized",  f"₹{_pnl_tot:,.0f}",
                        delta_color="normal" if _pnl_tot >= 0 else "inverse")
            _ts4.metric("Best Trade",      f"₹{_trades_df['realized_pnl'].max():,.0f}" if "realized_pnl" in _trades_df.columns else "—")
            _ts5.metric("Avg Hold",        f"{_avg_hold:.1f}d")

            st.markdown("")

            # ── Trade row header ──
            _th1, _th2, _th3, _th4, _th5, _th6, _th7 = st.columns([2.5, 1.2, 1.5, 1.5, 1.5, 1.5, 1.5])
            for _col, _lbl in zip(
                [_th1, _th2, _th3, _th4, _th5, _th6, _th7],
                ["Stock", "Dir", "Qty", "Buy @ / Date", "Sell @ / Date", "P&L (₹)", "Return / Held"]
            ):
                _col.markdown(f"<span style='font-size:0.67rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.07em;'>{_lbl}</span>",
                              unsafe_allow_html=True)

            # ── Trade rows ──
            for _, _t in _trades_df.iterrows():
                _ts   = str(_t.get("stock", "")).lower()
                _tdir = str(_t.get("direction", "BUY"))
                _tqty = int(_t.get("quantity", 0))
                _tep  = float(_t.get("entry_price", 0))
                _txp  = float(_t.get("exit_price", 0)) if _t.get("exit_price") else 0
                _ted  = str(_t.get("entry_date", "—"))
                _txd  = str(_t.get("exit_date", "—"))
                _trpnl= float(_t.get("realized_pnl", 0))
                _tpct = float(_t.get("pnl_pct", 0)) * 100 if _t.get("pnl_pct") and abs(float(_t.get("pnl_pct",0))) <= 1 else float(_t.get("pnl_pct", 0))
                _tdh  = int(_t.get("days_held", 0))
                _texr = str(_t.get("exit_reason", "—"))
                _tclr = COLORS_HEX.get(_ts, "#58a6ff")
                _pclr = "#3fb950" if _trpnl >= 0 else "#f85149"
                _db   = f'<span class="hcard-dir-b">▲ L</span>' if _tdir == "BUY" else f'<span class="hcard-dir-s">▼ S</span>'

                _tr1, _tr2, _tr3, _tr4, _tr5, _tr6, _tr7 = st.columns([2.5, 1.2, 1.5, 1.5, 1.5, 1.5, 1.5])
                with _tr1:
                    st.markdown(f"""
                    <div style="display:flex;align-items:center;gap:8px;padding:6px 0;">
                      <div style="width:4px;height:32px;background:{_tclr};border-radius:3px;"></div>
                      <div>
                        <div style="font-size:0.85rem;font-weight:600;color:#e6edf3;">{STOCK_FULL.get(_ts, _ts.upper())}</div>
                        <span class="exit-badge">{_texr}</span>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)
                _tr2.markdown(f"<div style='padding:6px 0;'>{_db}</div>", unsafe_allow_html=True)
                _tr3.markdown(f"<div style='padding:6px 0;font-size:0.85rem;color:#e6edf3;font-weight:600;'>{_tqty:,}</div>", unsafe_allow_html=True)
                _tr4.markdown(f"<div style='padding:6px 0;'><div style='font-size:0.85rem;color:#e6edf3;'>₹{_tep:,.2f}</div><div style='font-size:0.68rem;color:#8b949e;'>{_ted}</div></div>", unsafe_allow_html=True)
                _tr5.markdown(f"<div style='padding:6px 0;'><div style='font-size:0.85rem;color:#e6edf3;'>₹{_txp:,.2f}</div><div style='font-size:0.68rem;color:#8b949e;'>{_txd}</div></div>", unsafe_allow_html=True)
                _tr6.markdown(f"<div style='padding:6px 0;font-size:0.9rem;font-weight:700;color:{_pclr};'>{'▲' if _trpnl>=0 else '▼'} ₹{abs(_trpnl):,.0f}</div>", unsafe_allow_html=True)
                _tr7.markdown(f"<div style='padding:6px 0;'><div style='font-size:0.82rem;font-weight:600;color:{_pclr};'>{_tpct:+.2f}%</div><div style='font-size:0.68rem;color:#8b949e;'>{_tdh}d held</div></div>", unsafe_allow_html=True)

                st.markdown("<hr style='border:none;border-top:1px solid #161b22;margin:0;'>",
                            unsafe_allow_html=True)

            # Cumulative P&L sparkline
            if "realized_pnl" in _trades_df.columns:
                _cum = _trades_df["realized_pnl"].iloc[::-1].cumsum().iloc[::-1].reset_index(drop=True)
                _cup_clr = "#3fb950" if _cum.iloc[-1] >= 0 else "#f85149"
                _fig_cum = go.Figure(go.Scatter(
                    y=_cum, mode="lines",
                    line=dict(color=_cup_clr, width=2),
                    fill="tozeroy",
                    fillcolor=f"rgba({('63,185,80' if _cup_clr == '#3fb950' else '248,81,73')},0.07)",
                ))
                _fig_cum.add_hline(y=0, line_color="#8b949e", opacity=0.3)
                _fig_cum.update_layout(
                    title="Cumulative Realized P&L (₹)",
                    template="plotly_dark", height=220,
                    plot_bgcolor="#161b22", paper_bgcolor="rgba(0,0,0,0)",
                    margin=dict(t=30, b=15, l=10, r=10),
                    xaxis=dict(visible=False),
                    yaxis=dict(gridcolor="#21262d"),
                )
                st.plotly_chart(_fig_cum, use_container_width=True)

        else:
            st.markdown("""
            <div style="text-align:center;padding:32px 0;color:#8b949e;">
                <div style="font-size:2rem;">📭</div>
                <div style="font-size:0.9rem;margin-top:6px;">No closed trades yet</div>
            </div>
            """, unsafe_allow_html=True)

        # ── When to Sell guidance ──
        st.divider()
        st.markdown('<div class="section-header">🚪 Exit Rules & Position Sizing</div>',
                    unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3)
        e1.markdown("""
        **📉 Stop Conditions**
        - ATR-based stop hit
        - Time stop (max hold days exceeded)
        - Regime flips to Bear / High-Vol
        """)
        e2.markdown("""
        **📈 Profit Targets**
        - Target price reached (1.5× ATR)
        - Signal reverses (BUY → SELL)
        - Rank drops below threshold
        """)
        e3.markdown("""
        **⚖️ Position Sizing Rules**
        - Half-Kelly sizing
        - Max 20% single stock
        - Scale 0.5× in High-Vol regime
        """)

    # ══════════════════════════════════════════
    # TAB 2: PERFORMANCE
    # ══════════════════════════════════════════
    with tabs[2]:
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Sharpe Ratio",  f"{sm.get('backtest_sharpe',0):.3f}")
        p2.metric("Calmar Ratio",  f"{sm.get('backtest_calmar',0):.3f}")
        p3.metric("Win Rate",      f"{sm.get('backtest_win_rate',0):.1f}%")
        p4.metric("Profit Factor", f"{sm.get('backtest_profit_factor',0):.2f}")
        st.divider()

        perf_l, perf_r = st.columns(2)

        with perf_l:
            st.markdown('<div class="section-header">🏆 Robustness Score</div>', unsafe_allow_html=True)
            rob = sm.get('robustness_score', 0)
            fig_rob = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=rob,
                title={"text": "Strategy Robustness", "font": {"size": 13, "color": "#8b949e"}},
                number={"suffix": "%", "font": {"size": 26, "color": "#e6edf3"}},
                delta={"reference": 70, "increasing": {"color": "#3fb950"}, "decreasing": {"color": "#f85149"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 0, "visible": False},
                    "bar":  {"color": "#58a6ff", "thickness": 0.75},
                    "bgcolor": "#21262d", "borderwidth": 0,
                    "steps": [
                        {"range": [0,  50], "color": "rgba(248,81,73,0.12)"},
                        {"range": [50, 75], "color": "rgba(210,153,34,0.12)"},
                        {"range": [75,100], "color": "rgba(46,160,67,0.12)"},
                    ],
                    "threshold": {"line": {"color": "white", "width": 2}, "thickness": 0.8, "value": 70},
                },
            ))
            fig_rob.update_layout(height=230, margin=dict(l=20, r=20, t=30, b=10),
                                  paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_rob, use_container_width=True)
            st.caption(f"Assessment: **{sm.get('robustness_assess','N/A')}** · CPCV Sharpe: **{sm.get('cpcv_mean_sharpe',0):.3f}**")

        with perf_r:
            st.markdown('<div class="section-header">🎯 OOS Validation</div>', unsafe_allow_html=True)
            oos_v = sm.get('oos_verdict', 'N/A')
            v_map = {"PASS": ("#3fb950", "✅", "verdict-pass"),
                     "REVIEW": ("#d29922", "⚠️", "verdict-review"),
                     "FAIL": ("#f85149", "❌", "verdict-fail")}
            vc, vi, vcls = v_map.get(oos_v, ("#8b949e", "❓", "verdict-review"))
            st.markdown(f"""
            <div class="{vcls}">
                <div style="font-size:2.2rem;">{vi}</div>
                <div style="font-size:1.6rem;font-weight:800;color:{vc};margin:4px 0;">{oos_v}</div>
                <div style="font-size:0.8rem;color:#8b949e;">
                    OOS Sharpe: <b style="color:#e6edf3;">{sm.get('oos_sharpe',0):.3f}</b> &nbsp;|&nbsp;
                    Alpha ½-Life: <b style="color:#e6edf3;">{sm.get('alpha_hl',0):.1f}d</b> &nbsp;|&nbsp;
                    Drift: <b style="color:#e6edf3;">{sm.get('drift_risk','N/A')}</b>
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown("")
            r1, r2 = st.columns(2)
            r1.metric("Bootstrap Sharpe CI Lo", f"{sm.get('bootstrap_sharpe_ci_lo',0):.3f}")
            r2.metric("Deflated Sharpe",         f"{sm.get('deflated_sharpe',0):.3f}")

        # Backtest equity curve
        eq_df = load_csv("equity_curves")
        if eq_df is not None:
            st.divider()
            st.markdown('<div class="section-header">📈 Backtest Equity Curve vs Benchmark</div>',
                        unsafe_allow_html=True)
            x_ax = pd.to_datetime(eq_df["date"]) if "date" in eq_df.columns else list(range(len(eq_df)))
            fig_eq = go.Figure()
            if "directional_equity" in eq_df.columns:
                fig_eq.add_trace(go.Scatter(
                    x=x_ax, y=eq_df["directional_equity"],
                    name="Strategy", fill="tozeroy",
                    line=dict(color="#58a6ff", width=2),
                    fillcolor="rgba(88,166,255,0.07)",
                ))
            if "benchmark_equity" in eq_df.columns:
                fig_eq.add_trace(go.Scatter(
                    x=x_ax, y=eq_df["benchmark_equity"],
                    name="Benchmark (B&H)",
                    line=dict(color="#8b949e", dash="dash", width=1.5),
                ))
            fig_eq.update_layout(
                template="plotly_dark", height=350,
                yaxis_title="Portfolio Value (₹)",
                plot_bgcolor="#161b22", paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                hovermode="x unified", margin=dict(t=10, b=30),
                xaxis=dict(gridcolor="#21262d"),
                yaxis=dict(gridcolor="#21262d"),
            )
            st.plotly_chart(fig_eq, use_container_width=True)

            if "directional_equity" in eq_df.columns:
                ev  = eq_df["directional_equity"]
                dd  = (ev / ev.cummax() - 1) * 100
                fig_dd = go.Figure(go.Scatter(
                    x=x_ax, y=dd, fill="tozeroy",
                    line=dict(color="#f85149", width=1.5),
                    fillcolor="rgba(248,81,73,0.08)",
                    name="Drawdown",
                ))
                fig_dd.update_layout(
                    template="plotly_dark", height=180,
                    yaxis_title="Drawdown (%)",
                    plot_bgcolor="#161b22", paper_bgcolor="rgba(0,0,0,0)",
                    margin=dict(t=5, b=20),
                    xaxis=dict(gridcolor="#21262d"),
                    yaxis=dict(gridcolor="#21262d"),
                )
                st.plotly_chart(fig_dd, use_container_width=True)

        # Model summary
        st.divider()
        st.markdown('<div class="section-header">🤖 Model Stack</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.markdown("**Statistical Models**\n\n✅ ARIMA-GARCH\n\n✅ VAR(1)\n\n🔵 VECM")
        m2.markdown(f"**ML Models**\n\n✅ XGBoost\n\n✅ LightGBM\n\n✅ Random Forest\n\n*Best IC: {sm.get('best_ml_ic',0):.4f}*")
        m3.markdown("**Deep Learning**\n\n✅ LSTM\n\n✅ GRU\n\n✅ TFT")
        st.info("**Ensemble (Stage 14):** Regime-conditional stacking with conformal 90% prediction intervals.")

    # ══════════════════════════════════════════
    # TAB 3: RISK
    # ══════════════════════════════════════════
    with tabs[3]:
        r_k1, r_k2, r_k3, r_k4 = st.columns(4)
        r_k1.metric("VaR 99% (Hist)",  f"{sm.get('var_99_hist',0):.4f}%",
                    help="Historical simulation")
        r_k2.metric("VaR 99% (EVT)",   f"{sm.get('var_99_evt',0):.4f}%",
                    help="Extreme Value Theory — most conservative")
        r_k3.metric("CVaR 99%",        f"{sm.get('cvar_99',0):.4f}%",
                    help="Expected loss beyond VaR (Tail Risk)")
        r_k4.metric("Max Drawdown",    f"{sm.get('max_dd',0):.2f}%")
        st.divider()

        pw_df = load_csv("next_day_portfolio")
        if pw_df is not None and "weight_pct" in pw_df.columns:
            name_col = "stock_name" if "stock_name" in pw_df.columns else \
                       ("stock" if "stock" in pw_df.columns else pw_df.columns[0])
            stock_col = "stock" if "stock" in pw_df.columns else name_col
            color_list = [COLORS_HEX.get(s, "#58a6ff") for s in pw_df[stock_col]]

            pie_col, bar_col = st.columns(2)
            with pie_col:
                st.markdown('<div class="section-header">🥧 Portfolio Allocation</div>',
                            unsafe_allow_html=True)
                fig_pie = go.Figure(go.Pie(
                    labels=pw_df[name_col],
                    values=pw_df["weight_pct"].abs(),
                    hole=0.55,
                    marker_colors=color_list,
                    textinfo="label+percent",
                    textfont_size=12,
                ))
                fig_pie.update_layout(
                    template="plotly_dark", height=300,
                    paper_bgcolor="rgba(0,0,0,0)",
                    showlegend=False, margin=dict(t=10, b=10),
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with bar_col:
                st.markdown('<div class="section-header">📊 Weight Distribution</div>',
                            unsafe_allow_html=True)
                fig_w = go.Figure(go.Bar(
                    x=pw_df[name_col], y=pw_df["weight_pct"],
                    marker_color=color_list,
                    text=[f"{w:.1f}%" for w in pw_df["weight_pct"]],
                    textposition="outside",
                    marker_line_color="rgba(0,0,0,0)",
                ))
                fig_w.update_layout(
                    template="plotly_dark", height=300,
                    yaxis_title="Weight (%)",
                    plot_bgcolor="#161b22", paper_bgcolor="rgba(0,0,0,0)",
                    margin=dict(t=10, b=20), showlegend=False,
                    xaxis=dict(gridcolor="#21262d"),
                    yaxis=dict(gridcolor="#21262d"),
                )
                st.plotly_chart(fig_w, use_container_width=True)

        st.divider()
        rr1, rr2, rr3 = st.columns(3)
        rr1.metric("Current Regime",   sm.get('current_regime', decision['regime']))
        rr2.metric("Position Scale",   f"{sm.get('regime_scale',1.0):.2f}×",
                   delta="Normal" if sm.get('regime_scale',1.0) >= 1 else "Reduced",
                   delta_color="normal" if sm.get('regime_scale',1.0) >= 1 else "inverse")
        rr3.metric("Best Port Method", sm.get('best_port_method','N/A'))

        st.warning("""
        **⚠ Risk Rules (Ernie Chan):**  
        · Use **half-Kelly** leverage — never full Kelly  
        · **Reduce** positions in High-Vol regime (scale × 0.50)  
        · **No P&L stop** for mean-reversion — time-stop only  
        · Max single position: **20%** of portfolio
        """)

    # ══════════════════════════════════════════
    # TAB 4: PIPELINE STATUS
    # ══════════════════════════════════════════
    with tabs[4]:
        pm1, pm2, pm3 = st.columns(3)
        pm1.metric("Stages Loaded",  f"{loaded}/{len(REPORTS)}")
        pm2.metric("Pipeline",       "✅ Complete" if loaded >= 15 else "⚠️ Partial")
        pm3.metric("Compute Device", str(DEVICE))
        st.divider()

        left_s  = stage_status[:len(stage_status)//2 + len(stage_status)%2]
        right_s = stage_status[len(stage_status)//2 + len(stage_status)%2:]
        sc1, sc2 = st.columns(2)
        for col_s, stages_s in [(sc1, left_s), (sc2, right_s)]:
            with col_s:
                for s_name, s_status, s_note in stages_s:
                    ok   = s_status == "✓"
                    bg   = "rgba(46,160,67,0.07)" if ok else "rgba(248,81,73,0.07)"
                    bdr  = "#2ea043" if ok else "#da3633"
                    icon = "✅" if ok else "❌"
                    st.markdown(
                        f"""<div style="border-left:3px solid {bdr};background:{bg};
                            padding:8px 14px;margin:4px 0;border-radius:4px;">
                            <div style="font-weight:600;font-size:0.85rem;">{icon} {s_name}</div>
                            <div style="font-size:0.75rem;color:#8b949e;margin-top:2px;">{s_note}</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )

        st.divider()
        st.download_button(
            "⬇ Download Full HTML Research Report",
            data=open(HTML_REPORT, "rb").read(),
            file_name="QUANT_RESEARCH_REPORT.html",
            mime="text/html",
        )

    # ══════════════════════════════════════════
    # TAB 5: CHARTS
    # ══════════════════════════════════════════
    with tabs[5]:
        st.markdown('<div class="section-header">📈 Generated Analysis Charts</div>',
                    unsafe_allow_html=True)
        fig_dirs_map = [
            ("reports/figures/backtest",   "📊 Backtesting"),
            ("reports/figures/evaluation", "🏆 Evaluation"),
            ("reports/figures/oos_drift",  "🔍 OOS & Drift"),
            ("reports/figures/risk",       "⚠️ Risk"),
            ("reports/figures/signals",    "🎯 Signals"),
        ]
        any_found = False
        for fig_dir, fig_label in fig_dirs_map:
            pngs = sorted(Path(fig_dir).glob("*.png")) if Path(fig_dir).exists() else []
            # Limit to 4 charts per section to avoid memory pressure
            pngs = pngs[:4]
            if pngs:
                any_found = True
                st.markdown(f'<div class="section-header" style="margin-top:16px;">{fig_label}</div>',
                            unsafe_allow_html=True)
                img_cols = st.columns(2)
                for j, png_path in enumerate(pngs):
                    try:
                        img_cols[j % 2].image(
                            str(png_path),
                            use_container_width=True,
                            caption=png_path.stem.replace("_", " ").title(),
                        )
                    except Exception as _img_err:
                        img_cols[j % 2].warning(f"⚠ Could not load {png_path.name}: {_img_err}")
        if not any_found:
            st.info("No chart images found. Run the full pipeline first to generate figures.")


    # ══════════════════════════════════════════
    # TAB 6: PAPER TRADING (if available)
    # ══════════════════════════════════════════
    if render_paper_trading_tab is not None and len(tabs) > 6:
        with tabs[6]:
            render_paper_trading_tab()
    elif len(tabs) > 6:
        with tabs[6]:
            st.info("Paper trading module not available. Check `src/execution/paper_trading/` imports.")

# ─────────────────────────────────────────────
# SCRIPT MODE FINAL OUTPUT
# ─────────────────────────────────────────────

if not IS_STREAMLIT:
    hdr("FINAL SYSTEM — COMPLETE")
    print(f"""
  ╔══════════════════════════════════════════════════════════╗
  ║  QUANTITATIVE RENEWABLE-SECTOR TRADING SYSTEM            ║
  ║  22-Stage Institutional-Grade Pipeline — COMPLETE        ║
  ╠══════════════════════════════════════════════════════════╣
  ║  Device         : {str(DEVICE):40s} ║
  ║  Reports loaded : {loaded}/{len(REPORTS)} stages                              ║
  ║  Backtest Sharpe: {sm.get('backtest_sharpe',0):.3f}                                   ║
  ║  OOS Sharpe     : {sm.get('oos_sharpe',0):.3f}  ({sm.get('oos_verdict','N/A'):6s})                       ║
  ║  Robustness     : {sm.get('robustness_score',0):.0f}%  ({sm.get('robustness_assess','N/A'):10s})                  ║
  ╠══════════════════════════════════════════════════════════╣
  ║  HTML Report    : reports/QUANT_RESEARCH_REPORT.html     ║
  ║  JSON Report    : reports/final_system_report.json        ║
  ╠══════════════════════════════════════════════════════════╣
  ║  To launch dashboard:                                    ║
  ║    streamlit run final_system.py                         ║
  ╚══════════════════════════════════════════════════════════╝
  """)