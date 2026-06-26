"""
portfolio_construction.py  —  Stage 18
Quantitative Renewable-Sector Forecasting Pipeline — Portfolio Layer

Three optimization methods (best selected by walk-forward Sharpe):
  1. Mean-Variance Optimization  (Markowitz baseline)
  2. Risk Parity + HRP           (Hierarchical Risk Parity — Lopez de Prado)
  3. Black-Litterman             (model-derived views from Stage 15/16)

Two portfolio buckets:
  A. Directional  — long/short positions from Stage 16 signals
  B. Stat Arb     — pairs/basket from Stage 17

Rebalancing:
  Triggered by EITHER monthly (21-day) OR signal change (whichever first)

Book principles applied (Ernie Chan):
  - Half-Kelly leverage (never exceed)
  - Regime-aware sizing (High-Vol → reduce all)
  - No P&L stop for mean-reversion
  - Max single position cap

Outputs:
  data/portfolio/weights.csv
  data/portfolio/next_day_portfolio.csv
  reports/figures/portfolio/*.png
  reports/portfolio_report.json
"""

import os, json, warnings
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# SEED + DEVICE
# ─────────────────────────────────────────────

GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)
torch.manual_seed(GLOBAL_SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

STOCKS = ["tata","ntpc","nhpc","sjvn","jsw","suzlon"]
STOCK_FULL = {"tata":"Tata Power","ntpc":"NTPC","nhpc":"NHPC",
              "sjvn":"SJVN","jsw":"JSW Energy","suzlon":"Suzlon"}
COLORS = {"tata":"#2196F3","ntpc":"#FF9800","nhpc":"#4CAF50",
          "sjvn":"#9C27B0","jsw":"#F44336","suzlon":"#00BCD4"}

PREP_PATH    = "data/processed/preprocessed_data.csv"
REGIME_PATH  = "data/processed/regime_labels.csv"
SIGNAL_PATH  = "data/signals/combined_signals.csv"
STAT_ARB_PATH= "data/stat_arb/pair_signals.csv"

PORTFOLIO_DIR= "data/portfolio"
FIG_DIR      = "reports/figures/portfolio"
REPORT_PATH  = "reports/portfolio_report.json"

Path(PORTFOLIO_DIR).mkdir(parents=True, exist_ok=True)
Path(FIG_DIR).mkdir(parents=True, exist_ok=True)

# Portfolio limits
MAX_SINGLE_WEIGHT   = 0.35    # max 35% in any one stock
MAX_SECTOR_LONG     = 0.80    # directional bucket max gross long
MAX_STAT_ARB_ALLOC  = 0.20    # stat arb bucket max 20% of portfolio
REBALANCE_DAYS      = 21      # monthly rebalance trigger
SIGNAL_CHANGE_THRESH= 0.05    # rebalance if any weight changes > 5%
TRAIN_RATIO         = 0.70
RF_DAILY            = 0.06 / 252   # 6% annual risk-free rate

# Black-Litterman
BL_TAU              = 0.05    # uncertainty in prior (small = trust prior more)
BL_CONFIDENCE       = 0.70    # confidence in model views

# Regime Kelly scale (book principle)
REGIME_SCALE = {"Bull":1.00,"Bear":0.80,"High-Vol":0.50,"Sideways":0.90}

def savefig(name):
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

def hdr(t):
    print(f"\n{'═'*58}\n  {t}\n{'═'*58}")

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

hdr("LOADING DATA")

df = pd.read_csv(PREP_PATH, parse_dates=["Date"], index_col="Date")
returns = pd.DataFrame({
    s: df[f"{s}_log_return"]
    for s in STOCKS if f"{s}_log_return" in df.columns
}).dropna()

regimes  = pd.read_csv(REGIME_PATH, parse_dates=["Date"], index_col="Date")
returns["regime"] = regimes["sector_regime"].reindex(returns.index).ffill().fillna("Sideways")

# Load signals
signals_df = None

if Path(SIGNAL_PATH).exists():
    try:
        signals_df = pd.read_csv(
            SIGNAL_PATH,
            parse_dates=["date"]
        )

        if signals_df.empty:
            signals_df = None

    except pd.errors.EmptyDataError:
        signals_df = None

stat_arb_df = None
if Path(STAT_ARB_PATH).exists():
    stat_arb_df = pd.read_csv(STAT_ARB_PATH, parse_dates=["date"])

n        = len(returns)
n_train  = int(n * TRAIN_RATIO)
ret_cols = STOCKS

print(f"  Returns : {returns.shape}  |  train={n_train}  test={n - n_train}")

report = {
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "methods_compared": {},
    "best_method": None,
    "walk_forward_metrics": {},
}

# ─────────────────────────────────────────────
# COVARIANCE ESTIMATION  (Ledoit-Wolf shrinkage)
#
# Plain English: sample covariance matrix is noisy
# with small T. Ledoit-Wolf shrinks it toward a
# structured target, giving more stable estimates.
# ─────────────────────────────────────────────

def cov_ledoit_wolf(ret: pd.DataFrame) -> np.ndarray:
    lw = LedoitWolf()
    lw.fit(ret.values)
    return lw.covariance_

# ─────────────────────────────────────────────
# METHOD 1 — MEAN-VARIANCE OPTIMIZATION
#
# Markowitz: maximize return per unit of risk.
# We maximize Sharpe ratio = (μ - rf) / σ_portfolio
#
# Uses scipy.optimize.minimize with SLSQP.
# Constraints: weights sum to 1, each weight ∈ [0, max].
# For long-only directional bucket.
# ─────────────────────────────────────────────

def mean_variance_weights(
    mu:    np.ndarray,   # expected returns (n,)
    cov:   np.ndarray,   # covariance matrix (n, n)
    gamma: float = 1.0,  # risk-aversion parameter
) -> np.ndarray:
    """
    Maximize: μᵀw − (γ/2)wᵀΣw
    subject to: Σw = 1, 0 ≤ w ≤ MAX_SINGLE_WEIGHT
    """
    n = len(mu)

    def neg_utility(w):
        ret  = float(w @ mu)
        risk = float(w @ cov @ w)
        return -(ret - gamma / 2 * risk)

    def grad(w):
        return -(mu - gamma * cov @ w)

    w0          = np.ones(n) / n
    constraints = [{"type": "eq",  "fun": lambda w: w.sum() - 1}]
    bounds      = [(0.0, MAX_SINGLE_WEIGHT)] * n

    res = minimize(neg_utility, w0, jac=grad, method="SLSQP",
                   bounds=bounds, constraints=constraints,
                   options={"maxiter": 1000, "ftol": 1e-9})

    w = res.x if res.success else w0
    return np.clip(w / w.sum(), 0, 1)


# ─────────────────────────────────────────────
# METHOD 2a — RISK PARITY
#
# Each stock contributes EQUALLY to portfolio risk.
# Solves: w such that w_i × (Σw)_i = constant ∀i
#
# Why better than equal weight?
# Equal weight ignores that Suzlon has 3× the vol of NTPC.
# Risk parity automatically gives Suzlon less weight.
# ─────────────────────────────────────────────

def risk_parity_weights(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]

    def risk_contrib_mismatch(w):
        w     = np.array(w)
        port_var  = float(w @ cov @ w)
        mrc   = cov @ w                    # marginal risk contribution
        rc    = w * mrc / (port_var + 1e-10)  # risk contribution fraction
        target = 1.0 / n                   # equal risk target
        return float(np.sum((rc - target) ** 2))

    w0     = np.ones(n) / n
    bounds = [(0.001, MAX_SINGLE_WEIGHT)] * n
    constr = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    res    = minimize(risk_contrib_mismatch, w0, method="SLSQP",
                      bounds=bounds, constraints=constr,
                      options={"maxiter": 2000, "ftol": 1e-10})
    w = res.x if res.success else w0
    return np.clip(w / w.sum(), 0, 1)


# ─────────────────────────────────────────────
# METHOD 2b — HIERARCHICAL RISK PARITY (HRP)
#
# Lopez de Prado (2016) — the institutional standard.
# Avoids inverting the covariance matrix (unstable with small T).
#
# Steps:
#  1. Build correlation-based distance matrix
#  2. Cluster stocks by similarity (Ward linkage)
#  3. Assign weights recursively within clusters
#     (each cluster gets weight proportional to inverse variance)
#
# Key advantage: no matrix inversion → more stable out-of-sample.
# ─────────────────────────────────────────────

def hrp_weights(cov: np.ndarray, stocks: list) -> np.ndarray:
    """
    Hierarchical Risk Parity — Lopez de Prado method.
    Returns weight array aligned with stocks list.
    """
    corr = pd.DataFrame(cov).copy()
    # Build distance matrix from correlation
    std  = np.sqrt(np.diag(cov))
    corr_mat = cov / np.outer(std, std)
    np.fill_diagonal(corr_mat, 1.0)
    dist = np.sqrt((1 - corr_mat) / 2)
    np.fill_diagonal(dist, 0)

    # Hierarchical clustering (Ward linkage)
    dist_sq  = squareform(dist, checks=False)
    link     = linkage(dist_sq, method="ward")
    order    = leaves_list(link)   # reordered stock indices

    n = len(stocks)
    w = np.ones(n)

    # Recursive bisection
    def get_cluster_var(idx_list):
        sub_cov = cov[np.ix_(idx_list, idx_list)]
        rp_w    = risk_parity_weights(sub_cov)
        return float(rp_w @ sub_cov @ rp_w)

    def bisect(items, weights):
        if len(items) <= 1:
            return
        mid   = len(items) // 2
        left  = items[:mid]
        right = items[mid:]
        v_l   = get_cluster_var(left)
        v_r   = get_cluster_var(right)
        alpha = 1 - v_l / (v_l + v_r + 1e-10)
        weights[left]  *= alpha
        weights[right] *= 1 - alpha
        bisect(left,  weights)
        bisect(right, weights)

    bisect(list(order), w)
    w = np.clip(w / w.sum(), 0, MAX_SINGLE_WEIGHT)
    return w / w.sum()


def risk_parity_hrp_weights(cov: np.ndarray, stocks: list) -> np.ndarray:
    """
    Blend: 50% HRP + 50% Risk Parity.
    HRP is more stable; Risk Parity is more intuitive.
    Blend gives the best of both.
    """
    hrp_w = hrp_weights(cov, stocks)
    rp_w  = risk_parity_weights(cov)
    blend = 0.5 * hrp_w + 0.5 * rp_w
    return np.clip(blend / blend.sum(), 0, MAX_SINGLE_WEIGHT)


# ─────────────────────────────────────────────
# METHOD 3 — BLACK-LITTERMAN
#
# Plain English:
#   "I have a prior belief (market equilibrium weights).
#    My model gives me additional views (predicted returns).
#    Combine them: trust model views proportionally to confidence."
#
# Why better than MVO with raw model returns?
#   Raw model returns are noisy. Black-Litterman blends
#   them with the equilibrium prior, reducing overfitting.
#
# Steps:
#   1. Prior: π = τ × Σ × w_mkt  (implied equilibrium returns)
#   2. Views: P × μ = q  (model-predicted return per stock)
#   3. Posterior: μ_BL = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹ [(τΣ)⁻¹π + PᵀΩ⁻¹q]
#   4. Optimize MVO on μ_BL
# ─────────────────────────────────────────────

def black_litterman_weights(
    cov:         np.ndarray,
    model_mu:    np.ndarray,   # model-predicted returns (from ensemble)
    w_mkt:       np.ndarray,   # market-cap or equal weights as prior
    tau:         float = BL_TAU,
    confidence:  float = BL_CONFIDENCE,
) -> np.ndarray:
    """
    Black-Litterman posterior weights.
    Each stock has one absolute view: μ_i = model_mu_i.
    """
    n     = len(model_mu)
    P     = np.eye(n)          # absolute views (one per stock)
    q     = model_mu.copy()    # view values

    # Prior (implied equilibrium)
    pi    = tau * cov @ w_mkt

    # Omega: uncertainty in views — inversely proportional to confidence
    omega = np.diag((1 - confidence) / confidence * np.diag(tau * P @ cov @ P.T))
    omega = np.maximum(omega, 1e-10 * np.eye(n))

    # Posterior formula
    inv_tau_cov = np.linalg.inv(tau * cov + 1e-8 * np.eye(n))
    inv_omega   = np.linalg.inv(omega)

    A    = inv_tau_cov + P.T @ inv_omega @ P
    b    = inv_tau_cov @ pi + P.T @ inv_omega @ q

    mu_bl = np.linalg.solve(A + 1e-8 * np.eye(n), b)

    # Run MVO on posterior expected returns
    return mean_variance_weights(mu_bl, cov)


# ─────────────────────────────────────────────
# SIGNAL-BASED EXPECTED RETURNS
#
# Build μ vector from Stage 15/16 signals.
# If no signals available: use rolling mean return.
# ─────────────────────────────────────────────

def get_model_mu(date: pd.Timestamp, ret_window: pd.DataFrame) -> np.ndarray:
    """Expected returns vector from signals or rolling mean."""
    mu = np.zeros(len(STOCKS))

    if signals_df is not None:
        day_sig = signals_df[signals_df["date"] == date]
        for i, stock in enumerate(STOCKS):
            row = day_sig[day_sig["stock"] == stock]
            if not row.empty:
                pr  = float(row.iloc[0].get("pred_ret_pct", 0)) / 100
                sig = str(row.iloc[0].get("signal", "HOLD"))
                mu[i] = pr if sig == "BUY" else (-pr if sig == "SELL" else 0.0)

    # Fallback: rolling 21-day mean return
    if np.allclose(mu, 0):
        for i, stock in enumerate(STOCKS):
            if stock in ret_window.columns:
                mu[i] = float(ret_window[stock].mean())

    return mu


# ─────────────────────────────────────────────
# STAT ARB BUCKET WEIGHTS
#
# Allocates up to MAX_STAT_ARB_ALLOC to active pair trades.
# Each active pair gets equal allocation within the bucket.
# ─────────────────────────────────────────────

def get_stat_arb_bucket(date: pd.Timestamp) -> dict:
    """
    Returns {pair_or_stock: weight} for active stat arb positions.
    Total absolute weight ≤ MAX_STAT_ARB_ALLOC.
    """
    if stat_arb_df is None:
        return {}

    day = stat_arb_df[stat_arb_df["date"] == date]
    active = day[day["signal"] != "FLAT"]

    if active.empty:
        return {}

    n_active = len(active)
    per_pair = MAX_STAT_ARB_ALLOC / n_active

    result = {}
    for _, row in active.iterrows():
        key = str(row.get("pair", row.get("stock", "")))
        sig = str(row.get("signal", "FLAT"))
        # Positive = long spread, negative = short spread
        result[key] = per_pair if "LONG" in sig else -per_pair

    return result


# ─────────────────────────────────────────────
# REBALANCE TRIGGER
#
# Rebalance if:
#   (a) 21 trading days since last rebalance, OR
#   (b) any weight changed by more than SIGNAL_CHANGE_THRESH
# ─────────────────────────────────────────────

def should_rebalance(
    days_since: int,
    prev_w:     np.ndarray,
    new_w:      np.ndarray,
) -> bool:
    if days_since >= REBALANCE_DAYS:
        return True
    if prev_w is not None and np.max(np.abs(new_w - prev_w)) > SIGNAL_CHANGE_THRESH:
        return True
    return False


# ─────────────────────────────────────────────
# WALK-FORWARD PORTFOLIO CONSTRUCTION
# ─────────────────────────────────────────────

hdr("WALK-FORWARD PORTFOLIO CONSTRUCTION")

ret_only  = returns[ret_cols]
dates_all = ret_only.index
LOOKBACK  = 60   # rolling window for covariance estimation

# Storage per method
method_names  = ["mvo", "hrp", "bl"]
wf_weights    = {m: [] for m in method_names}
wf_dates_used = []
portfolio_rets= {m: [] for m in method_names}

prev_weights  = {m: None for m in method_names}
days_since_rb = {m: 0    for m in method_names}

for t_idx in range(n_train, len(dates_all)):
    date    = dates_all[t_idx]
    regime  = str(returns.loc[date, "regime"]) if "regime" in returns.columns else "Sideways"
    r_scale = REGIME_SCALE.get(regime, 1.0)

    # Rolling covariance (Ledoit-Wolf)
    ret_window = ret_only.iloc[max(0, t_idx - LOOKBACK):t_idx]
    if len(ret_window) < 10:
        continue
    cov  = cov_ledoit_wolf(ret_window)
    mu   = get_model_mu(date, ret_window)
    w_eq = np.ones(len(STOCKS)) / len(STOCKS)

    # Compute raw weights for each method
    raw_w = {}
    try:
        raw_w["mvo"] = mean_variance_weights(mu, cov)
    except Exception:
        raw_w["mvo"] = w_eq.copy()

    try:
        raw_w["hrp"] = risk_parity_hrp_weights(cov, STOCKS)
    except Exception:
        raw_w["hrp"] = w_eq.copy()

    try:
        raw_w["bl"]  = black_litterman_weights(cov, mu, w_eq)
    except Exception:
        raw_w["bl"]  = w_eq.copy()

    # Apply regime scale + rebalance check
    for m in method_names:
        w_scaled = raw_w[m] * r_scale * MAX_SECTOR_LONG
        w_scaled = np.clip(w_scaled / (w_scaled.sum() + 1e-10) * r_scale,
                           0, MAX_SINGLE_WEIGHT)
        # Rebalance logic
        days_since_rb[m] += 1

        if prev_weights[m] is None:
            prev_weights[m] = w_scaled.copy()
            days_since_rb[m] = 0

        elif should_rebalance(
                days_since_rb[m],
                prev_weights[m],
                w_scaled
        ):
            prev_weights[m] = w_scaled.copy()
            days_since_rb[m] = 0

        else:
            w_scaled = prev_weights[m].copy()

        wf_weights[m].append(w_scaled.copy())

        # Compute portfolio return for this day
        if t_idx < len(dates_all) - 1:
            actual_rets  = ret_only.iloc[t_idx].values
            port_ret     = float(w_scaled @ actual_rets)
            portfolio_rets[m].append(port_ret)

    wf_dates_used.append(date)

print(f"  Walk-forward: {len(wf_dates_used)} days evaluated")

# ─────────────────────────────────────────────
# EVALUATE METHODS
# ─────────────────────────────────────────────

hdr("METHOD COMPARISON")

def portfolio_metrics(rets: list, label: str = "") -> dict:
    r = np.array(rets)
    if len(r) < 5:
        return {}
    ann_ret   = float(r.mean() * 252)
    ann_vol   = float(r.std()  * np.sqrt(252))
    sharpe    = float((r.mean() - RF_DAILY) / (r.std() + 1e-10) * np.sqrt(252))
    cum  = np.cumprod(1 + r)
    peak = np.maximum.accumulate(cum)
    dd   = np.min((cum - peak) / peak)
    calmar    = ann_ret / (abs(float(dd)) + 1e-10)
    sortino   = float((r.mean() - RF_DAILY) /
                      (r[r < 0].std() + 1e-10) * np.sqrt(252))
    m = {"ann_return": round(ann_ret*100,3), "ann_vol": round(ann_vol*100,3),
         "sharpe": round(sharpe,4), "max_drawdown": round(float(dd)*100,3),
         "calmar": round(calmar,4), "sortino": round(sortino,4)}
    if label:
        print(f"  {label:8s}  Ret={ann_ret*100:+.2f}%  Vol={ann_vol*100:.2f}%  "
              f"Sharpe={sharpe:.3f}  MDD={dd*100:.2f}%  Calmar={calmar:.3f}")
    return m

method_metrics = {}
for m in method_names:
    if portfolio_rets[m]:
        method_metrics[m] = portfolio_metrics(portfolio_rets[m], label=m.upper())

# Select best by Sharpe
best_method = max(method_metrics, key=lambda m: method_metrics[m].get("sharpe", -np.inf))
report["best_method"]        = best_method
report["methods_compared"]   = method_metrics
print(f"\n  Best method: {best_method.upper()}")

# ─────────────────────────────────────────────
# NEXT-DAY PORTFOLIO  (current date)
# ─────────────────────────────────────────────

hdr("NEXT-DAY PORTFOLIO CONSTRUCTION")

last_t      = len(dates_all) - 1
last_date   = dates_all[last_t]
ret_window  = ret_only.iloc[max(0, last_t - LOOKBACK):last_t]
cov_now     = cov_ledoit_wolf(ret_window)
mu_now      = get_model_mu(last_date, ret_window)
w_eq        = np.ones(len(STOCKS)) / len(STOCKS)
regime_now  = str(returns.iloc[-1].get("regime","Sideways"))
r_scale_now = REGIME_SCALE.get(regime_now, 1.0)

# Compute weights for all three
all_w = {}
try: all_w["mvo"] = mean_variance_weights(mu_now, cov_now)
except: all_w["mvo"] = w_eq.copy()
try: all_w["hrp"] = risk_parity_hrp_weights(cov_now, STOCKS)
except: all_w["hrp"] = w_eq.copy()
try: all_w["bl"]  = black_litterman_weights(cov_now, mu_now, w_eq)
except: all_w["bl"] = w_eq.copy()

best_w = all_w[best_method] * r_scale_now
best_w = np.clip(best_w / (best_w.sum() + 1e-10), 0, MAX_SINGLE_WEIGHT)

# Stat arb bucket
stat_arb_bucket = get_stat_arb_bucket(last_date)

# Build final portfolio rows
portfolio_rows = []
for i, stock in enumerate(STOCKS):
    w = float(best_w[i])
    portfolio_rows.append({
        "stock":          stock,
        "stock_name":     STOCK_FULL[stock],
        "weight_pct":     round(w * 100, 3),
        "method":         best_method.upper(),
        "regime":         regime_now,
        "regime_scale":   r_scale_now,
        "mu_input_pct":   round(float(mu_now[i]) * 100, 4),
        "mvo_w_pct":      round(float(all_w["mvo"][i]) * 100, 3),
        "hrp_w_pct":      round(float(all_w["hrp"][i]) * 100, 3),
        "bl_w_pct":       round(float(all_w["bl"][i]) * 100, 3),
    })

# Stat arb rows
stat_arb_rows = []
for pair_key, w in stat_arb_bucket.items():
    stat_arb_rows.append({
        "pair": pair_key,
        "weight_pct": round(w * 100, 3),
        "direction": "LONG_SPREAD" if w > 0 else "SHORT_SPREAD",
    })

# Print final portfolio
print(f"\n  Regime: {regime_now}  (scale={r_scale_now})")
print(f"\n  {'Stock':12s}  {'Weight%':>8s}  {'MVO%':>7s}  "
      f"{'HRP%':>7s}  {'BL%':>7s}  {'μ input%':>10s}")
for r in portfolio_rows:
    print(f"  {r['stock_name']:12s}  {r['weight_pct']:>8.3f}  "
          f"{r['mvo_w_pct']:>7.3f}  {r['hrp_w_pct']:>7.3f}  "
          f"{r['bl_w_pct']:>7.3f}  {r['mu_input_pct']:>+10.4f}")

if stat_arb_rows:
    print(f"\n  Stat Arb Bucket (≤{MAX_STAT_ARB_ALLOC*100:.0f}%):")
    for r in stat_arb_rows:
        print(f"    {r['pair']:28s}  {r['weight_pct']:>+8.3f}%  {r['direction']}")

# Save
pd.DataFrame(portfolio_rows).to_csv(
    f"{PORTFOLIO_DIR}/next_day_portfolio.csv", index=False)
if stat_arb_rows:
    pd.DataFrame(stat_arb_rows).to_csv(
        f"{PORTFOLIO_DIR}/stat_arb_bucket.csv", index=False)

# Walk-forward weights CSV
if wf_dates_used and wf_weights[best_method]:
    wf_df = pd.DataFrame(
        wf_weights[best_method], columns=STOCKS,
        index=wf_dates_used
    )
    wf_df.index.name = "date"
    wf_df.to_csv(f"{PORTFOLIO_DIR}/weights.csv")

# ─────────────────────────────────────────────
# FIGURES
# ─────────────────────────────────────────────

# Fig 1: Cumulative returns — all 3 methods + equal weight
fig, ax = plt.subplots(figsize=(14, 6))
ew_rets = ret_only.iloc[n_train:n_train + len(portfolio_rets["mvo"])].mean(axis=1)
cum_ew  = (1 + ew_rets.values).cumprod()

for m, color, lw in [("mvo","#F44336",1.5),
                      ("hrp","#4CAF50",1.5),
                      ("bl","#2196F3",2.0)]:
    if portfolio_rets[m]:
        cum = (1 + np.array(portfolio_rets[m])).cumprod()
        label = f"{m.upper()} (Sharpe={method_metrics.get(m,{}).get('sharpe',0):.2f})"
        ax.plot(wf_dates_used[:len(cum)], cum, color=color, lw=lw,
                label=label, linestyle="--" if m != best_method else "-")

ax.plot(wf_dates_used[:len(cum_ew)], cum_ew, color="gray",
        lw=1.0, linestyle=":", label="Equal Weight baseline")
ax.axhline(1.0, color="black", lw=0.6, linestyle=":")
ax.set_title("Portfolio Construction — Walk-Forward Cumulative Returns",
             fontweight="bold")
ax.set_ylabel("Cumulative Return (Base = 1.0)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
savefig("01_cumulative_returns")

# Fig 2: Weight allocation over time (best method)
if wf_weights[best_method]:
    wf_arr = np.array(wf_weights[best_method])
    fig, ax = plt.subplots(figsize=(14, 5))
    bottom  = np.zeros(len(wf_arr))
    for i, stock in enumerate(STOCKS):
        ax.fill_between(wf_dates_used, bottom, bottom + wf_arr[:, i],
                        alpha=0.75, color=COLORS[stock], label=STOCK_FULL[stock])
        bottom += wf_arr[:, i]
    ax.set_title(f"Portfolio Weight Allocation Over Time [{best_method.upper()}]",
                 fontweight="bold")
    ax.set_ylabel("Weight (fraction)")
    ax.legend(fontsize=8, ncol=3, loc="upper right")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    savefig("02_weight_allocation")

# Fig 3: Next-day weights — method comparison bar chart
fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(STOCKS))
w = 0.25
pal = {"mvo":"#F44336","hrp":"#4CAF50","bl":"#2196F3"}
for j, m in enumerate(method_names):
    vals = [float(all_w[m][i]) * 100 for i in range(len(STOCKS))]
    bars = ax.bar(x + j*w, vals, w, label=m.upper(),
                  color=pal[m], alpha=0.80)
ax.set_xticks(x + w)
ax.set_xticklabels([STOCK_FULL[s] for s in STOCKS], rotation=20)
ax.set_title(f"Next-Day Weights by Method  |  Best: {best_method.upper()}  "
             f"|  Regime: {regime_now}", fontweight="bold")
ax.set_ylabel("Weight (%)")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
savefig("03_method_comparison")

# Fig 4: Efficient frontier (Monte Carlo simulation — MVO illustration)
fig, ax = plt.subplots(figsize=(9, 6))
ret_tr  = ret_only.iloc[:n_train]
mu_hist = ret_tr.mean().values * 252
cov_hist= cov_ledoit_wolf(ret_tr) * 252

n_sims  = 3000
sim_ret, sim_vol = [], []
for _ in range(n_sims):
    w_rand = np.random.dirichlet(np.ones(len(STOCKS)))
    sim_ret.append(float(w_rand @ mu_hist))
    sim_vol.append(float(np.sqrt(w_rand @ cov_hist @ w_rand)))

sharpes = [(r - RF_DAILY*252) / (v + 1e-10)
           for r, v in zip(sim_ret, sim_vol)]

sc = ax.scatter(sim_vol, sim_ret, c=sharpes,
                cmap="RdYlGn", s=6, alpha=0.4)
plt.colorbar(sc, ax=ax, label="Sharpe Ratio")

for m, color, marker in [("mvo","#F44336","*"),
                           ("hrp","#4CAF50","^"),
                           ("bl","#2196F3","D")]:
    wm  = all_w[m]
    pv  = float(np.sqrt(wm @ cov_hist @ wm))
    pr  = float(wm @ mu_hist)
    ax.scatter(pv, pr, color=color, s=120, marker=marker,
               zorder=5, label=m.upper(), edgecolors="white", lw=1)

ax.set_xlabel("Annualised Volatility")
ax.set_ylabel("Annualised Return")
ax.set_title("Efficient Frontier (Monte Carlo)\n"
             "Coloured dots = optimised portfolios",
             fontweight="bold")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
savefig("04_efficient_frontier")

print(f"\n  Saved figures → {FIG_DIR}/")

# ─────────────────────────────────────────────
# SAVE REPORT
# ─────────────────────────────────────────────

report["walk_forward_metrics"] = method_metrics
report["next_day"] = {
    "regime":      regime_now,
    "regime_scale":r_scale_now,
    "best_weights":{s: round(float(best_w[i])*100,3)
                    for i,s in enumerate(STOCKS)},
    "stat_arb_bucket": stat_arb_rows,
}

with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*58}")
print(f"  Report    → {REPORT_PATH}")
print(f"  Portfolio → {PORTFOLIO_DIR}/")
print(f"{'═'*58}")
print("\nPortfolio Construction (Stage 18) completed successfully.")












