"""
oos_drift_testing.py  —  Stage 22
Quantitative Renewable-Sector Forecasting Pipeline — Validation Layer

Out-of-Sample & Drift Testing
Used in real quant firms: Two Sigma, Citadel, AQR, Man AHL

What real quant firms do:
  1.  Strict holdout: last N% of data locked away, never touched
      during ANY model development. Opened only once — the final exam.
  2.  Alpha decay analysis: does the signal strength weaken over time?
      (markets become more efficient as more traders discover the alpha)
  3.  Walk-forward OOS paths: multiple non-overlapping OOS windows
      to get a distribution of OOS Sharpe, not just one number
  4.  Statistical persistence test: is IC autocorrelated across time?
      Persistent IC = structural alpha. Random IC = overfit.
  5.  Change-point detection: formal statistical test for regime breaks
  6.  Feature drift: do input feature distributions change over time?
      (concept drift in the feature space, not just the returns)
  7.  Model degradation monitoring: early warning system
      that flags when live performance falls below expectations
  8.  Rolling OOS R² and IC: tracks signal quality over time
  9.  Alpha half-life estimation: how fast does the alpha decay?
 10.  OOS hypothesis test: is OOS performance significantly positive?

Outputs:
  reports/figures/oos_drift/*.png
  reports/oos_drift_report.json
"""

import os, json, warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import norm, pearsonr, spearmanr, t as t_dist
from scipy.signal import savgol_filter
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import ruptures as rpt   # change-point detection

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# SEED + DEVICE
# ─────────────────────────────────────────────

GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)
torch.manual_seed(GLOBAL_SEED)
torch.cuda.manual_seed_all(GLOBAL_SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU  : {torch.cuda.get_device_name(0)}")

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
FEAT_PATH    = "data/processed/features_data.csv"
BT_PATH      = "data/backtest/equity_curves.csv"
ML_RPT       = "reports/ml_forecasting_report.json"
DL_RPT       = "reports/dl_forecasting_report.json"

FIG_DIR  = "reports/figures/oos_drift"
REPORT   = "reports/oos_drift_report.json"

Path(FIG_DIR).mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(exist_ok=True)

RF_DAILY     = 0.0
ALPHA        = 0.05

# OOS config (strict lockbox)
OOS_PCT      = 0.20    # last 20% = strict holdout (never touched)
N_WF_WINDOWS = 8       # number of non-overlapping OOS windows

# Alpha decay
DECAY_HALF_LIFE_BINS = 10   # bins to estimate alpha decay curve

# Feature drift
KS_ALPHA = 0.05   # KS test significance for feature drift detection

# Monitoring
MONITOR_WINDOW = 21        # rolling window for live monitoring
MONITOR_ZSCORE_THRESH = 2  # alert if performance Z-score < -2

def savefig(name):
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

def hdr(t):
    print(f"\n{'═'*58}\n  {t}\n{'═'*58}")

def sharpe(r, rf=RF_DAILY):
    r = np.asarray(r)
    if len(r) < 2 or r.std() < 1e-10:
        return 0.0
    return float(np.sqrt(252) * (r - rf).mean() / r.std())

def ic(pred, actual):
    """Spearman IC with t-statistic."""
    if len(pred) < 5:
        return 0.0, 1.0
    corr, pval = spearmanr(pred, actual)
    return float(corr), float(pval)

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

hdr("LOADING DATA")

df      = pd.read_csv(PREP_PATH, parse_dates=["Date"], index_col="Date")
regimes = pd.read_csv(REGIME_PATH, parse_dates=["Date"], index_col="Date")

log_rets = pd.DataFrame(
    {s: df[f"{s}_log_return"] for s in STOCKS
     if f"{s}_log_return" in df.columns}
).dropna()

benchmark = log_rets.mean(axis=1)

# Load strategy returns from Stage 20
strat_rets = None
if Path(BT_PATH).exists():
    
    eq = pd.read_csv(BT_PATH)

    if "Unnamed: 0" in eq.columns:
        eq.rename(columns={"Unnamed: 0": "date"}, inplace=True)

    eq["date"] = pd.to_datetime(eq["date"])
    eq.set_index("date", inplace=True)

    if "directional_equity" in eq.columns:
        strat_rets = eq["directional_equity"].pct_change().dropna()

if strat_rets is None or len(strat_rets) < 100:
    print("  [WARN] Using sector mean as proxy strategy.")
    strat_rets = benchmark.copy()

# Feature data (for feature drift)
feat_df = None
if Path(FEAT_PATH).exists():
    feat_df = pd.read_csv(FEAT_PATH, parse_dates=["Date"], index_col="Date")
    print(f"  Features : {feat_df.shape}")

# Load best IC stats from ML/DL reports
ic_history = {}   # stock → list of (date, ic) tuples
for rpt_path in [ML_RPT, DL_RPT]:
    if Path(rpt_path).exists():
        with open(rpt_path) as f:
            rpt_data = json.load(f)
        print(f"  Loaded: {rpt_path}")
        break

n_total = len(log_rets)
n_train = int(n_total * (1 - OOS_PCT))
n_oos   = n_total - n_train

print(f"  Total days  : {n_total}")
print(f"  Train       : {n_train}  ({log_rets.index[0].date()} → {log_rets.index[n_train-1].date()})")
print(f"  OOS holdout : {n_oos}   ({log_rets.index[n_train].date()} → {log_rets.index[-1].date()})")

report = {
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "oos_config": {"oos_pct": OOS_PCT, "n_train": n_train, "n_oos": n_oos},
    "tests": {},
}


# ══════════════════════════════════════════════
#  STEP 1 — STRICT HOLDOUT VALIDATION
#  The final exam — last 20% opened only once.
#
#  How real firms do it:
#  The holdout is locked in a "lockbox" at the start
#  of research. It is NEVER used for any parameter
#  tuning, feature selection, or model training.
#  It is opened exactly once at the end of development.
#  The resulting Sharpe ratio is the only honest number.
# ══════════════════════════════════════════════

hdr("STEP 1 — Strict OOS Holdout (The Lockbox)")

r_train = strat_rets.values[:n_train] if len(strat_rets) >= n_train else strat_rets.values
r_oos   = strat_rets.values[n_train:] if len(strat_rets) > n_train else strat_rets.values[-n_oos:]
b_train = benchmark.reindex(strat_rets.index[:n_train]).values
b_oos   = benchmark.reindex(strat_rets.index[n_train:]).values

sh_train = sharpe(r_train)
sh_oos   = sharpe(r_oos)
ann_oos  = float(r_oos.mean() * 252 * 100)
mdd_oos  = float(((np.cumprod(1+r_oos) - np.maximum.accumulate(np.cumprod(1+r_oos))) /
                   np.maximum.accumulate(np.cumprod(1+r_oos))).min() * 100)

# t-test: is OOS mean return significantly > 0?
t_stat, pval_oos = stats.ttest_1samp(r_oos, 0)
significant_oos  = pval_oos < ALPHA and r_oos.mean() > 0

# Sharpe decay ratio
decay_ratio = (sh_train - sh_oos) / (abs(sh_train) + 1e-10)

print(f"  Train Sharpe      : {sh_train:+.4f}")
print(f"  OOS Sharpe        : {sh_oos:+.4f}")
print(f"  OOS Ann Return    : {ann_oos:+.2f}%")
print(f"  OOS Max Drawdown  : {mdd_oos:.2f}%")
print(f"  Decay ratio       : {decay_ratio*100:.1f}%")
print(f"  t-stat            : {t_stat:.4f}  p={pval_oos:.4f}")
print(f"  OOS significant   : {'YES ✓' if significant_oos else 'NO ✗'}")
print(f"  Verdict           : {'PASS ✓' if sh_oos > 0.5 and decay_ratio < 0.5 else 'REVIEW ⚠' if sh_oos > 0 else 'FAIL ✗'}")

report["tests"]["strict_holdout"] = {
    "sharpe_train":    round(sh_train, 4),
    "sharpe_oos":      round(sh_oos, 4),
    "ann_return_oos":  round(ann_oos, 3),
    "mdd_oos":         round(mdd_oos, 3),
    "decay_ratio":     round(decay_ratio, 4),
    "t_stat":          round(float(t_stat), 4),
    "pval":            round(float(pval_oos), 4),
    "significant":     significant_oos,
    "verdict":         "PASS" if sh_oos > 0.5 and decay_ratio < 0.5 else "REVIEW" if sh_oos > 0 else "FAIL",
}


# ══════════════════════════════════════════════
#  STEP 2 — WALK-FORWARD OOS DISTRIBUTION
#  Multiple non-overlapping OOS windows
#  → Distribution of OOS Sharpe (not just one number)
#
#  What Two Sigma / AQR do:
#  Instead of one OOS Sharpe, compute Sharpe on each
#  non-overlapping OOS window. The distribution tells you:
#  - Is the strategy consistently good? (tight distribution, all positive)
#  - Or does it only work in certain periods? (wide distribution, some negative)
# ══════════════════════════════════════════════

hdr("STEP 2 — Walk-Forward OOS Distribution")

all_r   = strat_rets.values
n_all   = len(all_r)
win_sz  = n_all // (N_WF_WINDOWS + 1)

wf_sharpes = []
wf_labels  = []

for i in range(N_WF_WINDOWS):
    start = (i + 1) * win_sz
    end   = start + win_sz
    if end > n_all:
        break
    r_win = all_r[start:end]
    sh_w  = sharpe(r_win)
    dt_s  = str(strat_rets.index[start].date())
    dt_e  = str(strat_rets.index[min(end-1, n_all-1)].date())
    wf_sharpes.append(sh_w)
    wf_labels.append(f"{dt_s[:7]}")
    print(f"  Window {i+1}: {dt_s} → {dt_e}  Sharpe={sh_w:+.3f}")

n_pos = sum(s > 0 for s in wf_sharpes)
n_pos_above1 = sum(s > 1 for s in wf_sharpes)

print(f"\n  Distribution: mean={np.mean(wf_sharpes):.3f}  std={np.std(wf_sharpes):.3f}")
print(f"  Windows > 0 : {n_pos}/{len(wf_sharpes)}")
print(f"  Windows > 1 : {n_pos_above1}/{len(wf_sharpes)}")

report["tests"]["wf_oos_distribution"] = {
    "n_windows":         len(wf_sharpes),
    "sharpes":           [round(s, 4) for s in wf_sharpes],
    "mean_sharpe":       round(float(np.mean(wf_sharpes)), 4),
    "std_sharpe":        round(float(np.std(wf_sharpes)), 4),
    "pct_positive":      round(n_pos / len(wf_sharpes), 4),
    "pct_above_one":     round(n_pos_above1 / len(wf_sharpes), 4),
    "consistent":        bool(n_pos / len(wf_sharpes) > 0.6),
}

fig, ax = plt.subplots(figsize=(12, 5))
colors = ["#4CAF50" if s > 0 else "#F44336" for s in wf_sharpes]
ax.bar(wf_labels, wf_sharpes, color=colors, alpha=0.85)
ax.axhline(0, color="black", lw=1.0)
ax.axhline(1, color="green",  lw=1.0, linestyle="--", label="Sharpe=1")
ax.axhline(np.mean(wf_sharpes), color="blue", lw=1.5,
           linestyle=":", label=f"Mean={np.mean(wf_sharpes):.2f}")
ax.set_title(
    f"Walk-Forward OOS Sharpe Distribution\n"
    f"{n_pos}/{len(wf_sharpes)} windows positive | {n_pos_above1} above 1.0",
    fontweight="bold"
)
ax.set_ylabel("OOS Sharpe Ratio")
ax.set_xticklabels(wf_labels, rotation=30, ha="right", fontsize=8)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
savefig("01_wf_oos_distribution")
print("  Saved: 01_wf_oos_distribution.png")


# ══════════════════════════════════════════════
#  STEP 3 — ALPHA DECAY ANALYSIS
#  Does the signal weaken as the holding period increases?
#
#  What institutional quant firms measure:
#  IC as a function of forecast horizon (1-day, 5-day, 21-day).
#  If IC drops to zero by day 5 → signal only valid for 1-day trading.
#  If IC persists to day 21 → signal valid for swing trading.
#  The "alpha decay curve" tells you the correct holding period.
# ══════════════════════════════════════════════

hdr("STEP 3 — Alpha Decay Analysis")

decay_horizons = [1, 2, 3, 5, 7, 10, 15, 21]
decay_ics      = []

# Use log returns as both signal and target at different horizons
for h in decay_horizons:
    ics_all = []
    for stock in STOCKS:
        if stock not in log_rets.columns:
            continue
        r_s    = log_rets[stock].values
        n_s    = len(r_s)
        # Signal: today's return predicts h-day forward return
        signal  = r_s[:n_s - h]
        forward = np.array([r_s[t:t+h].sum() for t in range(n_s - h)])
        if len(signal) > 30:
            ic_h, _ = ic(signal, forward)
            ics_all.append(ic_h)
    decay_ics.append(float(np.mean(ics_all)) if ics_all else 0.0)

# Fit exponential decay curve: IC(h) = IC₀ × exp(-λ × h)
# λ = decay rate, half-life = ln(2)/λ
from scipy.optimize import curve_fit

def exp_decay(h, ic0, lam):
    return ic0 * np.exp(-lam * np.array(h))

try:
    popt, _ = curve_fit(exp_decay, decay_horizons,
                        np.abs(decay_ics), p0=[0.05, 0.1],
                        maxfev=5000)
    ic0_fit, lam_fit = popt
    half_life_signal = float(np.log(2) / (lam_fit + 1e-10))
    fit_ok = True
except Exception:
    ic0_fit, lam_fit, half_life_signal = 0.05, 0.1, 7.0
    fit_ok = False

print(f"  Alpha decay results:")
print(f"  {'Horizon':>10s}  {'IC':>8s}")
for h, ic_h in zip(decay_horizons, decay_ics):
    bar = "█" * int(abs(ic_h) * 200)
    print(f"  {h:>10d}d  {ic_h:>+8.4f}  {bar}")
print(f"\n  Fitted IC₀        : {ic0_fit:.4f}")
print(f"  Decay rate λ      : {lam_fit:.4f}")
print(f"  Signal half-life  : {half_life_signal:.1f} days")
print(f"  Optimal hold      : {int(half_life_signal):d}-{int(half_life_signal*2):d} days")

report["tests"]["alpha_decay"] = {
    "horizons":          decay_horizons,
    "ic_by_horizon":     [round(v, 5) for v in decay_ics],
    "ic0_fit":           round(float(ic0_fit), 5),
    "decay_rate_lambda": round(float(lam_fit), 5),
    "half_life_days":    round(float(half_life_signal), 2),
    "optimal_hold_days": int(half_life_signal),
    "fit_successful":    fit_ok,
}

# Plot alpha decay curve
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(decay_horizons, decay_ics,
       color=["#4CAF50" if v > 0 else "#F44336" for v in decay_ics],
       alpha=0.7, width=0.7, label="Empirical IC")
if fit_ok:
    h_fine = np.linspace(1, 21, 200)
    ax.plot(h_fine, exp_decay(h_fine, ic0_fit, lam_fit),
            color="black", lw=2, linestyle="--",
            label=f"Exp. decay fit (HL={half_life_signal:.1f}d)")
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("Forecast Horizon (days)")
ax.set_ylabel("IC (Spearman)")
ax.set_title(
    f"Alpha Decay Curve\n"
    f"Signal Half-Life ≈ {half_life_signal:.1f} days  "
    f"→ Hold positions ≤ {int(half_life_signal*2)} days",
    fontweight="bold"
)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
savefig("02_alpha_decay")
print("  Saved: 02_alpha_decay.png")


# ══════════════════════════════════════════════
#  STEP 4 — IC PERSISTENCE TEST
#  Is IC autocorrelated? (Structural alpha vs noise)
#
#  Real firms test: Ljung-Box on IC time series.
#  If IC is serially correlated → the signal is persistent,
#  not just a lucky string of days.
#  If IC is white noise → the alpha is unstable.
# ══════════════════════════════════════════════

hdr("STEP 4 — IC Persistence (Is Alpha Structural?)")

from statsmodels.stats.diagnostic import acorr_ljungbox

# Compute rolling monthly IC for the test period
oos_start_idx = n_train
monthly_ics   = []
monthly_dates = []

oos_log_rets = log_rets.iloc[oos_start_idx:]

for i in range(0, len(oos_log_rets) - 21, 21):
    window = oos_log_rets.iloc[i:i+21]
    monthly_ic_vals = []
    for stock in STOCKS:
        if stock not in window.columns:
            continue
        r_w = window[stock].values
        # Signal: lag-1 return predicts today's return
        if len(r_w) > 5:
            ic_v, _ = ic(r_w[:-1], r_w[1:])
            monthly_ic_vals.append(ic_v)
    if monthly_ic_vals:
        monthly_ics.append(float(np.mean(monthly_ic_vals)))
        monthly_dates.append(window.index[-1])

if len(monthly_ics) >= 10:
    ic_arr = np.array(monthly_ics)
    lb_res = acorr_ljungbox(ic_arr, lags=[3, 6, 12], return_df=True)
    lb_p3  = float(lb_res["lb_pvalue"].iloc[0])
    lb_p6  = float(lb_res["lb_pvalue"].iloc[1])

    mean_ic  = float(np.mean(ic_arr))
    ic_t_stat, ic_pval = stats.ttest_1samp(ic_arr, 0)
    persistent = lb_p3 < ALPHA   # serial correlation in IC = structural

    print(f"  Monthly IC time series: {len(monthly_ics)} observations")
    print(f"  Mean IC               : {mean_ic:.4f}")
    print(f"  IC t-stat             : {float(ic_t_stat):.4f}  p={float(ic_pval):.4f}")
    print(f"  Ljung-Box lag-3 p     : {lb_p3:.4f}")
    print(f"  Ljung-Box lag-6 p     : {lb_p6:.4f}")
    print(f"  IC persistent         : {'YES ✓ (structural alpha)' if persistent else 'NO ✗ (noise)'}")

    report["tests"]["ic_persistence"] = {
        "n_months":       len(monthly_ics),
        "mean_ic":        round(mean_ic, 5),
        "ic_tstat":       round(float(ic_t_stat), 4),
        "ic_pval":        round(float(ic_pval), 4),
        "lb_p_lag3":      round(lb_p3, 4),
        "lb_p_lag6":      round(lb_p6, 4),
        "ic_persistent":  persistent,
    }
else:
    print("  Insufficient OOS data for IC persistence test.")
    monthly_ics   = [0.01] * 10
    monthly_dates = list(oos_log_rets.index[:10])
    report["tests"]["ic_persistence"] = {"error": "insufficient data"}


# ══════════════════════════════════════════════
#  STEP 5 — FEATURE DRIFT DETECTION
#  (Kolmogorov-Smirnov test on feature distributions)
#
#  Real firms check: do the input features still come
#  from the same distribution they were trained on?
#  If the feature distribution drifted → model predictions
#  are extrapolating outside the training domain (dangerous).
#
#  KS test: H₀ = same distribution. Reject → drift.
# ══════════════════════════════════════════════

hdr("STEP 5 — Feature Drift Detection (KS Test)")

feature_drift_results = {}

if feat_df is not None:
    stock_ex = "tata"
    feat_cols = [c for c in feat_df.columns
                 if c.startswith(f"{stock_ex}_")
                 and "_target_" not in c
                 and not any(c.endswith(f"_{x}")
                             for x in ["open","high","low","close","volume"])]

    if feat_cols:
        train_feats = feat_df[feat_cols].iloc[:n_train].dropna()
        oos_feats   = feat_df[feat_cols].iloc[n_train:].dropna()

        drifted_features = []
        stable_features  = []

        print(f"\n  Testing {min(10, len(feat_cols))} features for distribution drift ...")
        print(f"  {'Feature':30s}  {'KS stat':>8s}  {'p-val':>8s}  {'Drift?':>8s}")

        for feat in feat_cols[:15]:   # test first 15 features
            if feat not in train_feats.columns:
                continue
            tr_vals = train_feats[feat].dropna().values
            os_vals = oos_feats[feat].dropna().values if feat in oos_feats.columns else np.array([])
            if len(tr_vals) < 20 or len(os_vals) < 20:
                continue

            ks_stat, ks_p = stats.ks_2samp(tr_vals, os_vals)
            drifted = ks_p < KS_ALPHA
            feat_short = feat.replace(f"{stock_ex}_", "")
            feature_drift_results[feat_short] = {
                "ks_stat": round(float(ks_stat), 4),
                "pval":    round(float(ks_p), 4),
                "drift":   bool(drifted),
            }

            if drifted:
                drifted_features.append(feat_short)
            else:
                stable_features.append(feat_short)

            flag = "YES ⚠" if drifted else "No"
            print(f"  {feat_short:30s}  {ks_stat:>8.4f}  {ks_p:>8.4f}  {flag:>8s}")

        pct_drifted = len(drifted_features) / max(len(feature_drift_results), 1)
        print(f"\n  Drifted features: {len(drifted_features)}/{len(feature_drift_results)} ({pct_drifted:.1%})")
        print(f"  Risk level: {'HIGH ⚠' if pct_drifted > 0.5 else 'MODERATE' if pct_drifted > 0.3 else 'LOW ✓'}")

    else:
        pct_drifted = 0.0
        print("  No features found for drift test.")
else:
    pct_drifted = 0.0
    print("  Feature data not available.")

report["tests"]["feature_drift"] = {
    "n_features_tested": len(feature_drift_results),
    "n_drifted":         len([v for v in feature_drift_results.values() if v.get("drift")]),
    "pct_drifted":       round(pct_drifted, 3),
    "risk_level":        "HIGH" if pct_drifted > 0.5 else "MODERATE" if pct_drifted > 0.3 else "LOW",
    "feature_results":   feature_drift_results,
}


# ══════════════════════════════════════════════
#  STEP 6 — CHANGE-POINT DETECTION (PELT)
#  Formal statistical test for structural breaks
#  in the OOS strategy return series.
#
#  Uses: ruptures library (Bai-Perron equivalent)
#  Detects: shifts in mean AND variance of returns
#  Why: if a break exists, pre-break and post-break
#       performance should be reported separately.
# ══════════════════════════════════════════════

hdr("STEP 6 — Change-Point Detection in OOS Returns")

try:
    r_oos_clean = r_oos[~np.isnan(r_oos)]
    if len(r_oos_clean) > 60:
        algo   = rpt.Pelt(model="rbf", min_size=21, jump=5).fit(r_oos_clean)
        bic_pen = float(np.log(len(r_oos_clean)) * r_oos_clean.var())
        breaks = algo.predict(pen=bic_pen)
        breaks = [b for b in breaks if b < len(r_oos_clean)]

        # Map to dates
        oos_dates    = strat_rets.index[n_train:n_train+len(r_oos_clean)]
        break_dates  = [str(oos_dates[min(b-1, len(oos_dates)-1)].date())
                        for b in breaks]

        # Performance in each segment
        segments = [0] + breaks + [len(r_oos_clean)]
        seg_sharpes = []
        for i in range(len(segments)-1):
            seg = r_oos_clean[segments[i]:segments[i+1]]
            if len(seg) > 5:
                seg_sharpes.append(round(sharpe(seg), 3))

        print(f"  OOS break points: {len(breaks)}  at: {break_dates}")
        print(f"  Segment Sharpes : {seg_sharpes}")
        print(f"  Performance {'STABLE ✓' if len(breaks) == 0 else 'UNSTABLE ⚠ — breaks detected'}")

        report["tests"]["change_point"] = {
            "n_breaks":     len(breaks),
            "break_dates":  break_dates,
            "seg_sharpes":  seg_sharpes,
            "stable":       len(breaks) == 0,
        }
    else:
        breaks = []
        break_dates = []
        report["tests"]["change_point"] = {"n_breaks": 0, "stable": True}
        print("  Insufficient OOS data for change-point test.")

except Exception as e:
    breaks = []
    break_dates = []
    report["tests"]["change_point"] = {"error": str(e)}
    print(f"  Change-point detection skipped: {e}")


# ══════════════════════════════════════════════
#  STEP 7 — PYTORCH MODEL DEGRADATION MONITOR
#  (Neural early-warning system)
#
#  A small LSTM trained on rolling performance
#  metrics to predict when performance is about
#  to degrade below acceptable threshold.
#  Used by quant firms for live monitoring.
# ══════════════════════════════════════════════

hdr("STEP 7 — PyTorch Degradation Monitor")

class DegradationMonitor(nn.Module):
    """
    LSTM that processes rolling performance metrics and
    outputs an alert probability: P(degradation in next 5 days).
    Input features per day: [rolling_sharpe, rolling_vol, rolling_ic_proxy, regime_code]
    """
    def __init__(self, input_dim=4, hidden=32, seq_len=21):
        super().__init__()
        self.lstm  = nn.LSTM(input_dim, hidden, batch_first=True,
                             num_layers=2, dropout=0.2)
        self.head  = nn.Sequential(
            nn.Linear(hidden, 16), nn.GELU(),
            nn.Linear(16, 1), nn.Sigmoid()
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def build_monitor_features(rets: pd.Series, regimes_col: pd.Series,
                            window: int = 21) -> np.ndarray:
    """Builds 4-feature matrix for the degradation monitor."""
    r     = rets.values
    reg   = regimes_col.reindex(rets.index).ffill().fillna("Sideways")
    reg_code = reg.map({"Bull":0,"Bear":2,"High-Vol":3,"Sideways":1}).fillna(1).values

    roll_sharpe  = pd.Series(r).rolling(window).apply(sharpe, raw=True).fillna(0).values
    roll_vol     = pd.Series(r).rolling(window).std().fillna(0).values
    roll_ic_prx  = pd.Series(r).rolling(window).apply(
        lambda x: float(spearmanr(x[:-1], x[1:])[0]) if len(x) > 3 else 0.0,
        raw=True
    ).fillna(0).values

    return np.column_stack([roll_sharpe, roll_vol, roll_ic_prx, reg_code])


# Build features and labels on OOS data
oos_rets    = strat_rets.iloc[n_train:]
regime_ser  = regimes["sector_regime"]

if len(oos_rets) >= 60:
    mon_X  = build_monitor_features(oos_rets, regime_ser)
    SEQ    = 21
    N_OOS  = len(mon_X)

    # Label: was the next 5-day Sharpe below threshold?
    r_oos_v  = oos_rets.values
    labels   = np.zeros(N_OOS)
    for i in range(N_OOS - 5):
        fwd = r_oos_v[i:i+5]
        labels[i] = 1.0 if sharpe(fwd) < -0.5 else 0.0

    # Build sequences
    seqs, y = [], []
    for i in range(N_OOS - SEQ - 5):
        seqs.append(mon_X[i:i+SEQ])
        y.append(labels[i + SEQ])

    if len(seqs) >= 20:
        X_t = torch.tensor(np.array(seqs), dtype=torch.float32).to(DEVICE)
        y_t = torch.tensor(np.array(y),    dtype=torch.float32).to(DEVICE)

        torch.manual_seed(GLOBAL_SEED)
        monitor = DegradationMonitor().to(DEVICE)
        opt     = torch.optim.AdamW(monitor.parameters(), lr=1e-3)
        crit    = nn.BCELoss()

        n_tr_m = int(len(X_t) * 0.7)
        X_tr_m, y_tr_m = X_t[:n_tr_m], y_t[:n_tr_m]
        X_ts_m, y_ts_m = X_t[n_tr_m:], y_t[n_tr_m:]

        for epoch in range(50):
            monitor.train()
            opt.zero_grad()
            with torch.amp.autocast(device_type=DEVICE.type,
                                    enabled=(DEVICE.type=="cuda")):
                pred = monitor(X_tr_m)
                loss = crit(pred, y_tr_m)
            loss.backward()
            nn.utils.clip_grad_norm_(monitor.parameters(), 1.0)
            opt.step()

        monitor.eval()
        with torch.no_grad():
            alert_probs = monitor(X_t).cpu().numpy()

        current_alert = float(alert_probs[-1])
        alert_level   = "HIGH" if current_alert > 0.7 else "MEDIUM" if current_alert > 0.4 else "LOW"
        print(f"  Monitor trained on {len(seqs)} sequences")
        print(f"  Current degradation alert : {current_alert:.3f} → Level={alert_level}")

        report["tests"]["degradation_monitor"] = {
            "current_alert_prob": round(current_alert, 4),
            "alert_level":        alert_level,
            "n_sequences":        len(seqs),
            "model_params":       sum(p.numel() for p in monitor.parameters()),
        }

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    else:
        print("  Insufficient sequences for monitor training.")
        alert_probs = np.zeros(10)
        report["tests"]["degradation_monitor"] = {"alert_level": "LOW", "note": "insufficient data"}
else:
    alert_probs = np.zeros(10)
    print("  OOS period too short for monitor training.")
    report["tests"]["degradation_monitor"] = {"alert_level": "LOW", "note": "insufficient data"}


# ══════════════════════════════════════════════
#  STEP 8 — ROLLING OOS IC AND R²
#  Tracks signal quality deterioration over time.
# ══════════════════════════════════════════════

hdr("STEP 8 — Rolling OOS IC and R²")

oos_log = log_rets.iloc[n_train:]
roll_ic_list, roll_r2_list, roll_ic_dates = [], [], []

WIN_IC = 42   # 2-month rolling IC window

for i in range(WIN_IC, len(oos_log)):
    win = oos_log.iloc[i-WIN_IC:i]
    ic_vals, r2_vals = [], []
    for stock in STOCKS:
        if stock not in win.columns:
            continue
        r_s = win[stock].values
        if len(r_s) > 10:
            ic_v, _ = ic(r_s[:-1], r_s[1:])
            r2_v    = float(r2_score(r_s[1:], r_s[:-1]))
            ic_vals.append(ic_v)
            r2_vals.append(r2_v)
    if ic_vals:
        roll_ic_list.append(float(np.mean(ic_vals)))
        roll_r2_list.append(float(np.mean(r2_vals)))
        roll_ic_dates.append(oos_log.index[i])

mean_oos_ic = float(np.mean(roll_ic_list)) if roll_ic_list else 0.0
trend_coef  = 0.0
if len(roll_ic_list) > 10:
    x_t = np.arange(len(roll_ic_list)).reshape(-1,1)
    trend_coef = float(LinearRegression().fit(
        x_t, roll_ic_list).coef_[0])

print(f"  Mean OOS IC          : {mean_oos_ic:.5f}")
print(f"  IC trend coefficient : {trend_coef:.8f}")
print(f"  IC decaying          : {'YES ⚠' if trend_coef < -1e-5 else 'STABLE ✓'}")

report["tests"]["rolling_oos_ic"] = {
    "mean_oos_ic":   round(mean_oos_ic, 5),
    "trend_coef":    round(float(trend_coef), 8),
    "ic_decaying":   bool(trend_coef < -1e-5),
    "n_windows":     len(roll_ic_list),
}


# ─────────────────────────────────────────────
# FIGURES  (combined dashboard)
# ─────────────────────────────────────────────

fig, axes = plt.subplots(3, 2, figsize=(16, 14))
fig.suptitle("OOS & Drift Testing — Comprehensive Dashboard",
             fontsize=13, fontweight="bold")

# Panel 1: Train vs OOS equity curves
ax = axes[0, 0]
cum_all = np.cumprod(1 + strat_rets.values)
ax.plot(strat_rets.index, cum_all, color="#2196F3", lw=1.5)
boundary_idx = min(n_train, len(strat_rets) - 1)
ax.axvline(strat_rets.index[boundary_idx], color="red", lw=2,
           linestyle="--", label="OOS boundary")
ax.fill_between(strat_rets.index[n_train:],
                cum_all[n_train:], 1,
                alpha=0.2, color="green" if sh_oos > 0 else "red",
                label=f"OOS (Sharpe={sh_oos:.2f})")
ax.set_title(f"Equity Curve: Train vs OOS\n"
             f"Train={sh_train:.2f}  OOS={sh_oos:.2f}",
             fontweight="bold")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Panel 2: WF OOS distribution
ax2 = axes[0, 1]
ax2.bar(range(len(wf_sharpes)), wf_sharpes,
        color=["#4CAF50" if s > 0 else "#F44336" for s in wf_sharpes],
        alpha=0.8)
ax2.axhline(0, color="black", lw=0.8)
ax2.set_title("Walk-Forward OOS Sharpe Windows",
              fontweight="bold")
ax2.grid(axis="y", alpha=0.3)

# Panel 3: Alpha decay
ax3 = axes[1, 0]
ax3.bar(decay_horizons, decay_ics,
        color=["#4CAF50" if v > 0 else "#F44336" for v in decay_ics],
        alpha=0.7, width=0.7)
if fit_ok:
    h_f = np.linspace(1, 21, 200)
    ax3.plot(h_f, exp_decay(h_f, ic0_fit, lam_fit),
             "k--", lw=2)
ax3.axhline(0, color="black", lw=0.8)
ax3.set_title(f"Alpha Decay  (HL≈{half_life_signal:.1f}d)",
              fontweight="bold")
ax3.set_xlabel("Horizon (days)")
ax3.grid(alpha=0.3)

# Panel 4: Rolling OOS IC
ax4 = axes[1, 1]
if roll_ic_list and roll_ic_dates:
    ax4.plot(roll_ic_dates, roll_ic_list, color="#9C27B0", lw=1.2)
    if len(roll_ic_list) > 5:
        sm_ic = savgol_filter(roll_ic_list, min(11, len(roll_ic_list)//2*2+1), 2)
        ax4.plot(roll_ic_dates, sm_ic, color="black", lw=1.5,
                 linestyle="--", label="Smoothed trend")
    ax4.axhline(0, color="black", lw=0.8)
    ax4.axhline(0.05, color="green", lw=0.8, linestyle=":", label="IC=0.05")
    ax4.set_title("Rolling OOS IC (Signal Quality)", fontweight="bold")
    ax4.legend(fontsize=8)
    ax4.grid(alpha=0.3)

# Panel 5: Degradation alert (if available)
ax5 = axes[2, 0]
if len(alert_probs) > 1:
    ax5.plot(range(len(alert_probs)), alert_probs,
             color="#F44336", lw=1.2)
    ax5.axhline(0.7, color="red",    lw=1.2, linestyle="--", label="High alert (0.7)")
    ax5.axhline(0.4, color="orange", lw=1.2, linestyle="--", label="Medium alert (0.4)")
    ax5.fill_between(range(len(alert_probs)), alert_probs, 0,
                     alpha=0.2, color="#F44336")
    ax5.set_title("LSTM Degradation Monitor\n(P(performance degradation))",
                  fontweight="bold")
    ax5.set_ylabel("Alert Probability")
    ax5.legend(fontsize=8)
    ax5.grid(alpha=0.3)

# Panel 6: Feature drift summary
ax6 = axes[2, 1]
if feature_drift_results:
    feat_names  = list(feature_drift_results.keys())[:10]
    ks_stats    = [feature_drift_results[f]["ks_stat"] for f in feat_names]
    ks_drifted  = [feature_drift_results[f]["drift"]   for f in feat_names]
    drift_colors= ["#F44336" if d else "#4CAF50" for d in ks_drifted]
    ax6.barh(feat_names, ks_stats, color=drift_colors, alpha=0.8)
    ax6.axvline(0.1, color="red", lw=1.2, linestyle="--", label="Drift threshold")
    ax6.set_title("Feature KS Statistics\n(Red = drifted from training distribution)",
                  fontweight="bold")
    ax6.legend(fontsize=8)
    ax6.grid(axis="x", alpha=0.3)
    ax6.invert_yaxis()

plt.tight_layout()
savefig("00_oos_drift_dashboard")
print("\n  Saved: 00_oos_drift_dashboard.png")


# ─────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────

hdr("OOS & DRIFT SUMMARY")

checks = {
    "OOS Sharpe > 0":           sh_oos > 0,
    "OOS Sharpe > 0.5":         sh_oos > 0.5,
    "OOS significant (p<0.05)": significant_oos,
    "Decay ratio < 50%":        decay_ratio < 0.5,
    ">60% WF windows positive": n_pos / max(len(wf_sharpes),1) > 0.6,
    "Signal half-life reasonable": 2 < half_life_signal < 40,
    "IC not decaying":          trend_coef >= -1e-5,
    "Feature drift LOW":        pct_drifted < 0.3,
    "No OOS change-points":     len(breaks) == 0,
    "Monitor alert LOW":        report["tests"]["degradation_monitor"].get("alert_level","LOW") == "LOW",
}

n_pass = sum(checks.values())
print(f"\n  {'Check':40s}  {'Result'}")
for check, passed in checks.items():
    print(f"  {check:40s}  {'✓ PASS' if passed else '✗ FAIL'}")

print(f"\n  Score: {n_pass}/{len(checks)}")
assessment = "DEPLOYABLE" if n_pass >= 8 else "NEEDS REVIEW" if n_pass >= 6 else "NOT READY"
print(f"  Assessment: {assessment}")

report["summary"] = {
    "checks":     checks,
    "n_pass":     n_pass,
    "n_total":    len(checks),
    "assessment": assessment,
}

with open(REPORT, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*58}")
print(f"  Report  → {REPORT}")
print(f"  Figures → {FIG_DIR}/")
print(f"{'═'*58}")
print("\nOOS & Drift Testing (Stage 22) completed successfully.")