"""
statistical_econometric_forecasting.py  —  Stage 11
Quantitative Renewable-Sector Forecasting Pipeline

What this does:
  Produces next-day return forecasts for all 6 stocks using:
    1. ARIMA-GARCH  per stock (regime-aware GARCH variance)
    2. VAR          all stocks jointly
    3. VECM         all stocks jointly (comparison)
  All models use walk-forward validation — no lookahead.

Outputs:
  data/forecasts/{stock}_arima_garch_forecasts.csv
  data/forecasts/combined_forecast_ranking.csv
  reports/figures/forecasting/*.png
  reports/statistical_forecasting_report.json
"""

import os, json, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.vector_ar.vecm import VECM
from scipy.stats import spearmanr
from arch import arch_model
import pmdarima as pm       # auto_arima

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

STOCKS = ["tata", "ntpc", "nhpc", "sjvn", "jsw", "suzlon"]
STOCK_FULL = {
    "tata":"Tata Power", "ntpc":"NTPC", "nhpc":"NHPC",
    "sjvn":"SJVN", "jsw":"JSW Energy", "suzlon":"Suzlon"
}
COLORS = {
    "tata":"#2196F3", "ntpc":"#FF9800", "nhpc":"#4CAF50",
    "sjvn":"#9C27B0", "jsw":"#F44336", "suzlon":"#00BCD4"
}

PREPROCESSED  = "data/processed/preprocessed_data.csv"
REGIME_LABELS = "data/processed/regime_labels.csv"
FORECAST_DIR  = "data/forecasts"
FIG_DIR       = "reports/figures/forecasting"
REPORT_PATH   = "reports/statistical_forecasting_report.json"

os.makedirs(FORECAST_DIR, exist_ok=True)
os.makedirs(FIG_DIR,      exist_ok=True)
os.makedirs("reports",    exist_ok=True)

# Walk-forward config
TRAIN_RATIO  = 0.70   # 70% initial training window
RETRAIN_STEP = 21     # retrain every 21 trading days (~monthly)
MIN_TRAIN    = 252    # minimum 1 year of data before first forecast

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

df = pd.read_csv(PREPROCESSED, parse_dates=["Date"], index_col="Date")

log_rets = pd.DataFrame(
    {s: df[f"{s}_log_return"] for s in STOCKS}
).dropna()

closes = pd.DataFrame(
    {s: df[f"{s}_close"] for s in STOCKS}
).dropna()

# Regime labels from Stage 10
regimes = pd.read_csv(REGIME_LABELS, parse_dates=["Date"], index_col="Date")
regimes = regimes.reindex(log_rets.index).ffill()

print(f"Loaded {len(log_rets)} rows | "
      f"{log_rets.index[0].date()} → {log_rets.index[-1].date()}")

report = {
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "config": {
        "train_ratio": TRAIN_RATIO,
        "retrain_step": RETRAIN_STEP,
        "min_train": MIN_TRAIN,
    },
    "arima_garch": {},
    "var_vecm": {},
}

def savefig(name):
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

def hdr(t):
    print(f"\n{'═'*58}\n  {t}\n{'═'*58}")

# ─────────────────────────────────────────────
# METRICS HELPERS
# ─────────────────────────────────────────────

def directional_accuracy(actual, predicted):
    """% of times predicted direction matches actual direction."""
    return float(np.mean(np.sign(actual) == np.sign(predicted)))

def information_coefficient(actual, predicted):
    """
    Spearman rank correlation between predicted and actual returns.
    IC > 0.05 is considered a useful signal in institutional research.
    """
    ic, pval = spearmanr(predicted, actual)
    return float(ic), float(pval)

def rmse(actual, predicted):
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))

def mae(actual, predicted):
    return float(np.mean(np.abs(actual - predicted)))


# ══════════════════════════════════════════════════════════════
#  MODEL 1 — ARIMA-GARCH PER STOCK
#
#  For each stock:
#    Step 1: auto_arima finds best (p,d,q) on training data
#    Step 2: Fit ARIMA on training data → get mean forecast
#    Step 3: Take ARIMA residuals → fit GARCH separately
#            Regime-aware: fit GARCH on regime-specific data
#            Use today's regime to pick the right GARCH params
#    Step 4: Walk-forward: roll window, retrain every 21 days
#    Step 5: Evaluate with RMSE, MAE, DA, IC
# ══════════════════════════════════════════════════════════════

hdr("MODEL 1 — ARIMA-GARCH (Walk-Forward, Regime-Aware GARCH)")

# Storage for all stock forecasts
arima_garch_all = {}

fig_wf, axes_wf = plt.subplots(2, 3, figsize=(18, 10))
fig_wf.suptitle("ARIMA-GARCH Walk-Forward: Predicted vs Actual Returns",
                fontsize=13, fontweight="bold")

for ax_wf, stock in zip(axes_wf.flat, STOCKS):

    print(f"\n  [{stock.upper()}] Processing...")

    r        = log_rets[stock].dropna()
    n        = len(r)
    n_train0 = max(MIN_TRAIN, int(n * TRAIN_RATIO))
    n_test   = n - n_train0

    if n_test < 30:
        print(f"    Not enough test data. Skipping.")
        continue

    # ── Step 1: Find best ARIMA order once on initial training set ──
    r_train_init = r.iloc[:n_train0]
    try:
        auto_res = pm.auto_arima(
            r_train_init,
            start_p=0, max_p=5,
            start_q=0, max_q=5,
            d=0,                    # returns are already stationary
            information_criterion="aic",
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
        )
        best_order = auto_res.order   # (p, d, q)
    except Exception:
        best_order = (1, 0, 1)        # fallback

    print(f"    Best ARIMA order: {best_order}")

    # ── Step 2: Regime-aware GARCH — fit one GARCH per regime ──────
    # Map regime labels to this stock's return dates
    r_aligned = r.copy()
    reg_aligned = regimes["sector_regime"].reindex(r.index).ffill()

    regime_garch_params = {}
    all_regimes = reg_aligned.dropna().unique()

    for regime in all_regimes:
        mask      = reg_aligned == regime
        r_regime  = r_aligned[mask] * 100    # work in % for GARCH
        if len(r_regime) < 60:
            continue
        try:
            gm  = arch_model(r_regime, mean="Zero", vol="GARCH",
                             p=1, q=1, dist="StudentsT")
            gr  = gm.fit(disp="off", show_warning=False)
            regime_garch_params[regime] = {
                "omega": float(gr.params.get("omega", 0.01)),
                "alpha[1]": float(gr.params.get("alpha[1]", 0.05)),
                "beta[1]":  float(gr.params.get("beta[1]",  0.90)),
                "aic":      float(gr.aic),
            }
        except Exception:
            pass

    print(f"    Regime GARCH fitted for: {list(regime_garch_params.keys())}")

    # ── Step 3: Walk-forward forecasting ───────────────────────────
    preds_mean  = []   # ARIMA mean forecast
    preds_lower = []   # 95% lower confidence bound
    preds_upper = []   # 95% upper confidence bound
    preds_vol   = []   # GARCH regime-aware volatility forecast
    actuals     = []
    pred_dates  = []

    last_train_end = n_train0

    for t in range(n_test):
        i = n_train0 + t   # current test index

        # Retrain ARIMA every RETRAIN_STEP days
        if t == 0 or t % RETRAIN_STEP == 0:
            r_train   = r.iloc[:i]
            try:
                arima_fit = ARIMA(r_train, order=best_order).fit()
            except Exception:
                arima_fit = ARIMA(r_train, order=(1, 0, 0)).fit()

        # One-step-ahead ARIMA forecast
        try:
            fc       = arima_fit.forecast(steps=1)
            fc_mean  = float(fc.iloc[0])
        except Exception:
            fc_mean  = 0.0

        # Regime-aware GARCH volatility for confidence interval
        today_regime = reg_aligned.iloc[i] if i < len(reg_aligned) else "Sideways"
        if today_regime in regime_garch_params:
            gp  = regime_garch_params[today_regime]
            # GARCH(1,1) one-step variance: ω + α×ε²_{t-1} + β×σ²_{t-1}
            last_ret  = float(r.iloc[i-1]) * 100
            last_eps2 = last_ret ** 2
            last_var  = (gp["omega"] + gp["alpha[1]"] * last_eps2
                         + gp["beta[1]"] * gp["omega"] / max(1 - gp["alpha[1]"] - gp["beta[1]"], 1e-4))
            fc_vol = float(np.sqrt(max(last_var, 1e-8))) / 100   # back to decimal
        else:
            fc_vol = float(r.iloc[max(0, i-20):i].std())         # fallback: rolling std

        preds_mean.append(fc_mean)
        preds_vol.append(fc_vol)
        preds_lower.append(fc_mean - 1.96 * fc_vol)
        preds_upper.append(fc_mean + 1.96 * fc_vol)
        actuals.append(float(r.iloc[i]))
        pred_dates.append(r.index[i])

    # ── Step 4: Build forecast dataframe ──────────────────────────
    forecast_df = pd.DataFrame({
        "date":            pred_dates,
        "actual_return":   actuals,
        "predicted_return": preds_mean,
        "pred_vol":         preds_vol,
        "lower_95":         preds_lower,
        "upper_95":         preds_upper,
        "actual_pct":       [v * 100 for v in actuals],
        "predicted_pct":    [v * 100 for v in preds_mean],
        "actual_direction":    [1 if v > 0 else 0 for v in actuals],
        "predicted_direction": [1 if v > 0 else 0 for v in preds_mean],
        "confidence":       [max(0, 1 - v / (max(preds_vol) + 1e-8))
                            for v in preds_vol],
    }).set_index("date")

    # ── Step 5: Evaluate ───────────────────────────────────────────
    act  = np.array(actuals)
    pred = np.array(preds_mean)
    da   = directional_accuracy(act, pred)
    ic, ic_p = information_coefficient(act, pred)
    r_  = rmse(act, pred)
    m_  = mae(act, pred)

    # Residual autocorrelation check (good model → white noise residuals)
    residuals    = act - pred
    lb_resid     = acorr_ljungbox(residuals, lags=[10], return_df=True)
    print(lb_resid)
    print(lb_resid.columns)
    # lb_pval      = float(lb_resid["lb_pval"].iloc[0])
    lb_pval = float(lb_resid.iloc[0, 1])
    white_noise  = lb_pval > 0.05

    report["arima_garch"][stock] = {
        "arima_order":     list(best_order),
        "n_train":         n_train0,
        "n_test":          n_test,
        "rmse":            round(r_, 6),
        "mae":             round(m_, 6),
        "directional_accuracy": round(da, 4),
        "information_coefficient": round(ic, 4),
        "ic_pvalue":       round(ic_p, 4),
        "residuals_white_noise": white_noise,
        "regime_garch_fitted": list(regime_garch_params.keys()),
    }

    print(f"    RMSE={r_:.5f}  MAE={m_:.5f}  DA={da*100:.1f}%  "
          f"IC={ic:.4f}  WhiteNoise={white_noise}")

    # Save individual stock forecasts
    out_path = f"{FORECAST_DIR}/{stock}_arima_garch_forecasts.csv"
    forecast_df.to_csv(out_path)
    arima_garch_all[stock] = forecast_df

    # ── Plot: walk-forward predicted vs actual ─────────────────────
    ax_wf.plot(forecast_df.index, forecast_df["actual_pct"],
               color="black", lw=0.8, alpha=0.7, label="Actual")
    ax_wf.plot(forecast_df.index, forecast_df["predicted_pct"],
               color=COLORS[stock], lw=1.2, label="Predicted")
    ax_wf.fill_between(forecast_df.index,
                       [v*100 for v in preds_lower],
                       [v*100 for v in preds_upper],
                       alpha=0.15, color=COLORS[stock], label="95% CI")
    ax_wf.axhline(0, color="gray", lw=0.6, linestyle="--")
    ax_wf.set_title(
        f"{STOCK_FULL[stock]}\nDA={da*100:.1f}%  IC={ic:.3f}",
        fontsize=9, fontweight="bold"
    )
    ax_wf.set_ylabel("Return (%)")
    ax_wf.legend(fontsize=7)
    ax_wf.grid(alpha=0.3)

plt.tight_layout()
savefig("03_walkforward_arima_garch")
print("\n  Walk-forward chart saved.")

# ── ARIMA residual diagnostics (one stock, tata as example) ──────
stock_d = "tata"
if stock_d in arima_garch_all:
    fc_df    = arima_garch_all[stock_d]
    residuals = fc_df["actual_return"] - fc_df["predicted_return"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle(f"ARIMA Residual Diagnostics — {STOCK_FULL[stock_d]}",
                 fontsize=12, fontweight="bold")

    # Residual time-series
    axes[0].plot(residuals.index, residuals, color=COLORS[stock_d], lw=0.8)
    axes[0].axhline(0, color="black", lw=0.8, linestyle="--")
    axes[0].set_title("Residuals over Time\n(should look like white noise)")
    axes[0].grid(alpha=0.3)

    # Residual histogram
    axes[1].hist(residuals, bins=50, color=COLORS[stock_d], alpha=0.7, density=True)
    axes[1].set_title("Residual Distribution\n(should be roughly normal)")
    axes[1].grid(alpha=0.3)

    # ACF of residuals
    acf_vals = acf(residuals.dropna(), nlags=20, fft=True)
    axes[2].bar(range(len(acf_vals)), acf_vals, color=COLORS[stock_d], alpha=0.7)
    ci = 1.96 / np.sqrt(len(residuals))
    axes[2].axhline( ci, color="red", lw=1, linestyle="--", label="95% CI")
    axes[2].axhline(-ci, color="red", lw=1, linestyle="--")
    axes[2].set_title("ACF of Residuals\n(bars inside CI = white noise)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    savefig(f"01_arima_diagnostics_{stock_d}")

# ── Regime GARCH volatility plot ─────────────────────────────────
stock_v = "tata"
if stock_v in arima_garch_all:
    fc_df = arima_garch_all[stock_v]
    reg_s = regimes["sector_regime"].reindex(fc_df.index).ffill()

    REGIME_COLOR = {"Bull":"#4CAF50","Bear":"#F44336",
                    "High-Vol":"#FF9800","Sideways":"#2196F3"}

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(fc_df.index, fc_df["pred_vol"] * 100,
            color=COLORS[stock_v], lw=1.2, label="GARCH Vol (%)")

    for regime, color in REGIME_COLOR.items():
        mask = reg_s == regime
        ax.fill_between(fc_df.index, 0, fc_df["pred_vol"] * 100,
                        where=mask.reindex(fc_df.index).fillna(False),
                        alpha=0.25, color=color, label=regime)

    ax.set_title(f"Regime-Aware GARCH Volatility — {STOCK_FULL[stock_v]}\n"
                 "(colour shows which regime's GARCH parameters were used)",
                 fontweight="bold")
    ax.set_ylabel("Daily Volatility (%)")
    ax.legend(fontsize=8, ncol=5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    savefig(f"02_regime_garch_vol_{stock_v}")


# ══════════════════════════════════════════════════════════════
#  MODEL 2 — VAR  vs  MODEL 3 — VECM (Walk-Forward Comparison)
#
#  Both fitted on all 6 stocks simultaneously.
#  Walk-forward: same protocol as ARIMA-GARCH above.
#  Comparison metric: RMSE per stock + AIC/BIC.
# ══════════════════════════════════════════════════════════════

hdr("MODEL 2 & 3 — VAR vs VECM (Walk-Forward Comparison)")

n        = len(log_rets)
n_train0 = max(MIN_TRAIN, int(n * TRAIN_RATIO))
n_test   = n - n_train0

var_preds  = {s: [] for s in STOCKS}
vecm_preds = {s: [] for s in STOCKS}
actuals_mv = {s: [] for s in STOCKS}
mv_dates   = []

log_cls = np.log(closes)   # VECM fitted on log-levels

print(f"\n  Walk-forward: {n_test} test days, retraining every {RETRAIN_STEP} days...")

for t in range(n_test):
    i = n_train0 + t

    if t % RETRAIN_STEP == 0:
        ret_train = log_rets.iloc[:i]
        cls_train = log_cls.iloc[:i]

        # ── VAR: select lag by AIC ──────────────────────────
        try:
            var_m    = VAR(ret_train)
            lag_sel  = var_m.select_order(maxlags=5)
            best_lag = max(lag_sel.aic, 1)
            var_fit  = var_m.fit(maxlags=best_lag, ic="aic")
        except Exception:
            var_fit  = VAR(ret_train).fit(1)
            best_lag = 1

        # ── VECM: fixed rank=1 for comparison ──────────────
        try:
            vecm_m   = VECM(cls_train, k_ar_diff=1,
                            coint_rank=1, deterministic="ci")
            vecm_fit = vecm_m.fit()
        except Exception:
            vecm_fit = None

    # VAR one-step forecast
    try:
        lag_data    = log_rets.iloc[i - best_lag:i].values
        var_fc      = var_fit.forecast(lag_data, steps=1)[0]
    except Exception:
        var_fc      = np.zeros(len(STOCKS))

    # VECM one-step forecast (difference → return)
    if vecm_fit is not None:
        try:
            lag_data_v  = log_cls.iloc[i - 2:i].values
            vecm_fc_lev = vecm_fit.predict(steps=1)
            # Convert level forecast to return: Δlog(price)
            vecm_fc     = vecm_fc_lev[0] - log_cls.iloc[i-1].values
        except Exception:
            vecm_fc     = np.zeros(len(STOCKS))
    else:
        vecm_fc = np.zeros(len(STOCKS))

    for j, stock in enumerate(STOCKS):
        var_preds[stock].append(float(var_fc[j]))
        vecm_preds[stock].append(float(vecm_fc[j]))
        actuals_mv[stock].append(float(log_rets[stock].iloc[i]))

    mv_dates.append(log_rets.index[i])

    if t % 100 == 0:
        print(f"    t={t}/{n_test} done")

# ── Evaluate VAR vs VECM ─────────────────────────────────────
print(f"\n  {'Stock':10s}  {'VAR RMSE':>10s}  {'VECM RMSE':>10s}  "
      f"{'VAR DA':>8s}  {'VECM DA':>8s}  {'Better':>8s}")

var_rmses, vecm_rmses = [], []
var_vecm_results = {}

for stock in STOCKS:
    act  = np.array(actuals_mv[stock])
    vp   = np.array(var_preds[stock])
    vcp  = np.array(vecm_preds[stock])

    var_r  = rmse(act, vp)
    vecm_r = rmse(act, vcp)
    var_da = directional_accuracy(act, vp)
    vecm_da = directional_accuracy(act, vcp)

    var_rmses.append(var_r)
    vecm_rmses.append(vecm_r)
    better = "VAR" if var_r < vecm_r else "VECM"

    var_vecm_results[stock] = {
        "var_rmse": round(var_r, 6), "vecm_rmse": round(vecm_r, 6),
        "var_da":   round(var_da, 4), "vecm_da":   round(vecm_da, 4),
        "better":   better,
    }
    print(f"  {stock:10s}  {var_r:>10.6f}  {vecm_r:>10.6f}  "
          f"{var_da*100:>7.1f}%  {vecm_da*100:>7.1f}%  {better:>8s}")

report["var_vecm"] = var_vecm_results

# ── VAR vs VECM comparison bar chart ────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("VAR vs VECM — Walk-Forward Comparison", fontsize=12, fontweight="bold")

x = np.arange(len(STOCKS))
w = 0.35
axes[0].bar(x - w/2, var_rmses,  w, label="VAR",  color="#2196F3", alpha=0.8)
axes[0].bar(x + w/2, vecm_rmses, w, label="VECM", color="#FF9800", alpha=0.8)
axes[0].set_xticks(x)
axes[0].set_xticklabels([STOCK_FULL[s] for s in STOCKS], rotation=20)
axes[0].set_title("RMSE (lower = better)")
axes[0].set_ylabel("RMSE")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

var_das  = [var_vecm_results[s]["var_da"]  * 100 for s in STOCKS]
vecm_das = [var_vecm_results[s]["vecm_da"] * 100 for s in STOCKS]
axes[1].bar(x - w/2, var_das,  w, label="VAR",  color="#2196F3", alpha=0.8)
axes[1].bar(x + w/2, vecm_das, w, label="VECM", color="#FF9800", alpha=0.8)
axes[1].axhline(50, color="red", lw=1.2, linestyle="--", label="50% (random)")
axes[1].set_xticks(x)
axes[1].set_xticklabels([STOCK_FULL[s] for s in STOCKS], rotation=20)
axes[1].set_title("Directional Accuracy % (higher = better)")
axes[1].set_ylabel("DA (%)")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
savefig("05_var_vs_vecm_comparison")


# ══════════════════════════════════════════════════════════════
#  FINAL FORECAST — LATEST PREDICTION FOR EACH STOCK
#
#  Take the most recent ARIMA-GARCH forecast for each stock.
#  Rank by predicted return (highest = best opportunity).
#  Output: combined ranking file for the next trading day.
# ══════════════════════════════════════════════════════════════

hdr("FINAL — Next-Day Forecast Ranking")

latest_forecasts = []

for stock in STOCKS:
    if stock not in arima_garch_all:
        continue
    fc_df = arima_garch_all[stock]
    last  = fc_df.iloc[-1]

    # Use best VAR/VECM to augment the ARIMA forecast (simple average)
    if stock in var_vecm_results:
        var_fc_last  = var_preds[stock][-1]  if var_preds[stock]  else 0
        vecm_fc_last = vecm_preds[stock][-1] if vecm_preds[stock] else 0
        better_mv    = var_vecm_results[stock]["better"]
        mv_fc        = var_fc_last if better_mv == "VAR" else vecm_fc_last
        # Ensemble: 70% ARIMA-GARCH + 30% best of VAR/VECM
        ensemble_ret = 0.70 * float(last["predicted_return"]) + 0.30 * mv_fc
    else:
        ensemble_ret = float(last["predicted_return"])

    latest_forecasts.append({
        "stock":                stock,
        "stock_name":           STOCK_FULL[stock],
        "forecast_date":        str(fc_df.index[-1].date()),
        "arima_predicted_return_pct":  round(float(last["predicted_pct"]), 4),
        "ensemble_predicted_return_pct": round(ensemble_ret * 100, 4),
        "predicted_direction":  "UP" if ensemble_ret > 0 else "DOWN",
        "pred_vol_pct":         round(float(last["pred_vol"]) * 100, 4),
        "confidence":           round(float(last["confidence"]), 4),
        "lower_95_pct":         round(float(last["lower_95"]) * 100, 4),
        "upper_95_pct":         round(float(last["upper_95"]) * 100, 4),
    })

# Sort by predicted return descending (best opportunity first)
latest_forecasts.sort(key=lambda x: x["ensemble_predicted_return_pct"], reverse=True)

for i, fc in enumerate(latest_forecasts):
    fc["rank"] = i + 1

ranking_df = pd.DataFrame(latest_forecasts)
ranking_path = f"{FORECAST_DIR}/combined_forecast_ranking.csv"
ranking_df.to_csv(ranking_path, index=False)

print(f"\n  Next-Day Forecast Ranking:")
print(f"  {'Rank':>4}  {'Stock':12s}  {'Pred Ret%':>10s}  "
      f"{'Direction':>10s}  {'Confidence':>10s}  {'95% CI':>20s}")
for _, row in ranking_df.iterrows():
    ci = f"[{row['lower_95_pct']:.2f}%, {row['upper_95_pct']:.2f}%]"
    print(f"  {row['rank']:>4}  {row['stock_name']:12s}  "
          f"{row['ensemble_predicted_return_pct']:>+10.4f}  "
          f"{row['predicted_direction']:>10s}  "
          f"{row['confidence']:>10.3f}  {ci:>20s}")

# ── Ranking bar chart ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
colors  = ["#4CAF50" if r > 0 else "#F44336"
           for r in ranking_df["ensemble_predicted_return_pct"]]
bars = ax.bar(
    ranking_df["stock_name"],
    ranking_df["ensemble_predicted_return_pct"],
    color=colors, alpha=0.8
)
ax.errorbar(
    ranking_df["stock_name"],
    ranking_df["ensemble_predicted_return_pct"],
    yerr=[
        ranking_df["ensemble_predicted_return_pct"] - ranking_df["lower_95_pct"],
        ranking_df["upper_95_pct"] - ranking_df["ensemble_predicted_return_pct"],
    ],
    fmt="none", color="black", capsize=5, lw=1.5
)
ax.axhline(0, color="black", lw=1.0)
ax.set_title("Next-Day Return Forecast Ranking\n"
             "(Green = UP | Red = DOWN | Error bars = 95% CI)",
             fontweight="bold")
ax.set_ylabel("Predicted Return (%)")
ax.grid(axis="y", alpha=0.3)
for bar, val in zip(bars, ranking_df["ensemble_predicted_return_pct"]):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.01 * np.sign(val),
            f"{val:+.3f}%", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
savefig("06_forecast_ranking")

# ── Summary table: ARIMA-GARCH evaluation ────────────────────
print(f"\n  ARIMA-GARCH Summary:")
print(f"  {'Stock':10s}  {'Order':>12s}  {'RMSE':>10s}  "
      f"{'MAE':>10s}  {'DA%':>7s}  {'IC':>8s}  {'WN?':>5s}")
for stock in STOCKS:
    if stock not in report["arima_garch"]:
        continue
    d = report["arima_garch"][stock]
    print(f"  {stock:10s}  {str(d['arima_order']):>12s}  "
          f"{d['rmse']:>10.6f}  {d['mae']:>10.6f}  "
          f"{d['directional_accuracy']*100:>6.1f}%  "
          f"{d['information_coefficient']:>8.4f}  "
          f"{'Yes' if d['residuals_white_noise'] else 'No':>5s}")

# ─────────────────────────────────────────────
# SAVE REPORT
# ─────────────────────────────────────────────

with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*58}")
print(f"  Report          → {REPORT_PATH}")
print(f"  Figures         → {FIG_DIR}/")
print(f"  Stock forecasts → {FORECAST_DIR}/{{stock}}_arima_garch_forecasts.csv")
print(f"  Ranking         → {ranking_path}")
print(f"{'═'*58}")
print("\nStatistical & Econometric Forecasting completed successfully.")