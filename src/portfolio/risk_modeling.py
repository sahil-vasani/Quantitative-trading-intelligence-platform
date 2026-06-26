"""
risk_modeling.py  —  Stage 19
Quantitative Renewable-Sector Forecasting Pipeline — Risk Layer

Risk measures computed:
  1. Historical VaR / CVaR
  2. Parametric VaR (Normal + Student-t)
  3. Extreme Value Theory VaR  ← CURVE FITTING (GPD tail fit)
  4. Monte Carlo VaR           (GARCH-based paths, not IID)
  5. Portfolio risk decomposition (marginal + component VaR)
  6. Maximum Drawdown + Calmar + Ulcer Index
  7. Stress testing  (COVID-2020, Rate-hike-2022)
  8. VaR backtesting (Kupiec POF + Christoffersen tests)

CURVE FITTING deep-dive (EVT / GPD):
  Fitting the Generalised Pareto Distribution to the tail of losses.
  This is how hedge funds compute tail risk without Gaussian assumption.
  See Section 3 for full explanation and implementation.

Outputs:
  reports/figures/risk/*.png
  reports/risk_report.json
"""

import os, json, warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import (
    norm, t as tdist, genpareto, kstest,
    chi2, binom
)
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# SEED + DEVICE
# ─────────────────────────────────────────────

np.random.seed(42)
torch.manual_seed(42)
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

PREP_PATH     = "data/processed/preprocessed_data.csv"
PORTFOLIO_PATH= "data/portfolio/weights.csv"

FIG_DIR    = "reports/figures/risk"
REPORT     = "reports/risk_report.json"

Path(FIG_DIR).mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(exist_ok=True)

# VaR confidence levels
ALPHA_95 = 0.05
ALPHA_99 = 0.01
RF_DAILY = 0.06 / 252

# EVT: use top 10% of losses as the tail
EVT_THRESHOLD_PCT = 0.90

# Monte Carlo
N_MC_PATHS  = 10_000
MC_HORIZON  = 10        # 10-day VaR

def savefig(name):
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

def hdr(t):
    print(f"\n{'═'*56}\n  {t}\n{'═'*56}")

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

hdr("LOADING DATA")

df   = pd.read_csv(PREP_PATH, parse_dates=["Date"], index_col="Date")
rets = pd.DataFrame({
    s: df[f"{s}_log_return"]
    for s in STOCKS if f"{s}_log_return" in df.columns
}).dropna()

# Portfolio weights from Stage 18
port_w = np.ones(len(STOCKS)) / len(STOCKS)   # fallback: equal weight
if Path(PORTFOLIO_PATH).exists():
    wdf = pd.read_csv(PORTFOLIO_PATH, parse_dates=["date"], index_col="date")
    if not wdf.empty:
        last_w = wdf.iloc[-1][STOCKS].values.astype(float)
        if last_w.sum() > 0:
            port_w = last_w / last_w.sum()

# Portfolio returns
port_rets = (rets[STOCKS] * port_w).sum(axis=1)

print(f"  Returns shape : {rets.shape}")
print(f"  Portfolio weights: {dict(zip(STOCKS, port_w.round(3)))}")

report = {"generated_at": datetime.utcnow().isoformat()+"Z", "stocks":{}, "portfolio":{}}

# ─────────────────────────────────────────────
# SECTION 1 — HISTORICAL VAR / CVAR
#
# Historical simulation: sort all past returns,
# find the percentile. No distribution assumed.
# CVaR = mean of losses BEYOND the VaR threshold.
# ─────────────────────────────────────────────

def historical_var_cvar(returns: pd.Series, alpha: float):
    """
    VaR:  the return exceeded by (1-alpha)% of past days.
    CVaR: average loss on the worst alpha% of days.
    Both expressed as positive loss numbers.
    """
    losses  = -returns.dropna()
    var     = float(np.quantile(losses, 1 - alpha))
    cvar    = float(losses[losses >= var].mean())
    return var, cvar


# ─────────────────────────────────────────────
# SECTION 2 — PARAMETRIC VAR (Normal + t-dist)
#
# Parametric: fit a distribution, read off quantile.
# t-distribution is always better for equity returns
# because it has fat tails (kurtosis > 0).
# ─────────────────────────────────────────────

def parametric_var(returns: pd.Series, alpha: float):
    """Normal and Student-t parametric VaR."""
    r   = returns.dropna()
    mu  = float(r.mean())
    sig = float(r.std())

    # Normal
    var_n   = float(-(mu + norm.ppf(alpha) * sig))
    cvar_n  = float(-(mu - sig * norm.pdf(norm.ppf(alpha)) / alpha))

    # Student-t (fit degrees of freedom from data)
    nu, loc, scale = tdist.fit(r, floc=mu)
    var_t   = float(-(loc + tdist.ppf(alpha, nu) * scale))
    cvar_t_q = tdist.ppf(alpha, nu)
    cvar_t  = float(-(loc + scale * tdist.pdf(cvar_t_q, nu) /
                      alpha * (nu + cvar_t_q**2) / (nu - 1)))

    return {"var_normal": var_n, "cvar_normal": cvar_n,
            "var_t": var_t, "cvar_t": cvar_t, "t_df": float(nu)}


# ─────────────────────────────────────────────
# SECTION 3 — EXTREME VALUE THEORY (EVT/GPD)
#             CURVE FITTING — MAIN IMPLEMENTATION
#
# WHY EVT?
#   Normal and t-distributions fit the BODY of returns well
#   but systematically UNDERESTIMATE the tails.
#   The 2020 COVID crash was a 10-sigma event under normality
#   — something that should happen once in 10^23 years.
#   It happened. Normal was wrong.
#
# THE IDEA — PEAKS OVER THRESHOLD (POT) METHOD:
#   1. Take all losses above a high threshold u
#      (e.g., the 90th percentile of losses)
#   2. ONLY those extreme losses follow a specific distribution:
#      the Generalised Pareto Distribution (GPD)
#   3. Fit GPD to those tail exceedances by MLE
#   4. Extrapolate to compute VaR at any confidence level
#      even beyond what's in the data
#
# THE GPD DISTRIBUTION:
#   F(x; ξ, σ) = 1 - (1 + ξx/σ)^(-1/ξ)    for ξ ≠ 0
#   where:
#     ξ (xi)  = shape parameter (tail heaviness)
#               ξ > 0 → heavy tail (Pareto-like) ← equities usually here
#               ξ = 0 → exponential tail (thin)
#               ξ < 0 → bounded tail (rare)
#     σ (sigma) = scale parameter (spread of tail)
#
# VAR FORMULA USING GPD FIT:
#   VaR(α) = u + (σ/ξ) × [(n/N_u × (1-α))^(-ξ) - 1]
#   where:
#     u    = threshold
#     n    = total number of observations
#     N_u  = number of exceedances above threshold
#
# CVAR FORMULA USING GPD FIT:
#   CVaR(α) = VaR(α) / (1-ξ) + (σ - ξ×u) / (1-ξ)
#
# This is how Goldman Sachs, JP Morgan, and hedge funds
# compute tail risk. It handles fat tails correctly.
# ─────────────────────────────────────────────

def fit_gpd(losses: np.ndarray, threshold_pct: float = EVT_THRESHOLD_PCT):
    """
    Fits Generalised Pareto Distribution to tail losses.

    Returns dict with:
      xi (shape), sigma (scale), threshold,
      n_exceedances, gpd_ks_pval (goodness-of-fit)
    """
    u  = float(np.quantile(losses, threshold_pct))
    excess = losses[losses > u] - u   # exceedances above threshold

    if len(excess) < 10:
        return None

    # MLE fit via scipy (uses Pickands-Balkema-de Haan theorem)
    xi, loc, sigma = genpareto.fit(excess, floc=0)

    # Goodness-of-fit: Kolmogorov-Smirnov test
    ks_stat, ks_p = kstest(excess, "genpareto",
                            args=(xi, 0, sigma))

    return {
        "xi":          float(xi),
        "sigma":       float(sigma),
        "threshold":   float(u),
        "n_total":     int(len(losses)),
        "n_excess":    int(len(excess)),
        "ks_pval":     float(ks_p),
        "fit_good":    bool(ks_p > 0.05),
    }


def evt_var_cvar(
    losses:   np.ndarray,
    gpd_fit:  dict,
    alpha:    float,
) -> tuple[float, float]:
    """
    Computes VaR and CVaR using the GPD tail fit.
    Extrapolates into the tail beyond observed data.
    """
    xi    = gpd_fit["xi"]
    sigma = gpd_fit["sigma"]
    u     = gpd_fit["threshold"]
    n     = gpd_fit["n_total"]
    N_u   = gpd_fit["n_excess"]

    # VaR formula (see Section 3 docstring)
    if abs(xi) < 1e-10:
        # ξ → 0: exponential tail
        var = u - sigma * np.log((n / N_u) * alpha)
    else:
        var = u + (sigma / xi) * ((n / N_u * alpha) ** (-xi) - 1)

    # CVaR formula
    if xi >= 1:
        cvar = np.inf   # infinite mean for ξ ≥ 1 (extremely heavy tail)
    else:
        cvar = var / (1 - xi) + (sigma - xi * u) / (1 - xi)

    return float(var), float(np.clip(cvar, var, var * 10))


def plot_gpd_fit(losses: np.ndarray, gpd_fit: dict, stock: str):
    """
    Plots the GPD tail fit vs empirical tail distribution.
    Shows how well the curve fits the observed tail losses.
    """
    xi, sigma = gpd_fit["xi"], gpd_fit["sigma"]
    u         = gpd_fit["threshold"]
    excess    = losses[losses > u] - u
    excess_s  = np.sort(excess)

    # Empirical CDF of excess losses
    n    = len(excess_s)
    ecdf = np.arange(1, n + 1) / n

    # Fitted GPD CDF
    x_fit = np.linspace(0, excess_s.max() * 1.2, 300)
    gpd_cdf = genpareto.cdf(x_fit, xi, 0, sigma)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"EVT / GPD Tail Fit — {STOCK_FULL[stock]}\n"
        f"ξ={xi:.4f}  σ={sigma:.5f}  "
        f"Threshold={u*100:.3f}%  KS p={gpd_fit['ks_pval']:.3f}",
        fontweight="bold"
    )

    # Left: CDF comparison (empirical vs fitted curve)
    axes[0].step(excess_s, ecdf, color=COLORS[stock], lw=1.5, label="Empirical CDF")
    axes[0].plot(x_fit, gpd_cdf, "k--", lw=1.5, label="GPD fit (curve)")
    axes[0].set_xlabel("Excess Loss above threshold")
    axes[0].set_ylabel("Cumulative Probability")
    axes[0].set_title("CDF: Empirical vs GPD Fitted Curve")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Right: QQ plot (theoretical quantiles vs observed)
    q_theo = genpareto.ppf(ecdf, xi, 0, sigma)
    axes[1].scatter(q_theo, excess_s, color=COLORS[stock],
                    s=15, alpha=0.6, label="Data points")
    max_q = max(q_theo.max(), excess_s.max()) * 1.05
    axes[1].plot([0, max_q], [0, max_q], "k--", lw=1.2, label="Perfect fit")
    axes[1].set_xlabel("GPD Theoretical Quantiles")
    axes[1].set_ylabel("Observed Excess Losses")
    axes[1].set_title("QQ Plot (points on line = good fit)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    savefig(f"gpd_fit_{stock}")


# ─────────────────────────────────────────────
# SECTION 4 — MONTE CARLO VAR (GARCH paths)
#
# Instead of assuming IID returns (wrong), we simulate
# GARCH(1,1) paths: volatility clusters in simulations.
#
# σ²_{t+1} = ω + α × ε²_t + β × σ²_t
# ─────────────────────────────────────────────

def garch_params_simple(r: np.ndarray) -> tuple:
    """
    Simple GARCH(1,1) parameter estimation via moment matching.
    Returns (omega, alpha, beta).
    Falls back to sensible defaults if estimation fails.
    """
    try:
        from arch import arch_model
        res = arch_model(r * 100, vol="GARCH", p=1, q=1,
                         mean="Zero", dist="StudentsT").fit(disp="off")
        om  = float(res.params["omega"]) / 1e4
        al  = float(res.params["alpha[1]"])
        be  = float(res.params["beta[1]"])
        if 0 < al + be < 1 and om > 0:
            return om, al, be
    except Exception:
        pass
    # Fallback sensible defaults
    sig2 = float(np.var(r))
    return sig2 * 0.05, 0.08, 0.88


def monte_carlo_var(
    returns:   pd.Series,
    horizon:   int = MC_HORIZON,
    n_paths:   int = N_MC_PATHS,
    alpha:     float = ALPHA_99,
) -> dict:
    """
    Simulates GARCH(1,1) paths for horizon days.
    Returns VaR and CVaR of the h-day cumulative loss distribution.
    """
    r    = returns.dropna().values
    om, al, be = garch_params_simple(r)

    # Current variance (last 10 days average squared return)
    sigma2_0 = float(np.mean(r[-10:]**2))

    rng  = np.random.default_rng(42)
    all_losses = np.zeros(n_paths)

    for sim in range(n_paths):
        sig2 = sigma2_0
        path_ret = 0.0
        for _ in range(horizon):
            sig  = np.sqrt(max(sig2, 1e-10))
            eps  = rng.standard_normal()
            r_t  = sig * eps
            path_ret += r_t
            sig2  = om + al * r_t**2 + be * sig2

        all_losses[sim] = -path_ret   # loss = negative return

    var_mc  = float(np.quantile(all_losses, 1 - alpha))
    cvar_mc = float(all_losses[all_losses >= var_mc].mean())
    return {"var": round(var_mc, 6), "cvar": round(cvar_mc, 6),
            "horizon_days": horizon, "n_paths": n_paths}


# ─────────────────────────────────────────────
# SECTION 5 — PORTFOLIO RISK DECOMPOSITION
#
# Marginal VaR: how much does adding $1 more of
#   stock i change total portfolio VaR?
# Component VaR: stock i's contribution to total VaR.
# ─────────────────────────────────────────────

def portfolio_risk_decomposition(
    returns: pd.DataFrame,
    weights: np.ndarray,
    alpha:   float = ALPHA_99,
) -> pd.DataFrame:
    """
    Marginal and Component VaR for each stock.
    Uses delta-normal approximation.
    """
    r = returns[STOCKS].dropna().values
    lw = LedoitWolf()
    lw.fit(r)
    cov  = lw.covariance_

    port_var  = float(weights @ cov @ weights)
    port_vol  = np.sqrt(port_var)
    port_var_dollar = -norm.ppf(alpha) * port_vol

    # Marginal VaR = ∂VaR/∂w_i = z_α × (Σw)_i / σ_p
    marginal  = -norm.ppf(alpha) * (cov @ weights) / (port_vol + 1e-10)

    # Component VaR = w_i × Marginal VaR_i
    component = weights * marginal

    # % contribution
    pct_contrib = component / (port_var_dollar + 1e-10)

    return pd.DataFrame({
        "stock":         STOCKS,
        "weight":        weights.round(4),
        "marginal_var":  marginal.round(6),
        "component_var": component.round(6),
        "pct_contrib":   (pct_contrib * 100).round(2),
    })


# ─────────────────────────────────────────────
# SECTION 6 — DRAWDOWN ANALYSIS
#
# Maximum Drawdown, Calmar, Ulcer Index.
# Ulcer Index = RMS of drawdown depths.
# ─────────────────────────────────────────────

def drawdown_metrics(returns: pd.Series) -> dict:
    r    = returns.dropna()
    cum  = (1 + r).cumprod()
    peak = cum.cummax()
    dd   = (cum - peak) / peak

    max_dd     = float(dd.min())
    dd_dur     = int((dd < 0).sum())
    ulcer      = float(np.sqrt((dd**2).mean()))
    ann_ret    = float(r.mean() * 252)
    calmar     = ann_ret / (abs(max_dd) + 1e-10)

    return {
        "max_drawdown_pct": round(max_dd * 100, 3),
        "drawdown_days":    dd_dur,
        "ulcer_index":      round(ulcer, 6),
        "calmar_ratio":     round(calmar, 4),
    }


# ─────────────────────────────────────────────
# SECTION 7 — STRESS TESTING
#
# Reproduces two historical stress periods:
#   COVID crash: Feb-Mar 2020
#   Rate hike:   Jan-Oct 2022
# ─────────────────────────────────────────────

STRESS_PERIODS = {
    "COVID_2020":    ("2020-02-01", "2020-04-30"),
    "RateHike_2022": ("2022-01-01", "2022-10-31"),
}

def stress_test(port_returns: pd.Series) -> dict:
    results = {}
    for name, (start, end) in STRESS_PERIODS.items():
        sub = port_returns.loc[start:end]
        if len(sub) < 5:
            results[name] = {"n_days": 0}
            continue
        cum_loss = float((1 + sub).prod() - 1)
        max_dd   = float(((1+sub).cumprod() /
                          (1+sub).cumprod().cummax() - 1).min())
        results[name] = {
            "period":      f"{start} to {end}",
            "cum_loss_pct":round(cum_loss * 100, 3),
            "max_dd_pct":  round(max_dd  * 100, 3),
            "n_days":      len(sub),
        }
        print(f"  {name:20s}  CumLoss={cum_loss*100:+.2f}%  MaxDD={max_dd*100:.2f}%")
    return results


# ─────────────────────────────────────────────
# SECTION 8 — VAR BACKTESTING
#
# Kupiec POF test: "Are VaR violations happening
#   at the expected rate?"
# H₀: actual violation rate = α
# Reject H₀ → VaR model is miscalibrated
#
# Christoffersen test: violations must be
#   INDEPENDENT (not clustered in time)
# ─────────────────────────────────────────────

def kupiec_pof(violations: int, n: int, alpha: float) -> dict:
    """
    Likelihood ratio test for correct unconditional coverage.
    H₀: p = α  (violation rate equals confidence level)
    """
    p_hat = violations / n
    if p_hat == 0 or p_hat == 1:
        return {"lr_stat": 0, "pval": 1.0, "reject": False}

    lr = -2 * (
        n * np.log(1 - alpha) + violations * np.log(alpha)
        - (n - violations) * np.log(1 - p_hat)
        - violations * np.log(p_hat)
    )
    pval   = float(chi2.sf(lr, df=1))
    return {"lr_stat": round(float(lr), 4),
            "pval":    round(pval, 4),
            "reject":  bool(pval < 0.05),
            "viol_rate_pct": round(p_hat * 100, 3)}


def christoffersen_test(exceed: np.ndarray) -> dict:
    """
    Independence test: are VaR violations clustered?
    exceed: binary array (1 = violation, 0 = no violation)
    """
    n00 = int(((exceed[:-1]==0) & (exceed[1:]==0)).sum())
    n01 = int(((exceed[:-1]==0) & (exceed[1:]==1)).sum())
    n10 = int(((exceed[:-1]==1) & (exceed[1:]==0)).sum())
    n11 = int(((exceed[:-1]==1) & (exceed[1:]==1)).sum())

    p01 = n01 / (n00 + n01 + 1e-10)
    p11 = n11 / (n10 + n11 + 1e-10)
    p   = (n01 + n11) / (n00 + n01 + n10 + n11 + 1e-10)

    def ll(pi01, pi11):
        return (n00 * np.log(1-pi01+1e-10) + n01 * np.log(pi01+1e-10)
              + n10 * np.log(1-pi11+1e-10) + n11 * np.log(pi11+1e-10))

    lr   = -2 * (ll(p, p) - ll(p01, p11))
    pval = float(chi2.sf(lr, df=1))
    return {"lr_stat": round(float(lr), 4),
            "pval":    round(pval, 4),
            "clustered": bool(pval < 0.05)}


# ─────────────────────────────────────────────
# MAIN LOOP — PER STOCK + PORTFOLIO
# ─────────────────────────────────────────────

hdr("PER-STOCK RISK METRICS")

all_var_rows = []

for stock in STOCKS:
    if stock not in rets.columns: continue
    r      = rets[stock].dropna()
    losses = -r.values

    # Historical
    var_h95, cvar_h95 = historical_var_cvar(r, ALPHA_95)
    var_h99, cvar_h99 = historical_var_cvar(r, ALPHA_99)

    # Parametric
    par = parametric_var(r, ALPHA_99)

    # EVT / GPD curve fitting
    gpd = fit_gpd(losses)
    if gpd:
        var_e99, cvar_e99 = evt_var_cvar(losses, gpd, ALPHA_99)
        plot_gpd_fit(losses, gpd, stock)
    else:
        var_e99 = cvar_e99 = par["var_t"]

    # Drawdown
    dd = drawdown_metrics(r)

    print(f"  {stock:8s}  "
          f"HistVaR99={var_h99*100:.3f}%  "
          f"EVT-VaR99={var_e99*100:.3f}%  "
          f"MaxDD={dd['max_drawdown_pct']:.2f}%  "
          f"Calmar={dd['calmar_ratio']:.3f}")

    report["stocks"][stock] = {
        "var_hist_95":  round(var_h95*100, 4),
        "cvar_hist_95": round(cvar_h95*100, 4),
        "var_hist_99":  round(var_h99*100, 4),
        "cvar_hist_99": round(cvar_h99*100, 4),
        "var_t_99":     round(par["var_t"]*100, 4),
        "cvar_t_99":    round(par["cvar_t"]*100, 4),
        "var_evt_99":   round(var_e99*100, 4),
        "cvar_evt_99":  round(cvar_e99*100, 4),
        "t_df":         par["t_df"],
        "gpd_fit":      gpd,
        **dd,
    }

    all_var_rows.append({
        "stock":      STOCK_FULL[stock],
        "var_hist":   var_h99 * 100,
        "var_t":      par["var_t"] * 100,
        "var_evt":    var_e99  * 100,
        "cvar_evt":   cvar_e99 * 100,
    })


# ─────────────────────────────────────────────
# PORTFOLIO-LEVEL RISK
# ─────────────────────────────────────────────

hdr("PORTFOLIO RISK")

# 1. Historical + parametric
pv95, pc95 = historical_var_cvar(port_rets, ALPHA_95)
pv99, pc99 = historical_var_cvar(port_rets, ALPHA_99)
par_port   = parametric_var(port_rets, ALPHA_99)

# 2. EVT on portfolio
port_losses = -port_rets.values
gpd_port = fit_gpd(port_losses)
if gpd_port:
    pv_evt, pc_evt = evt_var_cvar(port_losses, gpd_port, ALPHA_99)
else:
    pv_evt, pc_evt = pv99, pc99

# 3. Monte Carlo GARCH
mc = monte_carlo_var(port_rets)

# 4. Drawdown
dd_port = drawdown_metrics(port_rets)

# 5. Risk decomposition
decomp = portfolio_risk_decomposition(rets, port_w)

print(f"\n  VaR (99%, 1-day):")
print(f"    Historical : {pv99*100:.4f}%")
print(f"    Student-t  : {par_port['var_t']*100:.4f}%  (df={par_port['t_df']:.1f})")
print(f"    EVT/GPD    : {pv_evt*100:.4f}%")
print(f"    MC-GARCH   : {mc['var']*100:.4f}%  ({mc['horizon_days']}-day)")
print(f"\n  CVaR (99%)   : {pc99*100:.4f}% (hist) | {pc_evt*100:.4f}% (EVT)")
print(f"  Max Drawdown : {dd_port['max_drawdown_pct']:.3f}%")
print(f"  Calmar Ratio : {dd_port['calmar_ratio']:.4f}")
print(f"  Ulcer Index  : {dd_port['ulcer_index']:.6f}")

print(f"\n  Risk Decomposition:")
print(decomp.to_string(index=False))

# 6. Stress tests
hdr("STRESS TESTING")
stress = stress_test(port_rets)

# 7. VaR backtesting
hdr("VAR BACKTESTING (Kupiec + Christoffersen)")
n_test   = int(len(port_rets) * 0.30)
rets_test= port_rets.iloc[-n_test:]

# Compute rolling VaR using expanding window
rolling_var99 = np.zeros(n_test)
for i in range(n_test):
    hist = port_rets.iloc[:-(n_test - i)] if (n_test - i) > 0 else port_rets
    rolling_var99[i], _ = historical_var_cvar(hist, ALPHA_99)

exceed99 = ((-rets_test.values) > rolling_var99).astype(int)
n_viol99 = int(exceed99.sum())

kupiec99   = kupiec_pof(n_viol99, n_test, ALPHA_99)
christo99  = christoffersen_test(exceed99)

print(f"\n  99% VaR backtest on last {n_test} days:")
print(f"    Violations: {n_viol99} / {n_test} = {n_viol99/n_test*100:.2f}%  (expected: {ALPHA_99*100:.1f}%)")
print(f"    Kupiec POF: LR={kupiec99['lr_stat']:.3f}  p={kupiec99['pval']:.4f}  "
      f"Reject={'YES' if kupiec99['reject'] else 'No'}")
print(f"    Christoffersen: p={christo99['pval']:.4f}  "
      f"Clustered={'YES ⚠' if christo99['clustered'] else 'No'}")


# ─────────────────────────────────────────────
# FIGURES
# ─────────────────────────────────────────────

# Fig 1: VaR comparison bar chart (3 methods, all stocks)
if all_var_rows:
    vdf = pd.DataFrame(all_var_rows)
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(vdf))
    w = 0.25
    for j, (col, label, color) in enumerate([
        ("var_hist", "Historical", "#2196F3"),
        ("var_t",    "Student-t",  "#4CAF50"),
        ("var_evt",  "EVT/GPD",    "#F44336"),
    ]):
        ax.bar(x + j*w, vdf[col], w, label=label, color=color, alpha=0.80)
    ax.set_xticks(x + w)
    ax.set_xticklabels(vdf["stock"], rotation=20)
    ax.set_title("1-Day 99% VaR Comparison — Three Methods\n"
                 "EVT/GPD typically gives largest (most conservative) estimate",
                 fontweight="bold")
    ax.set_ylabel("VaR (%)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    savefig("01_var_comparison")

# Fig 2: Portfolio drawdown chart
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
fig.suptitle("Portfolio Drawdown Analysis", fontweight="bold")

cum = (1 + port_rets).cumprod()
axes[0].plot(cum.index, cum, color="#2196F3", lw=1.5)
axes[0].set_title("Cumulative Portfolio Returns")
axes[0].set_ylabel("Cumulative Return")
axes[0].grid(alpha=0.3)

# Mark stress periods
for name, (s, e) in STRESS_PERIODS.items():
    for ax in axes:
        try:
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e),
                       alpha=0.15, color="red", label=name)
        except Exception:
            pass

dd_s = ((cum - cum.cummax()) / cum.cummax()) * 100
axes[1].fill_between(dd_s.index, dd_s, 0, color="#F44336", alpha=0.5)
axes[1].axhline(0, color="black", lw=0.8)
axes[1].set_title("Drawdown (%)")
axes[1].set_ylabel("Drawdown (%)")
axes[1].grid(alpha=0.3)

plt.tight_layout()
savefig("02_drawdown")

# Fig 3: Risk decomposition pie chart
fig, ax = plt.subplots(figsize=(8, 6))
pct = decomp["pct_contrib"].values
labels = [f"{STOCK_FULL[s]}\n{p:.1f}%" for s, p in zip(STOCKS, pct)]
colors_pie = [COLORS[s] for s in STOCKS]
ax.pie(np.abs(pct), labels=labels, colors=colors_pie,
       autopct=None, startangle=90,
       wedgeprops={"linewidth": 1, "edgecolor": "white"})
ax.set_title("Portfolio Risk Decomposition\n(% contribution to total VaR)",
             fontweight="bold")
plt.tight_layout()
savefig("03_risk_decomposition")

print(f"\n  Saved figures → {FIG_DIR}/")

# ─────────────────────────────────────────────
# SAVE REPORT
# ─────────────────────────────────────────────

report["portfolio"] = {
    "var_hist_99":  round(pv99*100, 4),
    "cvar_hist_99": round(pc99*100, 4),
    "var_evt_99":   round(pv_evt*100, 4),
    "cvar_evt_99":  round(pc_evt*100, 4),
    "var_mc_garch_10d": mc["var"] * 100,
    **dd_port,
    "stress_tests": stress,
    "var_backtest_99": {
        "kupiec": kupiec99,
        "christoffersen": christo99,
        "n_violations": n_viol99,
        "n_test": n_test,
    },
    "risk_decomposition": decomp.to_dict(orient="records"),
}

with open(REPORT, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*56}")
print(f"  Report  → {REPORT}")
print(f"  Figures → {FIG_DIR}/")
print(f"{'═'*56}")
print("\nRisk Modeling (Stage 19) completed successfully.")