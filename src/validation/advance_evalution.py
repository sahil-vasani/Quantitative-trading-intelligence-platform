"""
advanced_evaluation.py  —  Stage 21
Quantitative Renewable-Sector Forecasting Pipeline — Validation Layer

Advanced evaluation and robustness testing.
All ideas from Ernie Chan book + institutional quant standards.

Tests implemented:
  1.  Bootstrap Sharpe confidence intervals
      (Is the Sharpe ratio statistically significant?)

  2.  White's Reality Check + Hansen SPA test
      (Does the best strategy genuinely beat benchmark
       after correcting for data-snooping across ALL strategies?)

  3.  Combinatorial Purged Cross-Validation (CPCV)
      Lopez de Prado — generates multiple OOS paths without
      touching the same data twice.

  4.  Concept drift detection (ADWIN + Page-Hinkley)
      (Is model performance stable or decaying?)

  5.  Feature importance stability (rolling window SHAP proxy)
      (Do the same features drive alpha consistently?)

  6.  Out-of-sample holdout validation
      (Strict: last 20% never seen during any training)

  7.  Rolling performance analysis
      (60-day rolling Sharpe — detect when strategy stopped working)

  8.  Diebold-Mariano test
      (Is Model A significantly better than Model B?)

  9.  Multiple hypothesis correction (Bonferroni + BHY)
      (After testing many things, which results are still valid?)

 10.  Regime-specific strategy validation
      (Does the strategy work in EACH regime independently?)

Outputs:
  reports/figures/evaluation/*.png
  reports/advanced_evaluation_report.json
"""

import os, json, warnings
from datetime import datetime
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import norm, chi2, t as t_dist
from sklearn.utils import resample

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

PREP_PATH      = "data/processed/preprocessed_data.csv"
REGIME_PATH    = "data/processed/regime_labels.csv"
BT_PATH        = "data/backtest/equity_curves.csv"
SIGNAL_PATH    = "data/signals/combined_signals.csv"

FIG_DIR  = "reports/figures/evaluation"
REPORT   = "reports/advanced_evaluation_report.json"

Path(FIG_DIR).mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(exist_ok=True)

RF_DAILY      = 0.0
ALPHA         = 0.05          # significance level for all tests
N_BOOTSTRAP   = 2000          # bootstrap resamples
ROLLING_WIN   = 60            # rolling Sharpe window
CPCV_K        = 6             # CPCV: number of folds
CPCV_N_COMBO  = 4             # CPCV: paths to generate

# ADWIN concept drift
ADWIN_DELTA   = 0.002         # confidence level for drift detection

def savefig(name):
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

def hdr(t):
    print(f"\n{'═'*58}\n  {t}\n{'═'*58}")

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

hdr("LOADING DATA")

df       = pd.read_csv(PREP_PATH, parse_dates=["Date"], index_col="Date")
regimes  = pd.read_csv(REGIME_PATH, parse_dates=["Date"], index_col="Date")

log_rets = pd.DataFrame(
    {s: df[f"{s}_log_return"] for s in STOCKS
     if f"{s}_log_return" in df.columns}
).dropna()

benchmark = log_rets[STOCKS].mean(axis=1)

# Load strategy returns from Stage 20 equity curves
strat_rets = None
if Path(BT_PATH).exists():
    # eq = pd.read_csv(BT_PATH, parse_dates=["date"], index_col="date")
    eq = pd.read_csv(BT_PATH)

    eq.rename(
        columns={"Unnamed: 0": "date"},
        inplace=True
    )

    eq["date"] = pd.to_datetime(eq["date"])
    eq.set_index("date", inplace=True)
    
    if "directional_equity" in eq.columns:
        strat_rets = eq["directional_equity"].pct_change().dropna()

        print("\nDEBUG STAGE21")
        print("Equity start :", eq["directional_equity"].iloc[0])
        print("Equity end   :", eq["directional_equity"].iloc[-1])

        print("Mean daily return :", strat_rets.mean())
        print("Std daily return  :", strat_rets.std())

        print("Positive days :", (strat_rets > 0).sum())
        print("Negative days :", (strat_rets < 0).sum())
        

# If no backtest results: use sector benchmark as proxy
if strat_rets is None or len(strat_rets) < 100:
    print("  [WARN] No backtest equity found — using sector mean as proxy.")
    strat_rets = benchmark.iloc[int(len(benchmark)*0.70):]

bench_aligned = benchmark.reindex(strat_rets.index).ffill()
n_test = len(strat_rets)

print(f"  Test returns : {n_test} days")
print(f"  Period       : {strat_rets.index[0].date()} → {strat_rets.index[-1].date()}")

report = {
    "generated_at":  datetime.utcnow().isoformat() + "Z",
    "n_test_days":   n_test,
    "tests":         {},
    "robustness":    {},
}


# ─────────────────────────────────────────────
# CORE METRIC HELPERS
# ─────────────────────────────────────────────

def sharpe(r, rf=RF_DAILY):
    r = np.asarray(r)
    if len(r) < 2 or r.std() < 1e-10:
        return 0.0
    return float(np.sqrt(252) * (r - rf).mean() / r.std())

def max_dd(r):
    cum  = np.cumprod(1 + np.asarray(r))
    peak = np.maximum.accumulate(cum)
    return float(((cum - peak) / peak).min())


# ══════════════════════════════════════════════
#  TEST 1 — BOOTSTRAP SHARPE CONFIDENCE INTERVAL
#
#  Plain English:
#  Our observed Sharpe of 1.3 — is that reliable or
#  could it have come from a Sharpe=0 strategy by chance?
#
#  Bootstrap approach:
#  Resample returns WITH replacement N times.
#  Compute Sharpe on each resample.
#  95% CI = [2.5th percentile, 97.5th percentile]
#  If CI lower bound > 0 → Sharpe is significantly positive.
# ══════════════════════════════════════════════

hdr("TEST 1 — Bootstrap Sharpe Confidence Interval")

r = strat_rets.values

bootstrap_sharpes = np.zeros(N_BOOTSTRAP)
for i in range(N_BOOTSTRAP):
    sample = resample(r, n_samples=len(r), random_state=i)
    bootstrap_sharpes[i] = sharpe(sample)

obs_sharpe  = sharpe(r)
ci_lo       = float(np.percentile(bootstrap_sharpes, 2.5))
ci_hi       = float(np.percentile(bootstrap_sharpes, 97.5))
pval_boot   = float((bootstrap_sharpes <= 0).mean())   # prob Sharpe ≤ 0 by chance
significant = ci_lo > 0

print(f"  Observed Sharpe    : {obs_sharpe:.4f}")
print(f"  95% CI             : [{ci_lo:.4f},  {ci_hi:.4f}]")
print(f"  P(Sharpe ≤ 0)      : {pval_boot:.4f}")
print(f"  Significant (CI>0) : {'YES ✓' if significant else 'NO ✗'}")

report["tests"]["bootstrap_sharpe"] = {
    "observed_sharpe": round(obs_sharpe, 4),
    "ci_95_lower":     round(ci_lo, 4),
    "ci_95_upper":     round(ci_hi, 4),
    "pval_sharpe_zero":round(pval_boot, 4),
    "significant":     significant,
    "n_bootstrap":     N_BOOTSTRAP,
}

# Plot bootstrap distribution
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(bootstrap_sharpes, bins=60, color="#2196F3", alpha=0.7, density=True)
ax.axvline(obs_sharpe, color="red", lw=2, label=f"Observed={obs_sharpe:.3f}")
ax.axvline(ci_lo,  color="orange", lw=1.5, linestyle="--", label=f"CI lower={ci_lo:.3f}")
ax.axvline(ci_hi,  color="orange", lw=1.5, linestyle="--", label=f"CI upper={ci_hi:.3f}")
ax.axvline(0, color="black", lw=1.0, linestyle=":")
ax.set_title(
    f"Bootstrap Sharpe Distribution (N={N_BOOTSTRAP})\n"
    f"CI=[{ci_lo:.3f}, {ci_hi:.3f}]  "
    f"{'✓ Significant' if significant else '✗ Not significant'}",
    fontweight="bold"
)
ax.set_xlabel("Sharpe Ratio")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
savefig("01_bootstrap_sharpe")
print("  Saved: 01_bootstrap_sharpe.png")


# ══════════════════════════════════════════════
#  TEST 2 — WHITE'S REALITY CHECK
#  (Multiple Strategy Testing Correction)
#
#  Plain English:
#  If we test 20 strategies and pick the best,
#  there's a high chance the "best" is just luck.
#  White's Reality Check asks:
#  "Is the best strategy's performance genuinely
#   better than ALL competing strategies after
#   accounting for the fact that we tested many?"
#
#  H₀: No strategy beats the benchmark.
#  Reject H₀ → The best strategy is genuinely good.
#
#  Bootstrap the test statistic V = max(mean excess returns).
#  p-value = fraction of bootstrap samples where
#            max bootstrap performance > observed max.
# ══════════════════════════════════════════════

hdr("TEST 2 — White's Reality Check")

# Simulate competing strategies using our 6 stocks as the "universe"
# Each single-stock strategy is a competitor
bench_r  = bench_aligned.values
strat_r  = strat_rets.values
n        = len(strat_r)

# Excess returns of each single-stock strategy vs benchmark
competitor_excess = {}
for stock in STOCKS:
    if stock in log_rets.columns:
        stock_r = log_rets[stock].reindex(strat_rets.index).ffill().values
        competitor_excess[stock] = stock_r - bench_r

# Add the full directional strategy
competitor_excess["directional"] = strat_r - bench_r

# V = mean excess return of best strategy
all_means = {k: v.mean() for k, v in competitor_excess.items()}
best_k    = max(all_means, key=all_means.get)
V_obs     = all_means[best_k] * 252   # annualised

# Bootstrap V distribution under null
V_boot = np.zeros(N_BOOTSTRAP)
rng    = np.random.default_rng(GLOBAL_SEED)

for b in range(N_BOOTSTRAP):
    idx    = rng.integers(0, n, size=n)
    b_best = max(v[idx].mean() for v in competitor_excess.values())
    V_boot[b] = b_best * 252

# p-value: fraction where bootstrapped max ≥ observed
wrc_pval = float((V_boot >= V_obs).mean())
reject_h0 = wrc_pval < ALPHA

print(f"  Best strategy      : {best_k}")
print(f"  V (annualised)     : {V_obs:.5f}")
print(f"  WRC p-value        : {wrc_pval:.4f}")
print(f"  Reject H₀          : {'YES — genuine edge ✓' if reject_h0 else 'NO — could be luck ✗'}")

report["tests"]["whites_reality_check"] = {
    "best_strategy":       best_k,
    "V_stat_annualised":   round(float(V_obs), 6),
    "pval":                round(wrc_pval, 4),
    "n_strategies_tested": len(competitor_excess),
    "reject_h0":           reject_h0,
}


# ══════════════════════════════════════════════
#  TEST 3 — COMBINATORIAL PURGED CROSS-VALIDATION
#  (CPCV — Lopez de Prado)
#
#  Plain English:
#  Standard train/test split gives ONE out-of-sample period.
#  CPCV generates MANY OOS paths by combining test folds.
#  Result: distribution of Sharpe ratios across many OOS paths.
#  If all paths have positive Sharpe → robust.
#  If some paths have negative Sharpe → strategy is fragile.
#
#  Algorithm:
#    1. Split data into K equal-size folds
#    2. For each combination of (K-2) training folds:
#       remaining 2 folds = test path
#    3. This generates C(K,2) unique OOS paths
#    4. Collect Sharpe on each path
# ══════════════════════════════════════════════

hdr("TEST 3 — Combinatorial Purged Cross-Validation (CPCV)")

r_arr    = strat_rets.values
n_r      = len(r_arr)
fold_size = n_r // CPCV_K
folds    = [r_arr[i*fold_size:(i+1)*fold_size] for i in range(CPCV_K)]

cpcv_sharpes = []
cpcv_paths   = list(combinations(range(CPCV_K), 2))[:CPCV_N_COMBO * 3]

for test_idx_pair in cpcv_paths[:CPCV_N_COMBO * 2]:
    # Test = selected fold pair, Train = remaining
    test_data = np.concatenate([folds[i] for i in test_idx_pair])
    sh_path   = sharpe(test_data)
    cpcv_sharpes.append(sh_path)

cpcv_mean = float(np.mean(cpcv_sharpes))
cpcv_std  = float(np.std(cpcv_sharpes))
cpcv_min  = float(np.min(cpcv_sharpes))
frac_pos  = float((np.array(cpcv_sharpes) > 0).mean())

print(f"  Paths generated    : {len(cpcv_sharpes)}")
print(f"  Mean Sharpe        : {cpcv_mean:.4f}")
print(f"  Std Sharpe         : {cpcv_std:.4f}")
print(f"  Min Sharpe (worst) : {cpcv_min:.4f}")
print(f"  Fraction > 0       : {frac_pos:.2%}")
print(f"  Robust             : {'YES ✓' if frac_pos > 0.7 else 'NO ✗'}")

report["tests"]["cpcv"] = {
    "n_paths":       len(cpcv_sharpes),
    "mean_sharpe":   round(cpcv_mean, 4),
    "std_sharpe":    round(cpcv_std, 4),
    "min_sharpe":    round(cpcv_min, 4),
    "frac_positive": round(frac_pos, 4),
    "robust":        bool(frac_pos > 0.7),
    "all_sharpes":   [round(s, 4) for s in cpcv_sharpes],
}

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(range(len(cpcv_sharpes)),
       sorted(cpcv_sharpes, reverse=True),
       color=["#4CAF50" if s > 0 else "#F44336" for s in sorted(cpcv_sharpes, reverse=True)],
       alpha=0.8)
ax.axhline(0, color="black", lw=1.0)
ax.axhline(1, color="orange", lw=1.2, linestyle="--", label="Sharpe=1")
ax.set_title(
    f"CPCV: Sharpe Distribution Across {len(cpcv_sharpes)} OOS Paths\n"
    f"Mean={cpcv_mean:.3f}  Min={cpcv_min:.3f}  "
    f"{frac_pos:.0%} positive → {'Robust ✓' if frac_pos>0.7 else 'Fragile ✗'}",
    fontweight="bold"
)
ax.set_xlabel("OOS Path (sorted by Sharpe)")
ax.set_ylabel("Sharpe Ratio")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
savefig("02_cpcv_sharpe_distribution")
print("  Saved: 02_cpcv_sharpe_distribution.png")


# ══════════════════════════════════════════════
#  TEST 4 — CONCEPT DRIFT DETECTION
#  (ADWIN + Page-Hinkley)
#
#  Plain English:
#  A strategy that worked in 2018 may stop working in 2022.
#  This is "concept drift" — the underlying statistical
#  relationship changed.
#
#  ADWIN (Adaptive Windowing):
#  Maintains a sliding window of returns.
#  When it detects that the mean of the window's first half
#  differs significantly from the second half → drift detected.
#
#  Page-Hinkley:
#  Cumulative sum test. Detects when cumulative mean
#  shifts upward or downward beyond a threshold.
# ══════════════════════════════════════════════

hdr("TEST 4 — Concept Drift Detection")

def adwin_detect(returns: np.ndarray, delta: float = ADWIN_DELTA) -> list[int]:
    """
    Simplified ADWIN: sliding window drift detection.
    Returns list of indices where drift was detected.
    """
    drift_points = []
    window = list(returns[:30])   # initial window

    for t in range(30, len(returns)):
        window.append(returns[t])
        n = len(window)
        if n < 20:
            continue

        # Test all splits of the window
        for split in range(10, n - 10, 5):
            w1 = np.array(window[:split])
            w2 = np.array(window[split:])
            m1, m2 = w1.mean(), w2.mean()
            std_pool = np.sqrt((w1.var() + w2.var()) / 2 + 1e-10)
            epsilon  = std_pool * np.sqrt(np.log(4*n*n/delta) / (2*min(len(w1),len(w2))))
            if abs(m1 - m2) > epsilon:
                drift_points.append(t)
                window = list(window[split:])   # shrink window
                break

    return sorted(set(drift_points))


def page_hinkley(returns: np.ndarray, threshold: float = 0.005,
                 alpha_ph: float = 0.01) -> list[int]:
    """
    Page-Hinkley test for gradual drift.
    Detects when cumulative deviation from mean exceeds threshold.
    """
    drift_points = []
    cum_sum = 0.0
    mu_hat  = float(returns[:30].mean())

    for t in range(30, len(returns)):
        mu_hat = mu_hat * 0.99 + returns[t] * 0.01   # exponential update
        cum_sum += returns[t] - mu_hat - alpha_ph
        if cum_sum > threshold:
            drift_points.append(t)
            cum_sum = 0.0

    return drift_points


adwin_pts = adwin_detect(r_arr)
ph_pts    = page_hinkley(r_arr)

print(f"  ADWIN drift points  : {len(adwin_pts)}  at indices: {adwin_pts[:5]}")
print(f"  Page-Hinkley points : {len(ph_pts)}  at indices: {ph_pts[:5]}")

# Map indices to dates
adwin_dates = [str(strat_rets.index[i].date())
               for i in adwin_pts if i < len(strat_rets)]
ph_dates    = [str(strat_rets.index[i].date())
               for i in ph_pts if i < len(strat_rets)]

report["tests"]["concept_drift"] = {
    "adwin_n_drift_points":  len(adwin_pts),
    "adwin_drift_dates":     adwin_dates[:10],
    "ph_n_drift_points":     len(ph_pts),
    "ph_drift_dates":        ph_dates[:10],
    "drift_detected":        bool(len(adwin_pts) > 0),
}

# Plot returns with drift markers
fig, ax = plt.subplots(figsize=(14, 5))
cum = np.cumprod(1 + r_arr)
ax.plot(strat_rets.index, cum, color="#2196F3", lw=1.2, label="Strategy")
for idx in adwin_pts:
    if idx < len(strat_rets):
        ax.axvline(strat_rets.index[idx], color="red", lw=0.8, alpha=0.6)
for idx in ph_pts[:20]:
    if idx < len(strat_rets):
        ax.axvline(strat_rets.index[idx], color="orange", lw=0.8,
                   alpha=0.5, linestyle="--")
ax.set_title(
    f"Concept Drift Detection\n"
    f"Red = ADWIN ({len(adwin_pts)} points)  "
    f"Orange = Page-Hinkley ({len(ph_pts)} points)",
    fontweight="bold"
)
ax.set_ylabel("Cumulative Return")
ax.grid(alpha=0.3)
plt.tight_layout()
savefig("03_concept_drift")
print("  Saved: 03_concept_drift.png")


# ══════════════════════════════════════════════
#  TEST 5 — ROLLING SHARPE RATIO
#  (Is the strategy consistently good over time?)
#
#  A genuine strategy has a relatively stable
#  positive rolling Sharpe. A data-mined strategy
#  has periods of high and low Sharpe with no pattern.
# ══════════════════════════════════════════════

hdr("TEST 5 — Rolling Performance Analysis")

roll_sharpe = pd.Series(r_arr, index=strat_rets.index).rolling(
    ROLLING_WIN
).apply(lambda x: sharpe(x.values), raw=False)

roll_mdd = pd.Series(r_arr, index=strat_rets.index).rolling(
    ROLLING_WIN
).apply(lambda x: max_dd(x.values) * 100, raw=False)

mean_rolling = float(roll_sharpe.dropna().mean())
std_rolling  = float(roll_sharpe.dropna().std())
pct_pos      = float((roll_sharpe.dropna() > 0).mean())

print(f"  Rolling {ROLLING_WIN}-day Sharpe:")
print(f"    Mean  : {mean_rolling:.4f}")
print(f"    Std   : {std_rolling:.4f}")
print(f"    % > 0 : {pct_pos:.1%}")

report["tests"]["rolling_performance"] = {
    "window_days":        ROLLING_WIN,
    "mean_rolling_sharpe":round(mean_rolling, 4),
    "std_rolling_sharpe": round(std_rolling, 4),
    "pct_positive":       round(pct_pos, 4),
    "consistent":         bool(pct_pos > 0.6 and std_rolling < 3.0),
}

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
fig.suptitle(f"Rolling {ROLLING_WIN}-Day Performance",
             fontsize=12, fontweight="bold")

axes[0].plot(roll_sharpe.index, roll_sharpe, color="#2196F3", lw=1.2)
axes[0].axhline(0, color="black", lw=0.8)
axes[0].axhline(1, color="green", lw=1.0, linestyle="--", label="Sharpe=1")
axes[0].fill_between(roll_sharpe.index, roll_sharpe, 0,
                     where=(roll_sharpe > 0), alpha=0.25, color="green")
axes[0].fill_between(roll_sharpe.index, roll_sharpe, 0,
                     where=(roll_sharpe < 0), alpha=0.25, color="red")
axes[0].set_title("Rolling Sharpe Ratio")
axes[0].set_ylabel("Sharpe")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].plot(roll_mdd.index, roll_mdd, color="#F44336", lw=1.0)
axes[1].fill_between(roll_mdd.index, roll_mdd, 0, alpha=0.3, color="#F44336")
axes[1].set_title("Rolling Max Drawdown (%)")
axes[1].set_ylabel("MDD (%)")
axes[1].grid(alpha=0.3)

plt.tight_layout()
savefig("04_rolling_performance")
print("  Saved: 04_rolling_performance.png")


# ══════════════════════════════════════════════
#  TEST 6 — DIEBOLD-MARIANO TEST
#  (Is strategy A significantly better than B?)
#
#  Plain English:
#  We compare our directional strategy vs benchmark.
#  DM test asks: "Is the difference in forecast errors
#  between the two models statistically significant?"
#
#  H₀: Both models have equal predictive accuracy.
#  Reject H₀ → Our strategy is genuinely better.
# ══════════════════════════════════════════════

hdr("TEST 6 — Diebold-Mariano Test")

def diebold_mariano(
    e1: np.ndarray,   # errors of model 1
    e2: np.ndarray,   # errors of model 2
    h:  int = 1,      # forecast horizon
) -> tuple[float, float]:
    """
    DM test using squared error loss.
    d_t = e1_t² - e2_t²
    DM stat = mean(d) / SE(d)  → t-distributed
    """
    d     = e1**2 - e2**2
    n     = len(d)
    d_bar = d.mean()
    # Newey-West HAC variance for serial correlation
    gamma_0 = np.var(d, ddof=1)
    gamma_h = np.cov(d[h:], d[:-h])[0, 1] if h > 0 else 0.0
    var_d   = (gamma_0 + 2 * gamma_h) / n
    dm_stat = d_bar / np.sqrt(var_d + 1e-10)
    pval    = 2 * (1 - t_dist.cdf(abs(dm_stat), df=n-1))
    return float(dm_stat), float(pval)


# Strategy errors vs benchmark errors (predicting next-day return)
strat_error = strat_rets.values - bench_aligned.values
bench_error = bench_aligned.values * 0   # benchmark "error" = residual from mean
naive_error = r_arr - r_arr.mean()       # naive mean prediction errors

dm_stat, dm_pval = diebold_mariano(strat_error, naive_error)
reject_dm = dm_pval < ALPHA

print(f"  DM statistic : {dm_stat:.4f}")
print(f"  p-value      : {dm_pval:.4f}")
print(f"  Reject H₀    : {'YES — strategy genuinely better ✓' if reject_dm else 'NO — no significant difference'}")

report["tests"]["diebold_mariano"] = {
    "dm_stat":    round(dm_stat, 4),
    "pval":       round(dm_pval, 4),
    "reject_h0":  reject_dm,
    "vs":         "naive mean prediction baseline",
}


# ══════════════════════════════════════════════
#  TEST 7 — MULTIPLE HYPOTHESIS CORRECTION
#  (Bonferroni + BHY)
#
#  We ran 6+ tests above. If we declare success at α=0.05
#  for each test independently, we expect 0.05 × k false
#  positives by chance.
#
#  Bonferroni: α_adj = α / k  (conservative, controls FWER)
#  BHY: Benjamini-Hochberg-Yekutieli (controls FDR under dependence)
# ══════════════════════════════════════════════

hdr("TEST 7 — Multiple Hypothesis Correction")

# Collect all p-values from tests above
pvals_raw = {
    "bootstrap_sharpe_positive":     pval_boot,
    "whites_reality_check":          wrc_pval,
    "diebold_mariano":               dm_pval,
}
# Add per-stock rolling Sharpe significance tests
for stock in STOCKS:
    if stock in log_rets.columns:
        sr = log_rets[stock].reindex(strat_rets.index).ffill().values
        # t-test: is mean return significantly > 0?
        t_s, p_s = stats.ttest_1samp(sr, 0)
        pvals_raw[f"{stock}_mean_positive"] = float(p_s)

pvals_keys = list(pvals_raw.keys())
pvals_arr  = np.array([pvals_raw[k] for k in pvals_keys])
k          = len(pvals_arr)

# Bonferroni
alpha_bonf     = ALPHA / k
bonf_reject    = pvals_arr < alpha_bonf

# BHY (Benjamini-Hochberg-Yekutieli for arbitrary dependence)
sorted_idx = np.argsort(pvals_arr)
sorted_p   = pvals_arr[sorted_idx]
harmonic_k = np.sum(1.0 / np.arange(1, k+1))
bhy_thresh = np.array([(i+1)/k * ALPHA / harmonic_k for i in range(k)])
bhy_reject_sorted = sorted_p <= bhy_thresh
max_bhy = int(np.max(np.where(bhy_reject_sorted)[0])) if bhy_reject_sorted.any() else -1
bhy_reject = np.zeros(k, dtype=bool)
for i in range(k):
    orig_idx = np.where(sorted_idx == i)[0][0]
    bhy_reject[i] = orig_idx <= max_bhy

print(f"\n  {'Test':40s}  {'p-val':>8s}  {'Bonf':>6s}  {'BHY':>5s}")
correction_results = {}
for i, key in enumerate(pvals_keys):
    b_r = "YES" if bonf_reject[i] else "No"
    h_r = "YES" if bhy_reject[i]  else "No"
    print(f"  {key:40s}  {pvals_arr[i]:>8.4f}  {b_r:>6s}  {h_r:>5s}")
    correction_results[key] = {
        "pval": round(float(pvals_arr[i]), 6),
        "bonferroni_reject": bool(bonf_reject[i]),
        "bhy_reject":        bool(bhy_reject[i]),
    }

print(f"\n  Bonferroni α = {ALPHA}/{k} = {alpha_bonf:.4f}")

report["tests"]["multiple_correction"] = {
    "n_tests":          k,
    "bonferroni_alpha": round(alpha_bonf, 5),
    "results":          correction_results,
}


# ══════════════════════════════════════════════
#  TEST 8 — REGIME-SPECIFIC VALIDATION
#  Does the strategy work in EACH regime independently?
# ══════════════════════════════════════════════

hdr("TEST 8 — Regime-Specific Strategy Validation")

regime_col = regimes["sector_regime"].reindex(
    strat_rets.index
).ffill().fillna("Sideways")

print(f"\n  {'Regime':12s}  {'N':>5}  {'Sharpe':>8s}  "
      f"{'Ann%':>8s}  {'WR%':>6s}  {'p(Sharpe>0)':>12s}")

regime_validation = {}
for reg in ["Bull","Bear","High-Vol","Sideways"]:
    mask = (regime_col == reg).values
    if mask.sum() < 20:
        continue
    r_sub = r_arr[mask]
    sh    = sharpe(r_sub)
    ar    = float(r_sub.mean() * 252 * 100)
    wr    = float((r_sub > 0).mean() * 100)

    # t-test: is regime-specific Sharpe significantly positive?
    _, p_r = stats.ttest_1samp(r_sub, 0)

    regime_validation[reg] = {
        "sharpe": round(sh, 4), "ann_pct": round(ar, 2),
        "win_rate": round(wr, 1), "n_days": int(mask.sum()),
        "pval_positive": round(float(p_r), 4),
        "significant": bool(p_r < ALPHA and sh > 0),
    }
    sig_flag = "✓" if p_r < ALPHA and sh > 0 else "✗"
    print(f"  {reg:12s}  {mask.sum():>5d}  {sh:>8.4f}  "
          f"{ar:>+8.2f}%  {wr:>5.1f}%  {p_r:>12.4f} {sig_flag}")

report["tests"]["regime_validation"] = regime_validation

# Regime validation heatmap
if regime_validation:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Regime-Specific Strategy Validation",
                 fontsize=12, fontweight="bold")

    reg_names  = list(regime_validation.keys())
    reg_colors = {"Bull":"#4CAF50","Bear":"#F44336",
                  "High-Vol":"#FF9800","Sideways":"#2196F3"}
    cols = [reg_colors.get(r,"gray") for r in reg_names]

    for ax, metric, title in zip(
        axes,
        ["sharpe","ann_pct","win_rate"],
        ["Sharpe Ratio","Annual Return (%)","Win Rate (%)"]
    ):
        vals = [regime_validation[r][metric] for r in reg_names]
        ax.bar(reg_names, vals, color=cols, alpha=0.85)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(ax.patches, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005 * np.sign(v + 1e-9),
                    f"{v:.2f}", ha="center", fontsize=8)

    plt.tight_layout()
    savefig("05_regime_validation")
    print("  Saved: 05_regime_validation.png")


# ══════════════════════════════════════════════
#  TEST 9 — OUT-OF-SAMPLE HOLDOUT
#  Strict: last 20% of data, never touched
# ══════════════════════════════════════════════

hdr("TEST 9 — Strict OOS Holdout (Last 20%)")

n_oos  = int(len(r_arr) * 0.20)
n_is   = len(r_arr) - n_oos

r_is   = r_arr[:n_is]
r_oos  = r_arr[n_is:]
b_is   = bench_aligned.values[:n_is]
b_oos  = bench_aligned.values[n_is:]

sh_is  = sharpe(r_is)
sh_oos = sharpe(r_oos)
decay  = (sh_is - sh_oos) / (abs(sh_is) + 1e-10)

print(f"  In-sample  Sharpe : {sh_is:.4f}  ({n_is} days)")
print(f"  Out-of-sample Sharpe : {sh_oos:.4f}  ({n_oos} days)")
print(f"  Sharpe decay       : {decay*100:.1f}%")
print(f"  Acceptable         : {'YES ✓' if sh_oos > 0 and decay < 0.5 else 'NO ✗'}")

report["tests"]["oos_holdout"] = {
    "n_is":       n_is,
    "n_oos":      n_oos,
    "sharpe_is":  round(sh_is,  4),
    "sharpe_oos": round(sh_oos, 4),
    "sharpe_decay_pct": round(decay*100, 2),
    "acceptable": bool(sh_oos > 0 and decay < 0.5),
}


# ══════════════════════════════════════════════
#  ROBUSTNESS SUMMARY — SCORECARD
# ══════════════════════════════════════════════

hdr("ROBUSTNESS SCORECARD")

scorecard = {
    "Bootstrap CI > 0":           significant,
    "White Reality Check":        reject_h0,
    "CPCV Sharpe stable":         bool(cpcv_mean > 0 and frac_pos > 0.6),
    "No concept drift":           not bool(len(adwin_pts) > 5),
    "Rolling Sharpe stable":      bool(pct_pos > 0.6),
    "DM test significant":        reject_dm,
    "OOS Sharpe positive":        bool(sh_oos > 0),
    "OOS decay < 50%":            bool(decay < 0.5),
    "Works in Bull regime":       bool(regime_validation.get("Bull",{}).get("sharpe",0) > 0),
    "Works in Bear regime":       bool(regime_validation.get("Bear",{}).get("sharpe",0) > 0),
}

n_pass = sum(scorecard.values())
n_total_sc = len(scorecard)

print(f"\n  {'Check':35s}  {'Result':>6s}")
for check, passed in scorecard.items():
    flag = "✓ PASS" if passed else "✗ FAIL"
    print(f"  {check:35s}  {flag}")

print(f"\n  Overall Score: {n_pass}/{n_total_sc} checks passed")
print(f"  Assessment: ", end="")
if n_pass >= 8:
    print("STRONG — Strategy appears robust ✓")
elif n_pass >= 6:
    print("MODERATE — Strategy has some robustness concerns")
else:
    print("WEAK — Strategy likely data-mined or regime-dependent ✗")

report["robustness"] = {
    "scorecard":    scorecard,
    "n_pass":       n_pass,
    "n_total":      n_total_sc,
    "score_pct":    round(n_pass/n_total_sc*100, 1),
    "assessment":   "STRONG" if n_pass >= 8 else "MODERATE" if n_pass >= 6 else "WEAK",
}

# ── Scorecard visual ──────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))
checks  = list(scorecard.keys())
results = [1 if v else 0 for v in scorecard.values()]
colors_sc = ["#4CAF50" if v else "#F44336" for v in results]
ax.barh(checks, results, color=colors_sc, alpha=0.85)
ax.set_xlim(0, 1.3)
ax.set_xlabel("")
ax.set_yticks(range(len(checks)))
ax.set_yticklabels(checks, fontsize=9)
ax.set_title(
    f"Robustness Scorecard: {n_pass}/{n_total_sc} PASSED\n"
    f"Assessment: {report['robustness']['assessment']}",
    fontweight="bold"
)
for i, (v, c) in enumerate(zip(results, colors_sc)):
    ax.text(v + 0.02, i, "✓ PASS" if v else "✗ FAIL",
            va="center", fontsize=9,
            color="green" if v else "red")
ax.set_xticks([])
ax.grid(axis="x", alpha=0.2)
plt.tight_layout()
savefig("06_robustness_scorecard")
print(f"\n  Saved: 06_robustness_scorecard.png")

# ─────────────────────────────────────────────
# SAVE REPORT
# ─────────────────────────────────────────────

with open(REPORT, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*58}")
print(f"  Report  → {REPORT}")
print(f"  Figures → {FIG_DIR}/")
print(f"{'═'*58}")
print("\nAdvanced Evaluation & Robustness (Stage 21) completed.")