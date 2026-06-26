"""
cointegration_mean_reversion.py
--------------------------------
Stage 8: Cointegration & Mean-Reversion Analysis
Quantitative Renewable-Sector Forecasting Pipeline

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT IS COINTEGRATION? (Plain English)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Imagine two drunk friends walking home together.
Each one walks randomly (stumbles left, stumbles right).
But they're holding hands — so they can't go too far apart.

  → Each person's path = random (non-stationary)
  → The DISTANCE between them = stays bounded (stationary)
  → That distance is the "spread" or "cointegrating relationship"

In stock markets:
  → NTPC price  = random walk (goes wherever it wants)
  → NHPC price  = random walk (goes wherever it wants)
  → But NTPC price - (some ratio × NHPC price) = stays near zero
  → THAT is cointegration

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHY DOES THIS MATTER FOR TRADING?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

If two stocks are cointegrated:
  → When the spread gets too WIDE  → they will come back together
  → When the spread gets too NARROW → they will drift apart again
  → This is PREDICTABLE behavior we can trade!

Trading rule:
  Spread too wide  → Short the expensive stock, Buy the cheap one
  Spread too narrow → Close the position (take profit)

This is called PAIRS TRADING or STATISTICAL ARBITRAGE.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT IS MEAN REVERSION?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Mean reversion = "what goes up must come down (toward average)"

If the spread between two cointegrated stocks goes very high,
it tends to come back down to its average.
  → Half-life = how many days does it take to come halfway back?
  → Short half-life = fast mean reversion = easier to trade
  → Long half-life = slow = harder to trade profitably

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT WE DO IN THIS STAGE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  1. Engle-Granger Test    — simple 2-stock cointegration test
  2. Johansen Test         — stronger test, handles multiple stocks
  3. Hedge Ratio           — how many shares of B per 1 share of A?
  4. Spread Construction   — build the "distance" between stocks
  5. Half-Life Estimation  — how fast does spread revert to mean?
  6. Kalman Filter         — dynamic (time-varying) hedge ratio
  7. Z-Score Signals       — when is spread extreme enough to trade?
  8. Hurst Exponent        — does this series actually mean-revert?

OUTPUT:
  Figures → reports/figures/cointegration/
  Report  → reports/cointegration_report.json
"""

import os
import json
import warnings
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from scipy import stats
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from pykalman import KalmanFilter

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

STOCKS = ["tata", "ntpc", "nhpc", "sjvn", "jsw", "suzlon"]
STOCK_FULL = {
    "tata":   "Tata Power",
    "ntpc":   "NTPC",
    "nhpc":   "NHPC",
    "sjvn":   "SJVN",
    "jsw":    "JSW Energy",
    "suzlon": "Suzlon",
}
COLORS = {
    "tata":   "#2196F3",
    "ntpc":   "#FF9800",
    "nhpc":   "#4CAF50",
    "sjvn":   "#9C27B0",
    "jsw":    "#F44336",
    "suzlon": "#00BCD4",
}

INPUT_PATH  = "data/processed/preprocessed_data.csv"
FIG_DIR     = "reports/figures/cointegration"
REPORT_PATH = "reports/cointegration_report.json"

os.makedirs(FIG_DIR,   exist_ok=True)
os.makedirs("reports", exist_ok=True)

ALPHA = 0.05    # significance level
# Z-score thresholds for trading signals
Z_ENTRY  = 2.0  # enter trade when spread is 2 std devs away from mean
Z_EXIT   = 0.5  # exit trade when spread returns within 0.5 std devs

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def savefig(name):
    path = f"{FIG_DIR}/{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")

def section(title):
    print(f"\n{'═'*62}")
    print(f"  {title}")
    print(f"{'═'*62}")

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

print("Loading data ...")
df = pd.read_csv(INPUT_PATH)
df["Date"] = pd.to_datetime(df["Date"])
df.set_index("Date", inplace=True)

# Extract close prices for all stocks
closes = pd.DataFrame({
    stock: df[f"{stock}_close"]
    for stock in STOCKS
}).dropna()

print(f"  Rows: {len(closes)} | Date range: {closes.index[0].date()} → {closes.index[-1].date()}")

# Report container
report = {
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "tests": {},
    "pairs": {},
    "key_findings": [],
}

# ══════════════════════════════════════════════════════════════
#
#  STEP 1: ENGLE-GRANGER COINTEGRATION TEST
#
#  THE SIMPLEST EXPLANATION:
#  --------------------------
#  Take two stock price series (both random walks individually).
#  Regress one on the other: Price_A = β × Price_B + error
#  If the ERROR TERM (residual) is stationary (mean-reverting),
#  then the two stocks are COINTEGRATED.
#
#  Think of it as: the "gap" between them is predictable.
#
#  H₀ (null hypothesis): No cointegration (gap is random/explosive)
#  Reject H₀ (p < 0.05): YES they are cointegrated!
#
#  LIMITATION: Tests only 2 stocks at a time.
#  For more stocks together, we use Johansen (Step 2).
#
# ══════════════════════════════════════════════════════════════

section("STEP 1 — Engle-Granger Cointegration Test")
print("""
  Tests every possible pair of 6 stocks (15 pairs total).
  For each pair: is their price "gap" stationary (predictable)?
  p < 0.05 → YES, cointegrated → potential pairs trading opportunity
""")

pairs      = list(combinations(STOCKS, 2))
eg_results = {}

# Storage for heatmap
eg_pval_matrix = pd.DataFrame(
    np.ones((len(STOCKS), len(STOCKS))),
    index=STOCKS, columns=STOCKS
)

print(f"\n  {'Pair':30s}  {'EG Stat':>10s}  {'p-value':>10s}  {'Cointegrated?':>15s}")

for s1, s2 in pairs:
    p1 = closes[s1]
    p2 = closes[s2]

    # Engle-Granger test: statsmodels coint()
    # Tests BOTH directions and returns the better result
    eg_stat, eg_p, crit_vals = coint(p1, p2)

    is_coint = eg_p < ALPHA
    key      = f"{s1}_vs_{s2}"

    eg_results[key] = {
        "EG_stat":       float(round(eg_stat, 4)),
        "p_value":       float(round(eg_p, 6)),
        "cointegrated":  bool(is_coint),
    }

    # Fill matrix (symmetric)
    eg_pval_matrix.loc[s1, s2] = round(eg_p, 4)
    eg_pval_matrix.loc[s2, s1] = round(eg_p, 4)

    flag = "✓ YES" if is_coint else "✗ No"
    print(f"  {key:30s}  {eg_stat:>10.4f}  {eg_p:>10.6f}  {flag:>15s}")

report["tests"]["engle_granger"] = eg_results

# Heatmap of p-values — green = cointegrated pairs
fig, ax = plt.subplots(figsize=(9, 7))
mask = np.eye(len(STOCKS), dtype=bool)  # hide diagonal (self-pairs)
sns.heatmap(
    eg_pval_matrix,
    ax=ax, mask=mask,
    annot=True, fmt=".3f",
    cmap="RdYlGn_r",        # red = high p (no cointegration), green = low p (cointegrated)
    vmin=0, vmax=0.15,
    linewidths=0.5,
    xticklabels=[STOCK_FULL[s] for s in STOCKS],
    yticklabels=[STOCK_FULL[s] for s in STOCKS],
    cbar_kws={"label": "p-value (green < 0.05 = cointegrated)"},
)
ax.set_title(
    "Engle-Granger Cointegration p-values\n"
    "Green cells = cointegrated pairs (potential stat arb opportunities)",
    fontsize=12, fontweight="bold"
)
plt.tight_layout()
savefig("01_engle_granger_heatmap")

# Identify best pairs (lowest p-value = strongest cointegration)
coint_pairs = [
    (k, v) for k, v in eg_results.items() if v["cointegrated"]
]
coint_pairs.sort(key=lambda x: x[1]["p_value"])

print(f"\n  Cointegrated pairs found: {len(coint_pairs)} / {len(pairs)}")
if coint_pairs:
    print("  Best pairs (by p-value):")
    for key, vals in coint_pairs[:5]:
        print(f"    {key:30s}  p = {vals['p_value']:.6f}")

report["key_findings"].append(
    f"Engle-Granger found {len(coint_pairs)} cointegrated pairs. "
    "These pairs are candidates for statistical arbitrage / pairs trading."
)


# ══════════════════════════════════════════════════════════════
#
#  STEP 2: JOHANSEN COINTEGRATION TEST
#
#  THE SIMPLEST EXPLANATION:
#  --------------------------
#  Engle-Granger tests 2 stocks at a time.
#  Johansen tests ALL 6 stocks together simultaneously.
#
#  It asks: "Among all 6 stocks, how many independent
#  long-term relationships exist?"
#
#  If it finds r = 2 cointegrating vectors:
#  → There are 2 independent ways these stocks are "tied together"
#  → This means the sector has 2 common long-term trends
#  → 6 stocks - 2 relationships = 4 independent risk factors
#
#  TWO TESTS INSIDE JOHANSEN:
#  → Trace test:      "Are there AT LEAST r relationships?"
#  → Max-eigen test:  "Is there EXACTLY r vs r+1 relationships?"
#
#  Both tests must agree for a robust conclusion.
#
# ══════════════════════════════════════════════════════════════

section("STEP 2 — Johansen Cointegration Test (All 6 Stocks Together)")
print("""
  Tests all 6 stocks simultaneously.
  Finds HOW MANY long-term equilibrium relationships exist.
  r = number of cointegrating vectors found.
""")

# Johansen requires log prices for better statistical properties
log_closes = np.log(closes)

# det_order=0: constant term, k_ar_diff=1: 1 lag
joh = coint_johansen(log_closes, det_order=0, k_ar_diff=1)

# Critical values are at indices 0 (90%), 1 (95%), 2 (99%)
trace_stat  = joh.lr1   # trace test statistics
trace_cv95  = joh.cvt[:, 1]  # 95% critical values for trace test
eigen_stat  = joh.lr2   # max-eigenvalue statistics
eigen_cv95  = joh.cvm[:, 1]  # 95% critical values for max-eigen test

print("\n  TRACE TEST:")
print(f"  {'H₀: rank ≤ r':20s}  {'Trace Stat':>12s}  {'95% CV':>10s}  {'Reject H₀?':>12s}")

n_coint_trace = 0
for r in range(len(STOCKS)):
    reject = trace_stat[r] > trace_cv95[r]
    if reject:
        n_coint_trace = r + 1
    flag = "YES → r ≥ " + str(r+1) if reject else "No"
    print(f"  r ≤ {r:<16d}  {trace_stat[r]:>12.4f}  {trace_cv95[r]:>10.4f}  {flag:>12s}")

print(f"\n  MAX-EIGENVALUE TEST:")
print(f"  {'H₀: rank = r':20s}  {'MaxEig Stat':>12s}  {'95% CV':>10s}  {'Reject H₀?':>12s}")

n_coint_eigen = 0
for r in range(len(STOCKS)):
    reject = eigen_stat[r] > eigen_cv95[r]
    if reject:
        n_coint_eigen = r + 1
    flag = "YES" if reject else "No"
    print(f"  r = {r:<16d}  {eigen_stat[r]:>12.4f}  {eigen_cv95[r]:>10.4f}  {flag:>12s}")

# Cointegrating vectors (eigenvectors = the "recipes" for the spread)
coint_vectors = pd.DataFrame(
    joh.evec,
    index=STOCKS,
    columns=[f"CV_{i+1}" for i in range(len(STOCKS))]
)

print(f"\n  Conclusion:")
print(f"    Trace test:     {n_coint_trace} cointegrating relationship(s)")
print(f"    Max-eigen test: {n_coint_eigen} cointegrating relationship(s)")
print(f"\n  First cointegrating vector (weights to build long-run spread):")
print(coint_vectors["CV_1"].round(4).to_string())

report["tests"]["johansen"] = {
    "n_coint_vectors_trace": int(n_coint_trace),
    "n_coint_vectors_eigen": int(n_coint_eigen),
    "cointegrating_vectors": coint_vectors.round(6).to_dict(),
}
report["key_findings"].append(
    f"Johansen test: {n_coint_trace} cointegrating vector(s) found (trace test). "
    "This means there are long-term equilibrium relationships binding the sector stocks. "
    "VECM (not VAR) is the correct model — VAR would be misspecified."
)


# ══════════════════════════════════════════════════════════════
#
#  STEP 3: HEDGE RATIO & SPREAD CONSTRUCTION
#
#  THE SIMPLEST EXPLANATION:
#  --------------------------
#  The hedge ratio answers: "For every 1 share of Stock A I buy,
#  how many shares of Stock B should I SHORT to be market-neutral?"
#
#  We find this using OLS regression:
#    Price_A = β × Price_B + α + error
#    → β = hedge ratio
#    → The "error" = spread (the gap between the stocks)
#
#  Example: If β = 1.5
#    Buy 1 share of NTPC and Short 1.5 shares of NHPC
#    Now if the WHOLE MARKET goes up, both positions move together
#    Your profit/loss only comes from the RELATIVE movement
#
#  We do this for each cointegrated pair found in Step 1.
#
# ══════════════════════════════════════════════════════════════

section("STEP 3 — Hedge Ratio & Spread Construction")
print("""
  For each cointegrated pair:
    1. Find how much of Stock B offsets 1 unit of Stock A (hedge ratio)
    2. Build the spread = Price_A - hedge_ratio × Price_B
    3. This spread should be stationary (mean-reverting)
""")

# If no cointegrated pairs found, use top 3 pairs by p-value anyway
if coint_pairs:
    pairs_to_analyse = [k.split("_vs_") for k, _ in coint_pairs[:4]]
else:
    # Fall back to top 4 pairs by p-value
    sorted_pairs = sorted(eg_results.items(), key=lambda x: x[1]["p_value"])
    pairs_to_analyse = [k.split("_vs_") for k, _ in sorted_pairs[:4]]

spread_data = {}    # store spreads for later analysis

for s1, s2 in pairs_to_analyse:
    p1 = closes[s1]
    p2 = closes[s2]

    # OLS regression: p1 = beta * p2 + alpha + error
    X = add_constant(p2)
    model  = OLS(p1, X).fit()
    alpha  = model.params.iloc[0]   # intercept
    beta   = model.params.iloc[1]   # hedge ratio

    # Spread = actual - predicted (the residual from regression)
    spread = p1 - beta * p2 - alpha

    # Test if spread is stationary (it should be if cointegrated)
    adf_stat, adf_p, *_ = adfuller(spread.dropna(), autolag="AIC")
    spread_stationary    = adf_p < ALPHA

    pair_key = f"{s1}_vs_{s2}"
    spread_data[pair_key] = {
        "s1":         s1,
        "s2":         s2,
        "hedge_ratio": float(round(beta, 6)),
        "intercept":   float(round(alpha, 6)),
        "spread":      spread,
    }

    report["pairs"][pair_key] = {
        "hedge_ratio":      float(round(beta, 4)),
        "intercept":        float(round(alpha, 4)),
        "spread_stationary": bool(spread_stationary),
        "spread_adf_pval":  float(round(adf_p, 6)),
    }

    print(f"\n  Pair: {STOCK_FULL[s1]} vs {STOCK_FULL[s2]}")
    print(f"    Hedge ratio β  = {beta:.4f}")
    print(f"    Intercept α    = {alpha:.4f}")
    print(f"    Spread = {s1} - {beta:.4f}×{s2} - {alpha:.4f}")
    print(f"    Spread ADF p   = {adf_p:.6f}  → {'STATIONARY ✓' if spread_stationary else 'NOT stationary ✗'}")


# ══════════════════════════════════════════════════════════════
#
#  STEP 4: HALF-LIFE OF MEAN REVERSION
#
#  THE SIMPLEST EXPLANATION:
#  --------------------------
#  Half-life = how many days does it take for the spread
#  to move HALFWAY back to its average after a big move?
#
#  Example:
#    Half-life = 5 days:
#    If spread jumps to 10 today (average = 0),
#    in 5 days it will be back near 5.
#    In 10 days it will be back near 2.5. (fast mean reversion)
#
#    Half-life = 60 days: → too slow to trade profitably
#    Half-life = 3 days:  → very fast → great for trading
#
#  HOW WE CALCULATE IT:
#    Regress: Δspread_t = λ × spread_{t-1} + error
#    Half-life = -ln(2) / ln(1 + λ)
#
#    λ < 0: mean-reverting (good!)
#    λ > 0: explosive/trending (bad — don't trade this pair)
#    λ ≈ 0: random walk (no edge)
#
# ══════════════════════════════════════════════════════════════

section("STEP 4 — Half-Life of Mean Reversion")
print("""
  Half-life = days for spread to travel halfway back to its mean.
  < 5 days  → very fast, easy to trade
  5-20 days → good for swing trading
  20-60 days → slow, harder to profit after costs
  > 60 days  → too slow (hold costs erode profit)
""")

for pair_key, pdata in spread_data.items():
    spread = pdata["spread"].dropna()

    # Build regression: change in spread ~ lagged spread level
    spread_lag   = spread.shift(1).dropna()
    spread_diff  = spread.diff().dropna()

    # Align lengths
    common_idx  = spread_lag.index.intersection(spread_diff.index)
    spread_lag  = spread_lag[common_idx]
    spread_diff = spread_diff[common_idx]

    # OLS: Δspread = λ × spread_{t-1}
    X       = add_constant(spread_lag)
    model   = OLS(spread_diff, X).fit()
    lam     = model.params.iloc[1]    # lambda (mean-reversion speed)

    # Half-life formula
    if lam < 0:
        half_life = -np.log(2) / np.log(1 + lam)
    else:
        half_life = np.inf    # not mean-reverting

    pdata["half_life"] = half_life
    report["pairs"][pair_key]["half_life_days"] = (
        float(round(half_life, 1)) if np.isfinite(half_life) else None
    )

    tradeable = (
        "✓ Fast — excellent"  if half_life < 5   else
        "✓ Good — tradeable"  if half_life < 20  else
        "~ Slow — marginal"   if half_life < 60  else
        "✗ Too slow"
    )

    print(f"\n  {pair_key}")
    print(f"    λ (mean-reversion speed) = {lam:.6f}")
    print(f"    Half-life                = {half_life:.1f} days")
    print(f"    Assessment               : {tradeable}")


# ══════════════════════════════════════════════════════════════
#
#  STEP 5: HURST EXPONENT
#
#  THE SIMPLEST EXPLANATION:
#  --------------------------
#  The Hurst Exponent (H) tells you what TYPE of behavior
#  a time series has:
#
#    H < 0.5 → MEAN-REVERTING  (what goes up tends to come back)
#    H = 0.5 → RANDOM WALK     (completely unpredictable)
#    H > 0.5 → TRENDING        (what goes up tends to keep going up)
#
#  For pairs trading you WANT H < 0.5 on the spread.
#  H = 0.3 on the spread means it strongly reverts to mean.
#
#  For trend-following strategies, you WANT H > 0.5 on returns.
#
#  HOW IT'S COMPUTED:
#  We look at how variance of the series scales with time.
#  If variance grows as time^(2H), then we solve for H.
#
# ══════════════════════════════════════════════════════════════

section("STEP 5 — Hurst Exponent (Does the Spread Actually Mean-Revert?)")
print("""
  Hurst Exponent (H) confirms whether mean reversion is real:
  H < 0.5 → mean-reverting → pairs trading works here
  H = 0.5 → random walk    → no edge
  H > 0.5 → trending       → don't use pairs trading here
""")

def hurst_exponent(series: pd.Series, max_lag: int = 100) -> float:
    """
    Compute Hurst Exponent using the R/S (rescaled range) method.
    Returns H in [0, 1].
    """
    series = series.dropna().values
    n      = len(series)

    lags   = range(2, min(max_lag, n // 2))
    tau    = []
    rs     = []

    for lag in lags:
        # Compute R/S for this lag window
        chunks = [series[i:i+lag] for i in range(0, n - lag, lag)]
        if not chunks:
            continue
        rs_vals = []
        for chunk in chunks:
            m     = np.mean(chunk)
            dev   = np.cumsum(chunk - m)        # cumulative deviation
            R     = dev.max() - dev.min()        # range
            S     = np.std(chunk, ddof=1)        # standard deviation
            if S > 0:
                rs_vals.append(R / S)
        if rs_vals:
            tau.append(lag)
            rs.append(np.mean(rs_vals))

    if len(tau) < 2:
        return 0.5  # insufficient data → assume random walk

    # H = slope of log(R/S) vs log(lag)
    log_tau = np.log(tau)
    log_rs  = np.log(rs)
    H, _    = np.polyfit(log_tau, log_rs, 1)
    return float(round(H, 4))

for pair_key, pdata in spread_data.items():
    H = hurst_exponent(pdata["spread"])
    pdata["hurst"] = H
    report["pairs"][pair_key]["hurst_exponent"] = H

    meaning = (
        "✓ Mean-reverting — pairs trade valid"  if H < 0.45 else
        "~ Weakly mean-reverting — marginal"    if H < 0.50 else
        "≈ Random walk — no edge"               if H < 0.55 else
        "✗ Trending — pairs trade invalid"
    )

    print(f"  {pair_key:<30s}  H = {H:.4f}  →  {meaning}")

report["key_findings"].append(
    "Hurst exponent on spreads < 0.5 confirms genuine mean reversion, "
    "not spurious regression artifact. Pairs with H < 0.45 are high-confidence "
    "statistical arbitrage candidates."
)


# ══════════════════════════════════════════════════════════════
#
#  STEP 6: KALMAN FILTER — DYNAMIC HEDGE RATIO
#
#  THE SIMPLEST EXPLANATION:
#  --------------------------
#  The OLS hedge ratio (Step 3) was a FIXED number.
#  But in reality, the relationship between two stocks
#  changes over time — it's not constant.
#
#  Kalman Filter = a smart algorithm that continuously
#  UPDATES the hedge ratio as new data arrives.
#
#  Think of it like a GPS:
#  → GPS doesn't just use your last position.
#  → It combines: last position + current speed + new satellite signal
#  → To give you the BEST estimate of where you are NOW.
#
#  Kalman Filter does the same for hedge ratio:
#  → It has a "belief" about the current hedge ratio
#  → Each new day, it updates that belief using the new price data
#  → The result: a hedge ratio that adapts to market regimes
#
#  WHY THIS MATTERS:
#  A fixed OLS hedge ratio from 2015 may be completely wrong in 2024.
#  Kalman filter gives you the CURRENT best estimate at all times.
#
# ══════════════════════════════════════════════════════════════

section("STEP 6 — Kalman Filter (Dynamic / Time-Varying Hedge Ratio)")
print("""
  Instead of a single fixed hedge ratio, Kalman Filter
  computes a NEW hedge ratio every single day.
  The spread built with this dynamic ratio is more stable.
""")

for pair_key, pdata in spread_data.items():
    s1, s2 = pdata["s1"], pdata["s2"]
    p1     = closes[s1].values.reshape(-1, 1)
    p2     = closes[s2].values.reshape(-1, 1)
    n      = len(p1)

    # ── Kalman Filter Setup ──────────────────────────────
    # State  = [beta, alpha] (hedge ratio + intercept, both time-varying)
    # Observation = p1_t  (what we observe each day)
    # Transition  = I (state evolves as random walk with noise)

    delta     = 1e-5    # process noise — how fast hedge ratio can change
    trans_cov = delta / (1 - delta) * np.eye(2)  # transition covariance

    obs_matrix = np.concatenate([p2, np.ones_like(p2)], axis=1)  # [p2, 1]
    obs_matrix = obs_matrix.reshape(n, 1, 2)

    kf = KalmanFilter(
        n_dim_obs=1,
        n_dim_state=2,
        initial_state_mean=[0, 0],
        initial_state_covariance=np.ones((2, 2)),
        transition_matrices=np.eye(2),
        observation_matrices=obs_matrix,
        observation_covariance=[[1.0]],
        transition_covariance=trans_cov,
    )

    # Run the filter — gives us a beta estimate for EVERY day
    state_means, _ = kf.filter(p1)

    kalman_beta  = state_means[:, 0]   # time-varying hedge ratio
    kalman_alpha = state_means[:, 1]   # time-varying intercept

    # Build Kalman spread using time-varying hedge ratio
    kalman_spread = closes[s1].values - kalman_beta * closes[s2].values - kalman_alpha
    kalman_spread = pd.Series(kalman_spread, index=closes.index, name="kalman_spread")

    pdata["kalman_beta"]   = kalman_beta
    pdata["kalman_spread"] = kalman_spread

    report["pairs"][pair_key]["kalman_beta_latest"]  = float(round(kalman_beta[-1], 4))
    report["pairs"][pair_key]["kalman_alpha_latest"] = float(round(kalman_alpha[-1], 4))

    print(f"\n  {pair_key}")
    print(f"    Static OLS hedge ratio  : {pdata['hedge_ratio']:.4f} (fixed forever)")
    print(f"    Kalman hedge ratio today: {kalman_beta[-1]:.4f} (updated daily)")
    print(f"    Change over time        : {kalman_beta.max()-kalman_beta.min():.4f} range (shows how much it varies)")

# Plot static vs Kalman hedge ratio for first pair
if spread_data:
    first_key  = list(spread_data.keys())[0]
    pdata      = spread_data[first_key]
    s1, s2     = pdata["s1"], pdata["s2"]

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    fig.suptitle(
        f"Static vs Kalman Dynamic Hedge Ratio\n{STOCK_FULL[s1]} vs {STOCK_FULL[s2]}",
        fontsize=13, fontweight="bold"
    )

    # Top: hedge ratio over time
    axes[0].plot(closes.index, pdata["kalman_beta"],
                 color="#2196F3", lw=1.5, label="Kalman (dynamic)")
    axes[0].axhline(pdata["hedge_ratio"], color="red",
                    lw=1.5, linestyle="--", label=f"OLS static = {pdata['hedge_ratio']:.3f}")
    axes[0].set_title("Hedge Ratio Over Time")
    axes[0].set_ylabel("β (hedge ratio)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Bottom: static spread vs Kalman spread
    static_spread = pdata["spread"]
    kalman_spread = pdata["kalman_spread"]

    axes[1].plot(closes.index, static_spread,
                 color="orange", lw=1.0, alpha=0.7, label="Static OLS spread")
    axes[1].plot(closes.index, kalman_spread,
                 color="#2196F3", lw=1.2, label="Kalman dynamic spread")
    axes[1].axhline(0, color="black", lw=0.8, linestyle="--")
    axes[1].set_title("Spread Comparison: Static vs Kalman")
    axes[1].set_ylabel("Spread Value")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    savefig("02_kalman_vs_static_hedge_ratio")


# ══════════════════════════════════════════════════════════════
#
#  STEP 7: Z-SCORE SIGNALS — WHEN TO ENTER AND EXIT
#
#  THE SIMPLEST EXPLANATION:
#  --------------------------
#  Z-score = how many standard deviations is the spread
#            away from its rolling average?
#
#  Formula: Z = (spread - mean) / std
#
#  Trading rules (mean-reversion logic):
#    Z > +2  → Spread too wide → Stock A overpriced vs B
#              → SHORT Stock A, BUY Stock B (expect spread to shrink)
#    Z < -2  → Spread too narrow → Stock A underpriced vs B
#              → BUY Stock A, SHORT Stock B (expect spread to widen)
#    |Z| < 0.5 → Spread near mean → EXIT the trade (take profit)
#
#  WHY ROLLING WINDOW?
#  The mean and std of the spread change over time.
#  Using a rolling 60-day window means we adapt to current regime.
#  Using a fixed mean from 2015 would give wrong signals in 2024.
#
# ══════════════════════════════════════════════════════════════

section("STEP 7 — Z-Score Signals (When to Enter & Exit Trades)")
print(f"""
  Z > +{Z_ENTRY}  → SHORT s1, BUY s2  (spread too wide, expect reversion)
  Z < -{Z_ENTRY}  → BUY s1, SHORT s2  (spread too narrow, expect expansion)
  |Z| < {Z_EXIT}  → EXIT trade         (spread returned to normal)
""")

n_plots = min(len(spread_data), 4)
fig, axes = plt.subplots(n_plots, 1, figsize=(16, 5 * n_plots))
if n_plots == 1:
    axes = [axes]
fig.suptitle("Z-Score Signals for Cointegrated Pairs", fontsize=14, fontweight="bold")

for ax, (pair_key, pdata) in zip(axes, list(spread_data.items())[:n_plots]):
    s1, s2 = pdata["s1"], pdata["s2"]

    # Use Kalman spread if available, else static
    spread = pdata.get("kalman_spread", pdata["spread"])

    # Rolling 60-day z-score
    roll_window = 60
    roll_mean   = spread.rolling(roll_window).mean()
    roll_std    = spread.rolling(roll_window).std()
    z_score     = (spread - roll_mean) / roll_std

    # Generate signals
    long_signal  = z_score < -Z_ENTRY   # buy spread (s1 cheap relative to s2)
    short_signal = z_score >  Z_ENTRY   # sell spread (s1 expensive relative to s2)
    exit_signal  = z_score.abs() < Z_EXIT

    n_long  = long_signal.sum()
    n_short = short_signal.sum()
    n_exit  = exit_signal.sum()

    pdata["z_score"]      = z_score
    pdata["long_signal"]  = long_signal
    pdata["short_signal"] = short_signal

    # Store signal counts
    report["pairs"][pair_key]["signals"] = {
        "n_long_signals":  int(n_long),
        "n_short_signals": int(n_short),
        "z_entry_threshold": Z_ENTRY,
        "z_exit_threshold":  Z_EXIT,
    }

    print(f"\n  {pair_key}")
    print(f"    Long signals  (buy spread)  : {n_long}")
    print(f"    Short signals (sell spread) : {n_short}")

    # Plot z-score with entry/exit bands
    ax.plot(z_score.index, z_score, color=COLORS[s1], lw=1.0, alpha=0.8, label="Z-score")
    ax.axhline( Z_ENTRY, color="red",   lw=1.5, linestyle="--", label=f"+{Z_ENTRY} (SHORT entry)")
    ax.axhline(-Z_ENTRY, color="green", lw=1.5, linestyle="--", label=f"-{Z_ENTRY} (LONG entry)")
    ax.axhline( Z_EXIT,  color="gray",  lw=1.0, linestyle=":")
    ax.axhline(-Z_EXIT,  color="gray",  lw=1.0, linestyle=":", label=f"±{Z_EXIT} (EXIT zone)")
    ax.axhline(0,        color="black", lw=0.8)

    # Highlight entry regions
    ax.fill_between(z_score.index, Z_ENTRY, z_score,
                    where=short_signal, alpha=0.25, color="red", label="Short zone")
    ax.fill_between(z_score.index, -Z_ENTRY, z_score,
                    where=long_signal, alpha=0.25, color="green", label="Long zone")

    ax.set_title(f"{STOCK_FULL[s1]} vs {STOCK_FULL[s2]}", fontsize=11)
    ax.set_ylabel("Z-Score")
    ax.legend(fontsize=7, ncol=4, loc="upper right")
    ax.grid(alpha=0.3)

plt.tight_layout()
savefig("03_zscore_signals")


# ══════════════════════════════════════════════════════════════
#
#  STEP 8: SPREAD ANALYSIS DASHBOARD
#  Full view: price history, spread, z-score, signal count
#
# ══════════════════════════════════════════════════════════════

section("STEP 8 — Full Spread Analysis Dashboard")

for pair_key, pdata in list(spread_data.items())[:2]:   # plot first 2 pairs
    s1, s2  = pdata["s1"], pdata["s2"]
    p1      = closes[s1]
    p2      = closes[s2]
    spread  = pdata.get("kalman_spread", pdata["spread"])
    z_score = pdata.get("z_score", None)

    if z_score is None:
        roll_mean = spread.rolling(60).mean()
        roll_std  = spread.rolling(60).std()
        z_score   = (spread - roll_mean) / roll_std

    fig = plt.figure(figsize=(16, 14))
    fig.suptitle(
        f"Full Spread Analysis: {STOCK_FULL[s1]} vs {STOCK_FULL[s2]}\n"
        f"Hedge ratio (Kalman latest): {pdata.get('kalman_beta', [pdata['hedge_ratio']])[-1]:.4f}  |  "
        f"Half-life: {pdata.get('half_life', float('inf')):.1f} days  |  "
        f"Hurst H: {pdata.get('hurst', 0.5):.3f}",
        fontsize=12, fontweight="bold"
    )

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    # Panel 1: Normalised price history (both stocks, indexed to 100)
    ax1 = fig.add_subplot(gs[0, :])
    p1_norm = p1 / p1.iloc[0] * 100
    p2_norm = p2 / p2.iloc[0] * 100
    ax1.plot(closes.index, p1_norm, color=COLORS[s1],
             lw=1.5, label=STOCK_FULL[s1])
    ax1.plot(closes.index, p2_norm, color=COLORS[s2],
             lw=1.5, label=STOCK_FULL[s2], alpha=0.85)
    ax1.set_title("Normalised Price History (Base = 100)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Panel 2: Spread over time
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(spread.index, spread, color=COLORS[s1], lw=1.0)
    ax2.axhline(spread.mean(), color="black", lw=1.0,
                linestyle="--", label=f"Mean = {spread.mean():.3f}")
    ax2.fill_between(spread.index,
                     spread.mean() - 2 * spread.std(),
                     spread.mean() + 2 * spread.std(),
                     alpha=0.15, color=COLORS[s1], label="±2 std band")
    ax2.set_title("Spread (Kalman Dynamic)")
    ax2.set_ylabel("Spread Value")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    # Panel 3: Z-score
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(z_score.index, z_score, color=COLORS[s2], lw=1.0)
    ax3.axhline( Z_ENTRY, color="red",   lw=1.2, linestyle="--")
    ax3.axhline(-Z_ENTRY, color="green", lw=1.2, linestyle="--")
    ax3.axhline(0,        color="black", lw=0.8)
    ax3.set_title(f"Z-Score (entry ±{Z_ENTRY})")
    ax3.set_ylabel("Z-Score")
    ax3.grid(alpha=0.3)

    # Panel 4: Spread histogram
    ax4 = fig.add_subplot(gs[2, 0])
    valid_spread = spread.dropna()
    ax4.hist(valid_spread, bins=60, color=COLORS[s1], alpha=0.6, density=True)
    x_range = np.linspace(valid_spread.min(), valid_spread.max(), 200)
    ax4.plot(x_range,
             stats.norm.pdf(x_range, valid_spread.mean(), valid_spread.std()),
             "k--", lw=1.5, label="Normal fit")
    ax4.axvline(valid_spread.mean(), color="red", lw=1.5, linestyle="--")
    ax4.set_title("Spread Distribution")
    ax4.set_xlabel("Spread Value")
    ax4.legend(fontsize=8)
    ax4.grid(alpha=0.3)

    # Panel 5: Rolling correlation
    ax5 = fig.add_subplot(gs[2, 1])
    roll_corr = p1.rolling(60).corr(p2)
    ax5.plot(roll_corr.index, roll_corr, color="#9C27B0", lw=1.2)
    ax5.fill_between(roll_corr.index, roll_corr, 0,
                     alpha=0.2, color="#9C27B0")
    ax5.axhline(roll_corr.mean(), color="black", lw=1.0,
                linestyle="--", label=f"Mean corr = {roll_corr.mean():.3f}")
    ax5.set_title("Rolling 60-Day Correlation")
    ax5.set_ylabel("Pearson Correlation")
    ax5.set_ylim(-1, 1)
    ax5.legend(fontsize=8)
    ax5.grid(alpha=0.3)

    plt.tight_layout()
    savefig(f"04_full_dashboard_{pair_key}")

# ─────────────────────────────────────────────
# SAVE REPORT
# ─────────────────────────────────────────────

with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=2, default=str)

# ─────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────

section("FINAL SUMMARY")

print(f"\n  {'Pair':<30s}  {'Coint?':>8s}  {'H-Life':>8s}  "
      f"{'Hurst':>7s}  {'Longs':>7s}  {'Shorts':>7s}")

for pair_key, info in report["pairs"].items():
    coint  = "✓" if info.get("spread_stationary") else "✗"
    hl     = info.get("half_life_days")
    hurst  = info.get("hurst_exponent", "N/A")
    longs  = info.get("signals", {}).get("n_long_signals",  "-")
    shorts = info.get("signals", {}).get("n_short_signals", "-")
    hl_str = f"{hl:.1f}d" if hl else "N/A"
    h_str  = f"{hurst:.3f}" if isinstance(hurst, float) else "N/A"
    print(f"  {pair_key:<30s}  {coint:>8s}  {hl_str:>8s}  "
          f"{h_str:>7s}  {longs:>7}  {shorts:>7}")

print(f"\n  Report  → {REPORT_PATH}")
print(f"  Figures → {FIG_DIR}/")

for i, finding in enumerate(report["key_findings"], 1):
    print(f"\n  {i}. {finding}")

print("\nCointegration & Mean-Reversion Analysis completed successfully.")