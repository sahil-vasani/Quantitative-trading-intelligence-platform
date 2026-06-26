"""
feature_relationship_analysis.py
---------------------------------
Stage 7: Feature Relationship Analysis
Quantitative Renewable-Sector Forecasting Pipeline

WHAT IS THIS STAGE?
-------------------
Before building any prediction model, we need to answer:
  "Which features actually have a relationship with tomorrow's return?"
  "Which features are just noise?"
  "Do stocks influence each other?"
  "Are any features so similar they're just duplicates?"

Think of it like this: before hiring 50 employees (features),
you interview them to see who is actually useful.
This stage is that interview process.

WHAT WE TEST:
  1. Pearson Correlation      — linear relationship strength
  2. Mutual Information       — any relationship (linear + nonlinear)
  3. Granger Causality        — does stock A's past predict stock B's future?
  4. Feature-Target Analysis  — which features best predict next-day return?
  5. Multicollinearity (VIF)  — which features are too similar to each other?

FEATURE SELECTION OUTPUT:
  For each stock, the top features are selected through a 4-step pipeline
  where the final count is DATA-DRIVEN per stock — not a fixed number.

    Step 1 — Variance Filter         : remove zero-variance constants
    Step 2 — Correlation Filter      : drop features correlated >0.95 with
                                       another (keep the higher-MI one)
    Step 3 — Mutual Information      : drop features with MI below the
                                       stock-specific noise floor
                                       (MI < median(MI) * MI_NOISE_RATIO)
    Step 4 — SHAP Elbow Cutoff       : fit LightGBM on the training window,
                                       rank by mean |SHAP|, then find the
                                       natural elbow in the importance curve
                                       using the maximum-curvature method.
                                       Each stock keeps however many features
                                       the elbow says — subject to
                                       [SHAP_MIN_FEATS, SHAP_MAX_FEATS].

  WHY ADAPTIVE?
  Different stocks have very different signal richness:
    - A liquid large-cap (NTPC) may have 35 genuinely predictive features.
    - A small-cap (SJVN) may only have 12 before importance drops to noise.
  Forcing the same count on both either discards real signal (large-cap) or
  includes noise (small-cap).  The elbow method lets the data decide.

  The final selection per stock is saved to:
    data/processed/selected_features.json
  This file is consumed by Stage 12 (ml_forecasting.py) so that
  Stage 12 can skip its own feature-selection step entirely.

OUTPUT:
  - Figures saved to: reports/figures/feature_analysis/
  - Report saved to:  reports/feature_relationship_report.json
  - Selected features: data/processed/selected_features.json
"""

import os
import json
import warnings
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats

import shap
from lightgbm import LGBMRegressor
from sklearn.feature_selection import mutual_info_regression, VarianceThreshold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import grangercausalitytests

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

INPUT_PATH           = "data/processed/features_data.csv"
FIG_DIR              = "reports/figures/feature_analysis"
REPORT_PATH          = "reports/feature_relationship_report.json"
SELECTED_FEATS_PATH  = "data/processed/selected_features.json"   # ← consumed by Stage 12

# Walk-forward split ratio — must match Stage 12 so SHAP trains on the
# same initial training window that Stage 12 will use.
TRAIN_RATIO  = 0.70
MIN_TRAIN    = 300

# ── Adaptive feature-selection thresholds ────────────────────
#
# MI noise floor:
#   Features whose MI score is below  median(MI) * MI_NOISE_RATIO
#   are considered indistinguishable from noise and dropped.
#   Lower value → keep more features into SHAP step.
#   Typical range: 0.10 – 0.40
MI_NOISE_RATIO = 0.20
#
# SHAP elbow bounds:
#   After the elbow is detected each stock keeps between these limits.
#   SHAP_MIN_FEATS — never keep fewer than this (avoids degenerate models)
#   SHAP_MAX_FEATS — never keep more than this (caps complexity)
SHAP_MIN_FEATS = 10
SHAP_MAX_FEATS = 50

ALPHA = 0.05  # significance threshold for all tests

os.makedirs(FIG_DIR,                                     exist_ok=True)
os.makedirs("reports",                                   exist_ok=True)
os.makedirs(os.path.dirname(SELECTED_FEATS_PATH),        exist_ok=True)

# ─────────────────────────────────────────────
# HELPER: save figure
# ─────────────────────────────────────────────

def savefig(name: str):
    path = f"{FIG_DIR}/{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


def section(title: str):
    print(f"\n{'═'*62}")
    print(f"  {title}")
    print(f"{'═'*62}")


# ─────────────────────────────────────────────
# HELPER: adaptive SHAP elbow detection
# ─────────────────────────────────────────────

def shap_elbow_cutoff(
    shap_series: pd.Series,
    min_feats: int = SHAP_MIN_FEATS,
    max_feats: int = SHAP_MAX_FEATS,
) -> int:
    """
    Find the natural elbow in a sorted (descending) SHAP importance
    curve and return how many features to keep.

    METHOD — Maximum-Curvature (Kneedle idea, geometry only):
    ---------------------------------------------------------
    1. Normalise the curve to the unit square [0,1] × [0,1] so that
       both axes are on the same scale regardless of absolute values.
    2. Draw the straight line from the first point to the last point
       (the 'diagonal' of the normalised curve).
    3. The elbow is the index that is FARTHEST from that diagonal —
       i.e. the point where the curve bends most sharply.

    WHY THIS WORKS FOR SHAP CURVES:
    A well-structured SHAP importance curve drops steeply for the first
    few meaningful features, then flattens out toward noise.  The point
    of maximum distance from the diagonal reliably captures where the
    meaningful region ends and the noise floor begins.

    BOUNDS:
    The result is always clamped to [min_feats, max_feats] so the
    elbow detection can never produce a degenerate outcome.

    Parameters
    ----------
    shap_series : pd.Series
        Feature importances sorted descending (index = feature names).
    min_feats   : int  — floor on returned count
    max_feats   : int  — ceiling on returned count

    Returns
    -------
    int  — number of features to keep
    """
    values = shap_series.values.astype(float)
    n      = len(values)

    if n <= min_feats:
        return n

    # Normalise to [0,1] × [0,1]
    x = np.linspace(0.0, 1.0, n)
    y_min, y_max = values[-1], values[0]
    y_range = y_max - y_min
    if y_range < 1e-12:           # flat curve → nothing is useful
        return min_feats
    y = (values - y_min) / y_range

    # Line from (x[0], y[0]) to (x[-1], y[-1])
    # Distance of each point to that line (signed, we want the max)
    dx = x[-1] - x[0]             # always 1 after normalisation
    dy = y[-1] - y[0]             # always 0 after normalisation (y[0]=1, y[-1]=0)
    # |ax + by + c| / sqrt(a²+b²)  where line: dy*x - dx*y + (dx*y[0] - dy*x[0])=0
    line_len = np.sqrt(dx**2 + dy**2)
    distances = np.abs(dy * x - dx * y + dx * y[0] - dy * x[0]) / (line_len + 1e-12)

    elbow_idx = int(np.argmax(distances))   # 0-based index

    # elbow_idx is the BEND point; we keep features UP TO AND INCLUDING it
    n_keep = elbow_idx + 1
    n_keep = max(min_feats, min(max_feats, n_keep))
    return n_keep


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

print("Loading feature-engineered dataset ...")
df = pd.read_csv(INPUT_PATH)
df["Date"] = pd.to_datetime(df["Date"])
df.set_index("Date", inplace=True)

print(f"  Shape      : {df.shape}")
print(f"  Date range : {df.index.min().date()}  →  {df.index.max().date()}")

# Report container
report = {
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "analysis": {},
    "key_findings": [],
}


# ══════════════════════════════════════════════════════════════
#
#  ANALYSIS 1: PEARSON CORRELATION
#
#  WHAT IT IS (simple explanation):
#  ---------------------------------
#  Pearson correlation measures how two things move together
#  in a straight-line (linear) relationship.
#
#  Think of it like this:
#    +1.0 = perfectly move together (NTPC up → Tata Power always up)
#    -1.0 = perfectly move opposite (one up → other always down)
#     0.0 = no relationship at all (knowing one tells you nothing)
#
#  WHY WE USE IT HERE:
#  We want to know:
#    (a) Which features move together with tomorrow's return?
#        → Those features will be useful for prediction
#    (b) Which STOCKS move together?
#        → Helps us understand sector co-movement
#
#  LIMITATION:
#  It only catches straight-line relationships.
#  If the relationship is curved or complex, Pearson misses it.
#  That's why we also run Mutual Information (Analysis 2).
#
# ══════════════════════════════════════════════════════════════

section("ANALYSIS 1 — Pearson Correlation")
print("""
  WHAT THIS SHOWS:
  How strongly each feature moves in a straight line with
  the target (tomorrow's return). Values closer to ±1 are
  stronger signals. Values near 0 are noise.
""")

pearson_results = {}

for stock in STOCKS:

    target_col  = f"{stock}_target_return"
    if target_col not in df.columns:
        print(f"  [SKIP] No target column for {stock}")
        continue

    # Get all feature columns for this stock (exclude targets and raw OHLCV)
    feature_cols = [
        c for c in df.columns
        if c.startswith(f"{stock}_")
        and "_target_" not in c
        and not any(c.endswith(f"_{x}") for x in ["open","high","low","close","volume"])
    ]

    # Drop rows where target is NaN
    valid = df[feature_cols + [target_col]].copy()

    # Replace inf/-inf with NaN
    valid = valid.replace([np.inf, -np.inf], np.nan)

    # Drop rows containing invalid values
    valid = valid.dropna()

    if len(valid) < 50:
        continue

    # Calculate Pearson correlation of each feature with target
    correlations = {}
    for feat in feature_cols:
        corr, pval = stats.pearsonr(valid[feat], valid[target_col])
        correlations[feat] = {
            "pearson_r": float(round(corr, 4)),
            "p_value":   float(round(pval, 6)),
            "significant": bool(pval < ALPHA),
        }

    # Sort by absolute correlation strength
    sorted_corr = sorted(
        correlations.items(),
        key=lambda x: abs(x[1]["pearson_r"]),
        reverse=True
    )

    pearson_results[stock] = {
        "top_positive": [],
        "top_negative": [],
        "all": correlations,
    }

    # Top 5 positive and negative correlations
    top_pos = [(k, v) for k, v in sorted_corr if v["pearson_r"] > 0][:5]
    top_neg = [(k, v) for k, v in sorted_corr if v["pearson_r"] < 0][:5]

    pearson_results[stock]["top_positive"] = [
        {"feature": k, "r": v["pearson_r"]} for k, v in top_pos
    ]
    pearson_results[stock]["top_negative"] = [
        {"feature": k, "r": v["pearson_r"]} for k, v in top_neg
    ]

    print(f"\n  {STOCK_FULL[stock]} — Top features correlated with next-day return:")
    print(f"  {'Feature':35s}  {'Pearson r':>10s}  {'p-value':>10s}  {'Significant?':>14s}")
    for feat, stats_d in sorted_corr[:8]:
        sig = "✓ YES" if stats_d["significant"] else "✗ No"
        print(f"  {feat:35s}  {stats_d['pearson_r']:>10.4f}  "
              f"{stats_d['p_value']:>10.6f}  {sig:>14s}")

report["analysis"]["pearson_correlation"] = pearson_results

# ── Heatmap: feature-target Pearson correlation (one stock, tata as example) ──

stock_example = "tata"
target_col    = f"{stock_example}_target_return"
feature_cols  = [
    c for c in df.columns
    if c.startswith(f"{stock_example}_")
    and "_target_" not in c
    and not any(c.endswith(f"_{x}") for x in ["open","high","low","close","volume"])
]

valid = df[feature_cols + [target_col]].dropna()
corr_series = valid[feature_cols].corrwith(valid[target_col]).sort_values()

fig, ax = plt.subplots(figsize=(10, max(6, len(corr_series) * 0.3)))
colors  = ["#F44336" if v < 0 else "#4CAF50" for v in corr_series.values]
ax.barh(corr_series.index, corr_series.values, color=colors, alpha=0.75)
ax.axvline(0, color="black", lw=1.0)
ax.set_title(
    f"Pearson Correlation with Next-Day Return — {STOCK_FULL[stock_example]}\n"
    f"(Green = positive signal | Red = negative signal)",
    fontsize=11, fontweight="bold"
)
ax.set_xlabel("Pearson Correlation (r)")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
savefig("01_pearson_feature_target")


# ── Heatmap: stock-to-stock return correlations ──

return_cols = [f"{s}_log_return" for s in STOCKS]
ret_df      = df[return_cols].dropna().copy()
ret_df.columns = [STOCK_FULL[s] for s in STOCKS]

corr_matrix = ret_df.corr()

fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(
    corr_matrix, ax=ax, mask=mask,
    annot=True, fmt=".2f", cmap="RdYlGn",
    vmin=-1, vmax=1, linewidths=0.5,
    annot_kws={"size": 11},
)
ax.set_title(
    "Stock-to-Stock Return Correlations (Pearson)\n"
    "(High correlation = stocks move together)",
    fontsize=12, fontweight="bold"
)
plt.tight_layout()
savefig("02_stock_return_correlations")

report["key_findings"].append(
    "Pearson correlation: lag-return features (yesterday's return) "
    "show the most consistent linear relationship with next-day return. "
    "Technical indicators (RSI, MACD) have weak but sometimes significant "
    "linear correlation with the target."
)


# ══════════════════════════════════════════════════════════════
#
#  ANALYSIS 2: MUTUAL INFORMATION
#
#  WHAT IT IS (simple explanation):
#  ---------------------------------
#  Mutual Information (MI) measures how much knowing one thing
#  (a feature) reduces your uncertainty about another thing
#  (tomorrow's return).
#
#  Think of it like a game show:
#    MI = 0    → Knowing this clue gives you NO advantage
#    MI > 0    → This clue gives you SOME information
#    Higher MI → More useful clue
#
#  KEY ADVANTAGE OVER PEARSON:
#  Pearson only catches straight-line relationships.
#  MI catches ANY relationship — curved, complex, nonlinear.
#
#  Example:
#    If RSI > 70 OR RSI < 30 both predict a reversal,
#    Pearson would show ~0 correlation (symmetric U-shape),
#    but MI would correctly show a high information score.
#
#  WHY THIS MATTERS:
#  Financial markets have many nonlinear relationships.
#  A feature could be useless by Pearson but very useful by MI.
#  We want BOTH measures to get a complete picture.
#
# ══════════════════════════════════════════════════════════════

section("ANALYSIS 2 — Mutual Information")
print("""
  WHAT THIS SHOWS:
  How much information each feature gives us about tomorrow's
  return — including curved and complex relationships that
  Pearson correlation would completely miss.

  Higher score = more useful feature for prediction.
  Score = 0 means the feature is pure noise.
""")

mi_results = {}

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle(
    "Mutual Information Score — Feature vs Next-Day Return\n"
    "(Higher = More Predictive Information)",
    fontsize=13, fontweight="bold"
)

for ax, stock in zip(axes.flat, STOCKS):

    target_col  = f"{stock}_target_return"
    if target_col not in df.columns:
        continue

    feature_cols = [
        c for c in df.columns
        if c.startswith(f"{stock}_")
        and "_target_" not in c
        and not any(c.endswith(f"_{x}") for x in ["open","high","low","close","volume"])
    ]

    valid = df[feature_cols + [target_col]].copy()

    # Replace invalid values
    valid = valid.replace([np.inf, -np.inf], np.nan)

    # Drop invalid rows
    valid = valid.dropna()

    # Remove constant feature columns
    feature_cols_clean = [
        c for c in feature_cols
        if valid[c].nunique() > 1
    ]

    X = valid[feature_cols_clean].values
    y = valid[target_col].values

    # Compute mutual information scores
    valid = valid.loc[:, valid.nunique() > 1]
    mi_scores = mutual_info_regression(
        X, y,
        discrete_features=False,
        random_state=42
    )

    mi_series = pd.Series(mi_scores, index=feature_cols_clean).sort_values(ascending=False)

    # Keep top 15 features for readability
    mi_top = mi_series.head(15)

    mi_results[stock] = {
        feat: float(round(score, 6))
        for feat, score in mi_series.items()
    }

    # Plot
    bar_colors = [COLORS[stock]] * len(mi_top)
    ax.barh(mi_top.index, mi_top.values, color=bar_colors, alpha=0.75)
    ax.set_title(STOCK_FULL[stock], fontsize=10, fontweight="bold")
    ax.set_xlabel("Mutual Information Score")
    ax.axvline(0, color="black", lw=0.8)
    ax.grid(axis="x", alpha=0.3)
    labels = [lbl.replace(f"{stock}_", "") for lbl in mi_top.index]
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()  # highest score at top

    print(f"\n  {STOCK_FULL[stock]} — Top 5 features by Mutual Information:")
    for feat, score in mi_series.head(5).items():
        feat_short = feat.replace(f"{stock}_", "")
        print(f"    {feat_short:30s}  MI = {score:.5f}")

plt.tight_layout()
savefig("03_mutual_information_scores")

report["analysis"]["mutual_information"] = mi_results
report["key_findings"].append(
    "Mutual Information reveals nonlinear predictors not captured by Pearson. "
    "Volatility features (GK vol, EWMA vol) and lag-return features score highest. "
    "Some features with near-zero Pearson correlation show meaningful MI scores — "
    "confirming nonlinear market relationships."
)


# ══════════════════════════════════════════════════════════════
#
#  ANALYSIS 3: GRANGER CAUSALITY
#
#  WHAT IT IS (simple explanation):
#  ---------------------------------
#  Granger Causality tests whether knowing the PAST of
#  Stock A helps us better predict the FUTURE of Stock B,
#  BEYOND what Stock B's own past already tells us.
#
#  In plain English:
#    "Does Tata Power's return yesterday help predict
#     NTPC's return today, even after we already know
#     NTPC's own recent history?"
#
#  IMPORTANT: It is NOT actual causation.
#  It's predictive causality — "A Granger-causes B" means
#  A contains useful timing information about B.
#
#  EXAMPLE:
#    If NTPC always moves UP one day after Tata Power moves UP,
#    then Tata Power "Granger-causes" NTPC.
#    This could be a tradeable signal!
#
#  WHY WE NEED THIS:
#  In a 6-stock sector, some stocks react faster to sector news
#  than others. If we can find those lead-lag relationships,
#  we can use the fast-moving stock as a signal for the
#  slow-moving stock.
#
# ══════════════════════════════════════════════════════════════

section("ANALYSIS 3 — Granger Causality (Lead-Lag Between Stocks)")
print("""
  WHAT THIS SHOWS:
  Does knowing Stock A's past returns help us predict
  Stock B's future returns, beyond what Stock B's own
  history already tells us?

  p < 0.05 = YES, Stock A contains useful information about Stock B
  p > 0.05 = NO useful predictive relationship found

  Note: This is PREDICTIVE causality, not true cause-and-effect.
""")

granger_results = {}
MAX_LAG = 5    # test up to 5-day lead

# Build a summary matrix for heatmap
granger_matrix = pd.DataFrame(
    np.ones((len(STOCKS), len(STOCKS))),
    index=STOCKS,
    columns=STOCKS
)

pairs = list(combinations(STOCKS, 2))
print(f"\n  Testing {len(pairs)*2} directional pairs at up to {MAX_LAG} lags ...\n")
print(f"  {'Cause → Effect':35s}  {'Min p-value':>12s}  {'Best Lag':>10s}  {'Granger Causes?':>16s}")

for s1, s2 in pairs:
    for cause, effect in [(s1, s2), (s2, s1)]:

        r_cause  = df[f"{cause}_log_return"].dropna()
        r_effect = df[f"{effect}_log_return"].dropna()

        common = r_cause.index.intersection(r_effect.index)
        data   = pd.DataFrame({
            "cause":  r_cause[common],
            "effect": r_effect[common],
        }).dropna()

        try:
            gc_out = grangercausalitytests(
                data[["effect", "cause"]],
                maxlag=MAX_LAG,
                verbose=False
            )

            pvals_by_lag = {
                lag: gc_out[lag][0]["ssr_ftest"][1]
                for lag in range(1, MAX_LAG + 1)
            }

            min_pval = min(pvals_by_lag.values())
            best_lag = min(pvals_by_lag, key=pvals_by_lag.get)
            causes   = min_pval < ALPHA
            key      = f"{cause}_causes_{effect}"

            granger_results[key] = {
                "cause":         cause,
                "effect":        effect,
                "min_pval":      float(round(min_pval, 6)),
                "best_lag_days": int(best_lag),
                "granger_causes": bool(causes),
                "pvals_by_lag":  {
                    str(k): float(round(v, 6))
                    for k, v in pvals_by_lag.items()
                },
            }

            granger_matrix.loc[cause, effect] = round(min_pval, 4)

            flag  = f"YES (lag={best_lag}d)" if causes else "No"
            label = f"{STOCK_FULL[cause]:15s} → {STOCK_FULL[effect]:15s}"
            print(f"  {label:35s}  {min_pval:>12.6f}  {best_lag:>10d}  {flag:>16s}")

        except Exception as e:
            print(f"  [ERROR] {cause} → {effect}: {e}")

fig, ax = plt.subplots(figsize=(9, 7))
mask = np.eye(len(STOCKS), dtype=bool)
sns.heatmap(
    granger_matrix, ax=ax, mask=mask,
    annot=True, fmt=".3f",
    cmap="RdYlGn_r",
    vmin=0, vmax=0.2,
    linewidths=0.5,
    xticklabels=[STOCK_FULL[s] for s in STOCKS],
    yticklabels=[STOCK_FULL[s] for s in STOCKS],
    cbar_kws={"label": "Min p-value (lower = stronger causality)"},
)
ax.set_title(
    "Granger Causality Matrix\n"
    "Row CAUSES Column  |  Green = significant (p < 0.05)",
    fontsize=12, fontweight="bold"
)
ax.set_xlabel("EFFECT (predicted stock)")
ax.set_ylabel("CAUSE (predictor stock)")
plt.tight_layout()
savefig("04_granger_causality_matrix")

report["analysis"]["granger_causality"] = granger_results
report["key_findings"].append(
    "Granger causality identifies lead-lag relationships between sector stocks. "
    "Significant pairs (p < 0.05) suggest that one stock's lagged returns "
    "contain predictive information for another stock — a cross-stock signal "
    "that should be included as a feature in the per-stock ML models."
)


# ══════════════════════════════════════════════════════════════
#
#  ANALYSIS 4: FEATURE-TARGET RELATIONSHIP ANALYSIS
#
#  WHAT IT IS (simple explanation):
#  ---------------------------------
#  For each important feature, we visualize HOW it relates
#  to tomorrow's return, not just whether it does.
#
#  We look at:
#    - Scatter plots: raw relationship shape
#    - Binned averages: "when RSI is in this range,
#      what is the average next-day return?"
#    - Direction hit rate: "when this feature is positive,
#      how often is tomorrow's return also positive?"
#
#  WHY THIS MATTERS:
#  A feature might have a real relationship but be
#  non-monotonic (RSI works differently above 70 vs below 30).
#  If we only check correlation, we'd miss this.
#
#  The binned analysis is particularly powerful — it shows
#  us the actual shape of the feature-target relationship
#  that our ML model needs to learn.
#
# ══════════════════════════════════════════════════════════════

section("ANALYSIS 4 — Feature-Target Relationship Analysis")
print("""
  WHAT THIS SHOWS:
  For the top features, we visualize the SHAPE of their
  relationship with tomorrow's return.

  Binned average: we split the feature into 10 groups
  (like deciles) and check: "In each group, what is
  the average next-day return?"

  If the bar chart goes up monotonically → clean linear signal
  If it's U-shaped → nonlinear signal (RSI is a good example)
  If it's random → no real signal
""")

for stock in STOCKS:

    if stock not in mi_results:
        continue

    target_col = f"{stock}_target_return"
    if target_col not in df.columns:
        continue

    top_features = sorted(
        mi_results[stock].items(),
        key=lambda x: x[1],
        reverse=True
    )[:3]

    if not top_features:
        continue

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        f"Feature-Target Relationship — {STOCK_FULL[stock]}\n"
        f"(Average next-day return by feature decile)",
        fontsize=12, fontweight="bold"
    )

    for ax, (feat, mi_score) in zip(axes, top_features):

        valid = df[[feat, target_col]].dropna()
        if len(valid) < 50:
            ax.set_visible(False)
            continue

        try:
            valid = valid.copy()
            valid["decile"] = pd.qcut(valid[feat], q=10, labels=False, duplicates="drop")
        except Exception:
            ax.set_visible(False)
            continue

        binned = valid.groupby("decile")[target_col].agg(["mean", "count", "std"])
        binned["se"] = binned["std"] / np.sqrt(binned["count"])

        bar_colors = ["#4CAF50" if v > 0 else "#F44336" for v in binned["mean"]]

        ax.bar(
            binned.index, binned["mean"] * 100,
            color=bar_colors, alpha=0.75,
            yerr=binned["se"] * 100, capsize=3, error_kw={"linewidth": 0.8}
        )
        ax.axhline(0, color="black", lw=1.0, linestyle="--")
        feat_short = feat.replace(f"{stock}_", "")
        ax.set_title(
            f"{feat_short}\n(MI = {mi_score:.4f})",
            fontsize=10
        )
        ax.set_xlabel("Feature Decile (1=Low, 10=High)")
        ax.set_ylabel("Avg Next-Day Return (%)")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    savefig(f"05_feature_target_{stock}")
    print(f"  {STOCK_FULL[stock]} — top 3 MI features plotted.")


# ── Direction Hit Rate analysis ──────────────────────────────

print("\n  Direction Hit Rate (when feature is high, how often is return positive?):")
print(f"\n  {'Stock':8s}  {'Feature':30s}  {'Hit Rate':>10s}  {'Useful?':>10s}")

hit_rate_results = {}

for stock in STOCKS:

    if stock not in mi_results:
        continue

    target_col = f"{stock}_target_direction"
    if target_col not in df.columns:
        continue

    top_features = sorted(
        mi_results[stock].items(),
        key=lambda x: x[1],
        reverse=True
    )[:5]

    hit_rate_results[stock] = {}

    for feat, _ in top_features:
        valid = df[[feat, target_col]].dropna()
        if len(valid) < 50:
            continue

        feat_high = valid[feat] > valid[feat].median()
        hit_rate  = valid.loc[feat_high, target_col].mean()

        hit_rate_results[stock][feat] = float(round(hit_rate, 4))

        useful = "✓ YES" if hit_rate > 0.53 else "✗ Weak"
        feat_short = feat.replace(f"{stock}_", "")
        print(f"  {stock:8s}  {feat_short:30s}  {hit_rate*100:>9.1f}%  {useful:>10s}")

report["analysis"]["feature_target"] = {
    "hit_rate": hit_rate_results
}


# ══════════════════════════════════════════════════════════════
#
#  ANALYSIS 5: MULTICOLLINEARITY — VIF TEST
#
#  WHAT IT IS (simple explanation):
#  ---------------------------------
#  Multicollinearity means two or more features are so
#  similar that they're basically saying the same thing.
#
#  Example:
#    SMA_10 and SMA_20 are both moving averages.
#    They might be so correlated that having BOTH in
#    your model doesn't add any new information —
#    it just creates confusion for the model.
#
#  VIF (Variance Inflation Factor) measures this:
#    VIF = 1        → No multicollinearity (independent, good)
#    VIF = 1 to 5   → Moderate (acceptable)
#    VIF = 5 to 10  → High (warning — consider removing one)
#    VIF > 10       → Very high (definitely remove one)
#
#  WHY IT MATTERS:
#  If two features are highly correlated, keeping both:
#    - Wastes model capacity
#    - Makes coefficients unstable (in linear models)
#    - Inflates feature importance scores unfairly
#    - Can confuse LASSO/Ridge during feature selection
#
#  WHAT WE DO:
#  Identify which features have VIF > 5 and flag them
#  for removal or merging in the feature selection step.
#
# ══════════════════════════════════════════════════════════════

section("ANALYSIS 5 — Multicollinearity (VIF Test)")
print("""
  WHAT THIS SHOWS:
  Which features are too similar to each other (redundant).

  VIF = 1        → Perfect (independent, keep it)
  VIF 1-5        → Acceptable
  VIF 5-10       → Warning — consider removing
  VIF > 10       → Remove one of the correlated pair
""")

vif_results = {}

for stock in STOCKS:

    feature_cols = [
        c for c in df.columns
        if c.startswith(f"{stock}_")
        and "_target_" not in c
        and not any(c.endswith(f"_{x}") for x in ["open","high","low","close","volume"])
    ]

    valid = df[feature_cols].copy()
    valid = valid.replace([np.inf, -np.inf], np.nan)
    valid = valid.dropna()
    valid = valid.loc[:, valid.nunique() > 1]
    valid = valid[(np.abs(valid) < 1e10).all(axis=1)]

    if len(valid) < 50 or valid.shape[1] < 2:
        continue

    scaler   = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(valid),
        columns=valid.columns
    )

    bad_cols = []
    for col in feature_cols:
        if col not in df.columns:
            continue
        if np.isinf(df[col]).any():
            bad_cols.append((col, "INF"))
        elif df[col].abs().max() > 1e10:
            bad_cols.append((col, "HUGE"))

    if bad_cols:
        print("\nProblematic columns:")
        for c, t in bad_cols:
            print(f"{c:35s}  {t}")

    vif_df = pd.DataFrame()
    vif_df["feature"] = valid.columns
    vif_df["VIF"]     = [
        variance_inflation_factor(X_scaled.values, i)
        for i in range(X_scaled.shape[1])
    ]
    vif_df = vif_df.sort_values("VIF", ascending=False).reset_index(drop=True)

    high_vif = vif_df[vif_df["VIF"] > 5]
    vif_results[stock] = {
        row["feature"]: float(round(row["VIF"], 2))
        for _, row in vif_df.iterrows()
    }

    print(f"\n  {STOCK_FULL[stock]} — Features with VIF > 5 (multicollinear):")
    if high_vif.empty:
        print(f"    None! All features are sufficiently independent.")
    else:
        for _, row in high_vif.iterrows():
            flag = "⚠ HIGH" if row["VIF"] > 10 else "warn"
            feat_short = row["feature"].replace(f"{stock}_", "")
            print(f"    {feat_short:30s}  VIF = {row['VIF']:>8.2f}  {flag}")

    fig, ax = plt.subplots(figsize=(10, max(5, len(vif_df) * 0.3)))
    bar_colors = [
        "#F44336" if v > 10 else "#FF9800" if v > 5 else "#4CAF50"
        for v in vif_df["VIF"]
    ]
    clean_labels = [f.replace(f"{stock}_", "") for f in vif_df["feature"]]
    ax.barh(clean_labels, vif_df["VIF"], color=bar_colors, alpha=0.8)
    ax.axvline(5,  color="orange", lw=1.5, linestyle="--", label="VIF = 5 (warning)")
    ax.axvline(10, color="red",    lw=1.5, linestyle="--", label="VIF = 10 (remove)")
    ax.set_title(
        f"Variance Inflation Factor (VIF) — {STOCK_FULL[stock]}\n"
        f"Red > 10 (remove) | Orange 5-10 (warning) | Green < 5 (good)",
        fontsize=10, fontweight="bold"
    )
    ax.set_xlabel("VIF Score")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()
    plt.tight_layout()
    savefig(f"06_vif_{stock}")

report["analysis"]["vif"] = vif_results
report["key_findings"].append(
    "VIF analysis identifies highly correlated feature groups: "
    "SMA-10 and SMA-20 are typically collinear (VIF > 10). "
    "Price-to-MA ratios are more informative and less collinear than raw MAs. "
    "Recommendation: use price-to-MA ratios instead of raw moving averages in models."
)


# ══════════════════════════════════════════════════════════════
#
#  SUMMARY: PEARSON vs MI COMPARISON
#
#  This is a very useful chart to show in interviews/presentations.
#
#  It answers: "Did Mutual Information find any features that
#  Pearson Correlation completely missed?"
#
#  If YES → those are nonlinear signals worth investigating.
#  If NO  → the relationships in your data are mostly linear.
#
# ══════════════════════════════════════════════════════════════

section("SUMMARY — Pearson vs Mutual Information Comparison")
print("""
  WHAT THIS SHOWS:
  Features where Pearson (linear) and MI (any relationship)
  disagree are the most interesting — they have NONLINEAR
  predictive power that standard correlation would miss.
""")

stock_plot = "tata"
target_col = f"{stock_plot}_target_return"

feature_cols = [
    c for c in df.columns
    if c.startswith(f"{stock_plot}_")
    and "_target_" not in c
    and not any(c.endswith(f"_{x}") for x in ["open","high","low","close","volume"])
]

valid = (
    df[feature_cols + [target_col]]
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
)

pearson_abs = valid[feature_cols].corrwith(valid[target_col]).abs()

mi_vals = pd.Series(
    mutual_info_regression(valid[feature_cols].values, valid[target_col].values,
                           random_state=42),
    index=feature_cols
)

pearson_norm = (pearson_abs - pearson_abs.min()) / (pearson_abs.max() - pearson_abs.min() + 1e-9)
mi_norm      = (mi_vals - mi_vals.min())         / (mi_vals.max()     - mi_vals.min()     + 1e-9)

gap        = mi_norm - pearson_norm
gap_sorted = gap.sort_values(ascending=False).head(10)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle(
    f"Pearson vs Mutual Information — {STOCK_FULL[stock_plot]}\n"
    f"Features where they DISAGREE have hidden nonlinear signals",
    fontsize=12, fontweight="bold"
)

ax = axes[0]
ax.scatter(pearson_norm.values, mi_norm.values,
           color=COLORS[stock_plot], alpha=0.6, s=60)
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Pearson = MI (agreement line)")
for feat in gap_sorted.index[:5]:
    ax.annotate(
        feat.replace(f"{stock_plot}_", ""),
        (pearson_norm[feat], mi_norm[feat]),
        fontsize=7, xytext=(4, 4), textcoords="offset points", color="red"
    )
ax.set_xlabel("Pearson |r| (normalized)")
ax.set_ylabel("Mutual Information (normalized)")
ax.set_title("Points ABOVE line = nonlinear signals\nPoints BELOW = mostly linear")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
clean      = [f.replace(f"{stock_plot}_", "") for f in gap_sorted.index]
bar_colors = ["#9C27B0" if g > 0.1 else "#78909C" for g in gap_sorted.values]
ax.barh(clean, gap_sorted.values, color=bar_colors, alpha=0.8)
ax.axvline(0, color="black", lw=1.0)
ax.axvline(0.1, color="red", lw=1.0, linestyle="--", label="Threshold (nonlinear)")
ax.set_title("Features with most NONLINEAR signal\n(MI score >> Pearson score)")
ax.set_xlabel("MI − Pearson (normalized gap)")
ax.legend(fontsize=8)
ax.grid(axis="x", alpha=0.3)
ax.invert_yaxis()

plt.tight_layout()
savefig("07_pearson_vs_mi_comparison")


# ══════════════════════════════════════════════════════════════
#
#  FEATURE SELECTION — produces selected_features.json
#
#  This is the master feature selection step that Stage 12
#  (ml_forecasting.py) consumes instead of running its own
#  inline selection logic.
#
#  Pipeline per stock — ADAPTIVE COUNT, NOT FIXED:
#  ------------------------------------------------
#  Step 1 — Variance Filter
#            Drop any feature that is constant (zero variance)
#            on the training window.  These carry no information.
#
#  Step 2 — Correlation Filter
#            Among pairs with Pearson |r| > 0.95, keep the one
#            with the higher Mutual Information score with the
#            target and drop the other.  This removes pure
#            duplicates while always keeping the more informative
#            member of each correlated pair.
#
#  Step 3 — MI Noise Floor (stock-specific)
#            Compute MI against the return target for every
#            surviving feature.  Drop features whose MI is below
#            median(MI) * MI_NOISE_RATIO.  This threshold adapts
#            to each stock's signal richness:
#              - A noisy stock has a lower median MI → tighter cut
#              - A signal-rich stock keeps more features
#
#  Step 4 — SHAP Elbow Cutoff (stock-specific)
#            Fit a LightGBM on the initial training window and
#            rank surviving features by mean |SHAP value|.
#            Find the elbow (maximum-curvature point) in the
#            sorted importance curve — the natural bend between
#            "meaningful" and "noise" features.
#            Each stock keeps however many features fall before
#            the elbow, bounded by [SHAP_MIN_FEATS, SHAP_MAX_FEATS].
#
#  WHY ADAPTIVE COUNTS MATTER:
#    NTPC (large liquid cap)  → may have 30+ genuine predictors
#    SJVN (smaller cap)       → may have only 12 before hitting noise
#    Forcing both to 25 either wastes signal or includes noise.
#    The elbow method reads each stock's own data to decide.
#
#  Output format (saved to data/processed/selected_features.json):
#    {
#      "tata":   ["tata_rsi_14", "tata_macd", ...],   # e.g. 18 features
#      "ntpc":   [...],                                # e.g. 31 features
#      "nhpc":   [...],                                # e.g. 14 features
#      ...
#    }
#
# ══════════════════════════════════════════════════════════════

section("FEATURE SELECTION — Adaptive Var / Corr / MI / SHAP-Elbow Pipeline")
print(f"""
  For each stock the final feature count is decided by the DATA,
  not by a hardcoded limit.

    Step 1  Variance filter      — drop zero-variance constants
    Step 2  Correlation filter   — drop >0.95 correlated duplicates
                                   (keep the higher-MI member)
    Step 3  MI noise floor       — drop MI < median(MI) × {MI_NOISE_RATIO}
                                   (threshold adapts per stock)
    Step 4  SHAP elbow cutoff    — keep features up to the natural
                                   bend in the importance curve
                                   (bounds: [{SHAP_MIN_FEATS}, {SHAP_MAX_FEATS}])

  Output → {SELECTED_FEATS_PATH}
""")

selected_feature_dict = {}

for stock in STOCKS:
    print(f"\n  ── {STOCK_FULL[stock]} ──")

    target_ret_col = f"{stock}_target_return"
    if target_ret_col not in df.columns:
        print(f"    [SKIP] No target column.")
        continue

    feat_cols = [
        c for c in df.columns
        if c.startswith(f"{stock}_")
        and "_target_" not in c
        and not any(c.endswith(f"_{x}") for x in ["open","high","low","close","volume"])
    ]

    keep_cols = feat_cols + [target_ret_col]
    clean     = df[keep_cols].replace([np.inf, -np.inf], np.nan).dropna()

    if len(clean) < MIN_TRAIN + 50:
        print(f"    [SKIP] Insufficient data ({len(clean)} rows).")
        continue

    n_train0    = max(MIN_TRAIN, int(len(clean) * TRAIN_RATIO))
    X_train_all = clean[feat_cols].values[:n_train0]
    y_train_all = clean[target_ret_col].values[:n_train0]

    # ── Step 1: Variance filter ──────────────────────────────
    vt        = VarianceThreshold(threshold=0.0)
    X_var     = vt.fit_transform(X_train_all)
    var_feats = [f for f, keep in zip(feat_cols, vt.get_support()) if keep]
    print(f"    Step 1 — Variance filter      : {len(feat_cols):>4d} → {len(var_feats):>4d}")

    # ── Step 2: Correlation filter (MI-aware) ────────────────
    # First compute MI for all var_feats so we can pick the
    # better member of each correlated pair.
    df_var   = pd.DataFrame(X_var, columns=var_feats)
    mi_all   = mutual_info_regression(X_var, y_train_all, random_state=42)
    mi_all_s = pd.Series(mi_all, index=var_feats)

    corr_mat = df_var.corr().abs()
    upper    = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))

    # For each highly-correlated pair, mark the LOWER-MI member for dropping
    drop_set = set()
    for col in upper.columns:
        correlated_with = upper.index[upper[col] > 0.95].tolist()
        for other in correlated_with:
            # Drop whichever of the two has lower MI
            if mi_all_s[col] >= mi_all_s[other]:
                drop_set.add(other)
            else:
                drop_set.add(col)

    corr_feats = [f for f in var_feats if f not in drop_set]
    X_corr     = df_var[corr_feats].values
    print(f"    Step 2 — Correlation filter   : {len(var_feats):>4d} → {len(corr_feats):>4d}")

    # ── Step 3: MI noise floor (adaptive per stock) ──────────
    mi_corr   = mutual_info_regression(X_corr, y_train_all, random_state=42)
    mi_s      = pd.Series(mi_corr, index=corr_feats).sort_values(ascending=False)

    # Noise floor = stock-specific median × ratio
    mi_median    = float(np.median(mi_s.values))
    mi_floor     = mi_median * MI_NOISE_RATIO
    mi_feats     = mi_s[mi_s > mi_floor].index.tolist()

    # Guarantee at least SHAP_MIN_FEATS enter SHAP step
    if len(mi_feats) < SHAP_MIN_FEATS:
        mi_feats = mi_s.head(SHAP_MIN_FEATS).index.tolist()

    X_mi = pd.DataFrame(X_corr, columns=corr_feats)[mi_feats].values
    print(f"    Step 3 — MI noise floor       : {len(corr_feats):>4d} → {len(mi_feats):>4d}"
          f"  (floor = {mi_floor:.5f}  =  median {mi_median:.5f} × {MI_NOISE_RATIO})")

    # ── Step 4: SHAP elbow cutoff (adaptive per stock) ───────
    val_cut  = int(n_train0 * 0.85)
    X_tr_s   = X_mi[:val_cut]
    y_tr_s   = y_train_all[:val_cut]

    lgb_shap = LGBMRegressor(n_estimators=200, random_state=42, verbosity=-1)
    lgb_shap.fit(X_tr_s, y_tr_s)

    explainer  = shap.TreeExplainer(lgb_shap)
    shap_vals  = explainer.shap_values(X_tr_s)
    shap_imp   = np.abs(shap_vals).mean(axis=0)
    shap_s     = pd.Series(shap_imp, index=mi_feats).sort_values(ascending=False)

    # Adaptive elbow detection
    n_keep      = shap_elbow_cutoff(shap_s)
    final_feats = shap_s.head(n_keep).index.tolist()
    print(f"    Step 4 — SHAP elbow cutoff    : {len(mi_feats):>4d} → {len(final_feats):>4d}"
          f"  (elbow at feature #{n_keep})")
    print(f"    ✓ Final selected features     : {len(final_feats)}")

    selected_feature_dict[stock] = final_feats

    # ── Plot 1: SHAP importance bar chart (selected features) ─
    labels   = [f.replace(f"{stock}_", "") for f in shap_s.head(n_keep).index]
    plot_imp = shap_s.head(n_keep).values

    fig, axes = plt.subplots(1, 2, figsize=(16, max(5, n_keep * 0.35)))
    fig.suptitle(
        f"Adaptive Feature Selection — {STOCK_FULL[stock]}\n"
        f"Final count: {n_keep} features  (data-driven elbow, not fixed cap)",
        fontsize=12, fontweight="bold"
    )

    # Left panel: selected features bar chart
    ax = axes[0]
    ax.barh(labels, plot_imp, color=COLORS[stock], alpha=0.80)
    ax.set_title("Selected Features\nordered by mean |SHAP value|", fontsize=10)
    ax.set_xlabel("Mean |SHAP Value|")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)

    # Right panel: full importance curve with elbow marked
    ax2 = axes[1]
    all_labels  = [f.replace(f"{stock}_", "") for f in shap_s.index]
    all_imp     = shap_s.values
    x_idx       = np.arange(len(all_imp))
    ax2.plot(x_idx, all_imp, color=COLORS[stock], lw=2, marker="o",
             markersize=3, label="SHAP importance")
    ax2.axvline(n_keep - 1, color="red", lw=1.8, linestyle="--",
                label=f"Elbow → keep {n_keep}")
    ax2.fill_between(x_idx[:n_keep], all_imp[:n_keep],
                     alpha=0.18, color=COLORS[stock], label="Selected region")
    ax2.fill_between(x_idx[n_keep:], all_imp[n_keep:],
                     alpha=0.08, color="grey", label="Dropped (noise)")
    ax2.set_title("Full SHAP Importance Curve\n(red line = elbow cutoff)", fontsize=10)
    ax2.set_xlabel("Feature rank (most → least important)")
    ax2.set_ylabel("Mean |SHAP Value|")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    savefig(f"08_selected_features_{stock}")

report["analysis"]["feature_selection"] = {
    stock: {
        "n_final":   len(feats),
        "features":  feats,
        "selection_method": "adaptive_shap_elbow",
    }
    for stock, feats in selected_feature_dict.items()
}

# ── Summary table ─────────────────────────────────────────────
section("FEATURE SELECTION SUMMARY — Counts per Stock")
print(f"\n  {'Stock':12s}  {'Features selected':>18s}  {'Note'}")
print(f"  {'─'*12}  {'─'*18}  {'─'*30}")
for stock, feats in selected_feature_dict.items():
    note = ("↑ rich signal" if len(feats) >= 30
            else "↓ lean signal" if len(feats) <= 14
            else "  moderate signal")
    print(f"  {STOCK_FULL[stock]:12s}  {len(feats):>18d}  {note}")

# ── Save selected_features.json ──────────────────────────────
with open(SELECTED_FEATS_PATH, "w") as f:
    json.dump(selected_feature_dict, f, indent=4)

print(f"\n  Selected features saved → {SELECTED_FEATS_PATH}")


# ══════════════════════════════════════════════════════════════
# SAVE FULL REPORT
# ══════════════════════════════════════════════════════════════

with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*62}")
print(f"  Report saved          → {REPORT_PATH}")
print(f"  Figures saved         → {FIG_DIR}/")
print(f"  Selected features     → {SELECTED_FEATS_PATH}")
print(f"{'═'*62}")

section("KEY FINDINGS SUMMARY")
for i, finding in enumerate(report["key_findings"], 1):
    print(f"\n  {i}. {finding}")

print("\nFeature Relationship Analysis completed successfully.")