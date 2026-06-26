"""
regime_detection.py  —  Stage 10
Quantitative Renewable-Sector Forecasting Pipeline

What this does:
  Detects hidden market regimes (bull / bear / high-vol / sideways)
  using a Gaussian Hidden Markov Model (HMM).

  The market's true "state" is hidden — we only see returns.
  HMM infers the most likely state each day from what we observe.

Outputs:
  data/processed/regime_labels.csv   ← daily regime + probabilities
  reports/figures/regime/*.png
  reports/regime_report.json
"""

import os, json, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

STOCKS     = ["tata", "ntpc", "nhpc", "sjvn", "jsw", "suzlon"]
STOCK_FULL = {"tata":"Tata Power","ntpc":"NTPC","nhpc":"NHPC",
              "sjvn":"SJVN","jsw":"JSW Energy","suzlon":"Suzlon"}

INPUT      = "data/processed/preprocessed_data.csv"
FIG_DIR    = "reports/figures/regime"
REPORT     = "reports/regime_report.json"
LABELS_OUT = "data/processed/regime_labels.csv"

os.makedirs(FIG_DIR,   exist_ok=True)
os.makedirs("reports", exist_ok=True)

N_STATES   = 4     # bull / bear / high-vol / sideways
N_ITER     = 1000  # EM algorithm iterations
RANDOM_SEED = 42

# Regime color palette
STATE_COLORS = ["#4CAF50", "#F44336", "#FF9800", "#2196F3"]

# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────

df = pd.read_csv(INPUT, parse_dates=["Date"], index_col="Date")

# We'll fit HMM on each stock independently, then build a sector-level regime
log_rets = pd.DataFrame(
    {s: df[f"{s}_log_return"] for s in STOCKS}
).dropna()

print(f"Loaded: {len(log_rets)} rows | "
      f"{log_rets.index[0].date()} to {log_rets.index[-1].date()}")

report = {
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "n_states": N_STATES,
    "stocks": {},
    "sector": {},
}

def savefig(name):
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

def hdr(t):
    print(f"\n{'═'*55}\n  {t}\n{'═'*55}")


# ─────────────────────────────────────────────
# HELPER: label regimes by their return/vol stats
# ─────────────────────────────────────────────

def label_regimes(means, stds):
    """
    Assign human-readable names to HMM states
    by looking at their mean return and volatility.
    Returns a dict: {state_idx: "Bull" / "Bear" / etc.}
    """
    labels = {}
    for i in range(len(means)):
        mu  = means[i]
        sig = stds[i]
        # High volatility trumps direction
        if sig > np.median(stds) * 1.4:
            labels[i] = "High-Vol"
        elif mu > 0 and sig < np.median(stds):
            labels[i] = "Bull"
        elif mu < 0:
            labels[i] = "Bear"
        else:
            labels[i] = "Sideways"
    return labels


# ─────────────────────────────────────────────
# HELPER: build feature matrix for HMM
# ─────────────────────────────────────────────

def build_features(returns: pd.Series) -> np.ndarray:
    """
    3 features per day:
      1. log return          (direction signal)
      2. rolling 10d vol     (short-term intensity)
      3. rolling 20d vol     (medium-term intensity)

    StandardScaled before feeding into HMM.
    """
    feat = pd.DataFrame({
        "ret":    returns,
        "vol10":  returns.rolling(10).std(),
        "vol20":  returns.rolling(20).std(),
    }).dropna()

    scaler = StandardScaler()
    return scaler.fit_transform(feat), feat.index


# ══════════════════════════════════════════════
#  STEP 1 — FIT HMM PER STOCK
#
#  For each stock separately, we fit a 4-state
#  Gaussian HMM and label each day's regime.
#
#  This gives us stock-specific regime labels —
#  useful because Suzlon may be in "high-vol"
#  while NTPC is still in "bull".
# ══════════════════════════════════════════════

hdr("STEP 1 — Fit HMM per Stock")

all_regime_labels = {}   # stock → pd.Series of regime name per day

for stock in STOCKS:
    X, idx = build_features(log_rets[stock])

    # Fit Gaussian HMM
    hmm = GaussianHMM(
        n_components=N_STATES,
        covariance_type="diag",   # diagonal covariance (independent features)
        n_iter=N_ITER,
        random_state=RANDOM_SEED,
    )
    hmm.fit(X)

    # Viterbi: most likely hidden state sequence
    state_seq = hmm.predict(X)

    # Posterior probabilities: P(state | data) per day
    posteriors = hmm.predict_proba(X)

    # Label states by their return + vol characteristics
    # Use the ORIGINAL (unscaled) return mean and std per state
    raw_rets = log_rets[stock].loc[idx]
    state_means = np.array([raw_rets[state_seq == s].mean() for s in range(N_STATES)])
    state_stds  = np.array([raw_rets[state_seq == s].std()  for s in range(N_STATES)])
    state_names = label_regimes(state_means, state_stds)

    regime_series = pd.Series(
        [state_names[s] for s in state_seq],
        index=idx, name=f"{stock}_regime"
    )
    all_regime_labels[stock] = regime_series

    # Transition matrix
    trans = pd.DataFrame(
        hmm.transmat_,
        index=[f"S{i}" for i in range(N_STATES)],
        columns=[f"S{i}" for i in range(N_STATES)]
    )

    # Store to report
    report["stocks"][stock] = {
        "state_means_return": {state_names[i]: round(float(state_means[i]), 6)
                               for i in range(N_STATES)},
        "state_stds_return":  {state_names[i]: round(float(state_stds[i]),  6)
                               for i in range(N_STATES)},
        "transition_matrix":  trans.round(4).to_dict(),
        "regime_counts":      regime_series.value_counts().to_dict(),
    }

    counts = regime_series.value_counts()
    print(f"  {stock:8s} | " +
          "  ".join(f"{k}:{v}" for k, v in counts.items()))


# ══════════════════════════════════════════════
#  STEP 2 — SECTOR-LEVEL REGIME
#
#  Individual stock regimes are noisy.
#  A sector regime is the "majority vote" of all
#  6 stocks on the same day.
#
#  If 4 out of 6 stocks are in "Bull" today,
#  the sector regime is "Bull."
#
#  This smoother signal is more useful for
#  portfolio-level decisions.
# ══════════════════════════════════════════════

hdr("STEP 2 — Sector-Level Regime (Majority Vote)")

# Build dataframe of all per-stock regimes
regime_df = pd.DataFrame(all_regime_labels)

# Majority vote across all stocks per day
sector_regime = regime_df.mode(axis=1)[0]   # most common regime per row
sector_regime.name = "sector_regime"

# Majority agreement score: fraction of stocks agreeing with sector label
agreement = regime_df.apply(
    lambda row: (row == sector_regime[row.name]).mean(), axis=1
)
agreement.name = "agreement"

print(f"\n  Sector regime distribution:")
print(sector_regime.value_counts().to_string())
print(f"\n  Mean agreement score: {agreement.mean():.2f} "
      f"(1.0 = all stocks in same regime)")

report["sector"]["regime_counts"]     = sector_regime.value_counts().to_dict()
report["sector"]["mean_agreement"]    = round(float(agreement.mean()), 4)


# ══════════════════════════════════════════════
#  STEP 3 — VISUALISATIONS
# ══════════════════════════════════════════════

hdr("STEP 3 — Visualisations")

REGIME_COLOR = {"Bull":"#4CAF50","Bear":"#F44336",
                "High-Vol":"#FF9800","Sideways":"#2196F3"}

# ── Plot 1: Regime timeline for one stock + sector ─────────
stock_plot = "tata"
prices     = df[f"{stock_plot}_close"]

fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
fig.suptitle(f"Regime Detection — {STOCK_FULL[stock_plot]} & Sector",
             fontsize=13, fontweight="bold")

# Panel 1: price with regime background shading
ax = axes[0]
ax.plot(prices.index, prices, color="#212121", lw=1.0)
ax.set_ylabel("Close Price (₹)")
ax.set_title(f"{STOCK_FULL[stock_plot]} — Price with Regime Overlay")
ax.grid(alpha=0.3)

regime_s = all_regime_labels[stock_plot]
for regime, color in REGIME_COLOR.items():
    mask = regime_s == regime
    ax.fill_between(regime_s.index, ax.get_ylim()[0], ax.get_ylim()[1],
                    where=mask, alpha=0.18, color=color, label=regime)
ax.legend(fontsize=8, ncol=4, loc="upper left")

# Panel 2: log returns coloured by regime
ax2 = axes[1]
rets = log_rets[stock_plot].loc[regime_s.index]
for regime, color in REGIME_COLOR.items():
    mask = regime_s == regime
    ax2.bar(rets.index[mask], rets[mask], color=color, alpha=0.7, width=1)
ax2.axhline(0, color="black", lw=0.6)
ax2.set_ylabel("Log Return")
ax2.set_title("Log Returns Coloured by Regime")
ax2.grid(alpha=0.3)

# Panel 3: sector regime
ax3 = axes[2]
for regime, color in REGIME_COLOR.items():
    mask = sector_regime == regime
    ax3.fill_between(sector_regime.index, 0, 1,
                     where=mask, color=color, alpha=0.6, label=regime)
ax3.set_ylabel("Sector Regime")
ax3.set_title("Sector-Level Regime (Majority Vote of 6 Stocks)")
ax3.set_yticks([])
ax3.legend(fontsize=8, ncol=4)

plt.tight_layout()
savefig("01_regime_timeline")
print("  Saved: 01_regime_timeline.png")

# ── Plot 2: Return distributions per regime ─────────────────
fig, axes = plt.subplots(1, 4, figsize=(16, 5), sharey=True)
fig.suptitle(f"Return Distribution per Regime — {STOCK_FULL[stock_plot]}",
             fontsize=12, fontweight="bold")

for ax, (regime, color) in zip(axes, REGIME_COLOR.items()):
    mask = all_regime_labels[stock_plot] == regime

    aligned_returns = log_rets[stock_plot].reindex(
        all_regime_labels[stock_plot].index
    )

    r = aligned_returns[mask].dropna()
    if len(r) == 0:
        ax.set_visible(False)
        continue
    ax.hist(r * 100, bins=40, color=color, alpha=0.7, density=True)
    # Overlay normal fit
    x = np.linspace(r.min()*100, r.max()*100, 200)
    ax.plot(x, norm.pdf(x, r.mean()*100, r.std()*100), "k--", lw=1.5)
    ax.set_title(f"{regime}\nμ={r.mean()*100:.2f}%  σ={r.std()*100:.2f}%")
    ax.set_xlabel("Log Return (%)")
    ax.grid(alpha=0.3)

plt.tight_layout()
savefig("02_regime_distributions")
print("  Saved: 02_regime_distributions.png")

# ── Plot 3: Transition matrix heatmap ───────────────────────
# Use the first stock's transition matrix as representative
stock_rep = STOCKS[0]
hmm_rep   = GaussianHMM(n_components=N_STATES, covariance_type="diag",
                         n_iter=N_ITER, random_state=RANDOM_SEED)
X_rep, idx_rep = build_features(log_rets[stock_rep])
hmm_rep.fit(X_rep)
state_seq_rep = hmm_rep.predict(X_rep)
raw_rep       = log_rets[stock_rep].loc[idx_rep]
sm_rep        = np.array([raw_rep[state_seq_rep==s].mean() for s in range(N_STATES)])
ss_rep        = np.array([raw_rep[state_seq_rep==s].std()  for s in range(N_STATES)])
sn_rep        = label_regimes(sm_rep, ss_rep)

trans_df = pd.DataFrame(
    hmm_rep.transmat_,
    index=[sn_rep[i] for i in range(N_STATES)],
    columns=[sn_rep[i] for i in range(N_STATES)]
)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(trans_df, ax=ax, annot=True, fmt=".3f",
            cmap="Blues", linewidths=0.5, vmin=0, vmax=1,
            cbar_kws={"label":"Transition Probability"})
ax.set_title(f"Regime Transition Matrix — {STOCK_FULL[stock_rep]}\n"
             f"Row = today's regime | Column = tomorrow's regime",
             fontweight="bold")
ax.set_xlabel("Tomorrow's Regime")
ax.set_ylabel("Today's Regime")
plt.tight_layout()
savefig("03_transition_matrix")
print("  Saved: 03_transition_matrix.png")

# ── Plot 4: Regime stats summary (return + vol per regime) ───
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Regime Statistics Across All Stocks",
             fontsize=12, fontweight="bold")

regime_names = list(REGIME_COLOR.keys())
ret_by_regime = {r: [] for r in regime_names}
vol_by_regime = {r: [] for r in regime_names}

for stock in STOCKS:
    for regime in regime_names:
        mask = all_regime_labels[stock_plot] == regime

        aligned_returns = log_rets[stock_plot].reindex(
            all_regime_labels[stock_plot].index
        )
    
        r = aligned_returns[mask].dropna()
        if len(r) > 5:
            ret_by_regime[regime].append(r.mean() * 252 * 100)   # annualised %
            vol_by_regime[regime].append(r.std() * np.sqrt(252) * 100)

# Box plots
ret_data = [ret_by_regime[r] for r in regime_names]
vol_data = [vol_by_regime[r] for r in regime_names]
colors_box = [REGIME_COLOR[r] for r in regime_names]

for ax, data, title, ylabel in zip(
    axes,
    [ret_data, vol_data],
    ["Annualised Return per Regime (%)", "Annualised Volatility per Regime (%)"],
    ["Return (%)", "Volatility (%)"]
):
    bp = ax.boxplot(data, labels=regime_names, patch_artist=True, notch=False)
    for patch, color in zip(bp["boxes"], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.axhline(0, color="black", lw=0.8, linestyle="--")
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
savefig("04_regime_stats")
print("  Saved: 04_regime_stats.png")


# ══════════════════════════════════════════════
#  STEP 4 — PERSISTENCE & FORWARD INFO
#
#  Regime persistence = how long each regime
#  typically lasts before switching.
#
#  Formula: mean duration = 1 / (1 - p_stay)
#  where p_stay = transition prob of staying
#  in the same regime (diagonal of trans matrix).
# ══════════════════════════════════════════════

hdr("STEP 4 — Regime Persistence & Forward Information")

# Compute persistence from sector regime (run-length encoding)
persist = {}
current = None
start   = None

for date, regime in sector_regime.items():
    if regime != current:
        if current is not None:
            persist.setdefault(current, []).append((date - start).days)
        current = regime
        start   = date

print(f"\n  Average regime duration (sector-level):")
for regime, durations in persist.items():
    avg = np.mean(durations)
    mx  = np.max(durations)
    print(f"  {regime:12s}  avg={avg:.1f}d  max={mx}d  count={len(durations)}")
    report["sector"][f"persistence_{regime}"] = {
        "avg_days": round(float(avg), 1),
        "max_days": int(mx),
        "n_episodes": len(durations),
    }


# ══════════════════════════════════════════════
#  STEP 5 — SAVE LABELS FOR DOWNSTREAM USE
#
#  The regime label for each day is saved as a CSV.
#  Downstream modules (ML forecasting, portfolio,
#  signal generation) import this to become
#  "regime-aware."
# ══════════════════════════════════════════════

hdr("STEP 5 — Save Regime Labels")

# Build output dataframe
label_df = pd.DataFrame({"sector_regime": sector_regime,
                          "agreement":    agreement})

# Add per-stock regime
for stock in STOCKS:
    label_df[f"{stock}_regime"] = all_regime_labels[stock]

# Add numeric encoding for ML models (0-3)
regime_map = {"Bull": 0, "Sideways": 1, "Bear": 2, "High-Vol": 3}
label_df["sector_regime_code"] = label_df["sector_regime"].map(regime_map)

os.makedirs("data/processed", exist_ok=True)
label_df.to_csv(LABELS_OUT)
print(f"\n  Regime labels saved → {LABELS_OUT}")
print(f"  Shape: {label_df.shape}")
print(f"\n  Columns saved:")
for col in label_df.columns:
    print(f"    {col}")


# ─────────────────────────────────────────────
# SAVE REPORT
# ─────────────────────────────────────────────

with open(REPORT, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*55}")
print(f"  Report  → {REPORT}")
print(f"  Figures → {FIG_DIR}/")
print(f"  Labels  → {LABELS_OUT}")
print(f"{'═'*55}")
print("\nRegime Detection completed successfully.")