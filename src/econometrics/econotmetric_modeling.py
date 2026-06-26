"""
econometric_modeling.py  —  Stage 9
Quantitative Renewable-Sector Forecasting Pipeline

Models fitted:
  1. GARCH(1,1) / GJR-GARCH / EGARCH   — volatility per stock
  2. VAR  or  VECM                      — cross-stock dynamics
     (auto-selects based on cointegration from Stage 8)
  3. PCA Factor Model                   — hidden sector factors

Outputs:
  reports/figures/econometric/*.png
  reports/econometric_report.json
  data/processed/idiosyncratic_returns.csv
"""

import os, json, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen
from arch import arch_model

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

STOCKS     = ["tata", "ntpc", "nhpc", "sjvn", "jsw", "suzlon"]
STOCK_FULL = {"tata":"Tata Power","ntpc":"NTPC","nhpc":"NHPC",
              "sjvn":"SJVN","jsw":"JSW Energy","suzlon":"Suzlon"}
COLORS     = {"tata":"#2196F3","ntpc":"#FF9800","nhpc":"#4CAF50",
              "sjvn":"#9C27B0","jsw":"#F44336","suzlon":"#00BCD4"}

INPUT   = "data/processed/preprocessed_data.csv"
FIG_DIR = "reports/figures/econometric"
REPORT  = "reports/econometric_report.json"

os.makedirs(FIG_DIR,   exist_ok=True)
os.makedirs("reports", exist_ok=True)

# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────

df = pd.read_csv(INPUT, parse_dates=["Date"], index_col="Date")

# Log returns for GARCH, VAR, PCA
log_rets = pd.DataFrame(
    {s: df[f"{s}_log_return"] for s in STOCKS}
).dropna()

# Close prices for VECM (fitted on log-levels)
closes = pd.DataFrame(
    {s: df[f"{s}_close"] for s in STOCKS}
).dropna()

print(f"Loaded: {len(log_rets)} rows | "
      f"{log_rets.index[0].date()} to {log_rets.index[-1].date()}")

report = {
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "garch": {}, "var_vecm": {}, "pca": {}
}

def savefig(name):
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

def hdr(t):
    print(f"\n{'═'*55}\n  {t}\n{'═'*55}")


# ══════════════════════════════════════════════
#  MODEL 1 — GARCH VOLATILITY
#
#  Rolling std treats all past days equally.
#  GARCH weights recent moves more — better at
#  capturing calm and stormy periods separately.
#
#  We fit 3 variants, pick the best by AIC:
#    GARCH   : symmetric (up = down for volatility)
#    GJR     : bad news raises vol more than good news
#    EGARCH  : log-variance (more flexible)
# ══════════════════════════════════════════════

hdr("MODEL 1 — GARCH Volatility")

# GARCH spec definitions
GARCH_SPECS = {
    "GARCH":  dict(vol="GARCH",  p=1, q=1, power=2.0, o=0),
    "GJR":    dict(vol="GARCH",  p=1, q=1, power=2.0, o=1),  # o=1 adds asymmetry
    "EGARCH": dict(vol="EGARCH", p=1, q=1, o=1),
}

fig, axes = plt.subplots(2, 3, figsize=(18, 9))
fig.suptitle("GARCH Conditional Volatility — Annualised (%)",
             fontsize=13, fontweight="bold")

for ax, stock in zip(axes.flat, STOCKS):
    r = log_rets[stock] * 100   # work in % for numerical stability

    best_aic, best_name, best_vol = np.inf, None, None
    fit_results = {}

    for name, spec in GARCH_SPECS.items():
        try:
            m   = arch_model(r, mean="Constant", dist="StudentsT", **spec)
            res = m.fit(disp="off", show_warning=False)
            fit_results[name] = {
                "aic": round(res.aic, 2),
                "bic": round(res.bic, 2),
                "params": res.params.round(4).to_dict(),
            }
            if res.aic < best_aic:
                best_aic  = res.aic
                best_name = name
                # Annualise: daily vol × √252
                best_vol  = res.conditional_volatility * np.sqrt(252)
        except Exception as e:
            fit_results[name] = {"error": str(e)}

    report["garch"][stock] = {"best_model": best_name, "fits": fit_results}

    if best_vol is not None:
        ax.plot(best_vol.index, best_vol, color=COLORS[stock], lw=1.0)
        ax.fill_between(best_vol.index, best_vol, alpha=0.2, color=COLORS[stock])
        ax.set_title(f"{STOCK_FULL[stock]}  [{best_name} | AIC={best_aic:.0f}]",
                     fontsize=9)
        ax.set_ylabel("Ann. Vol (%)")
        ax.grid(alpha=0.3)

    print(f"  {stock:8s}  best={best_name}  AIC={best_aic:.1f}")

plt.tight_layout()
savefig("01_garch_volatility")

# AIC comparison across models
fig, ax = plt.subplots(figsize=(12, 5))
x, w = np.arange(len(STOCKS)), 0.25
for i, name in enumerate(GARCH_SPECS):
    aics = [report["garch"][s]["fits"].get(name, {}).get("aic", np.nan)
            for s in STOCKS]
    ax.bar(x + i*w, aics, w, label=name, alpha=0.8)
ax.set_xticks(x + w)
ax.set_xticklabels([STOCK_FULL[s] for s in STOCKS], rotation=20)
ax.set_title("GARCH Model Comparison — AIC (lower is better)",
             fontweight="bold")
ax.set_ylabel("AIC")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
savefig("02_garch_comparison")

print("\n  Key interpretation:")
print("  α + β near 1 → volatility is persistent (slow decay)")
print("  GJR γ > 0    → bad news amplifies volatility (leverage effect)")


# ══════════════════════════════════════════════
#  MODEL 2 — VAR / VECM
#
#  Stocks in the same sector influence each other.
#  VAR captures short-run cross-stock effects.
#
#  RULE:
#    Cointegration found (Stage 8) → VECM
#    No cointegration              → VAR
#
#  We run Johansen test here to auto-decide.
# ══════════════════════════════════════════════

hdr("MODEL 2 — VAR / VECM (Auto-Select)")

# Quick Johansen test — determines model choice
log_cls = np.log(closes)
joh     = coint_johansen(log_cls, det_order=0, k_ar_diff=1)

# Count vectors significant at 95% (cvt column 1 = 95% critical value)
n_coint  = int(np.sum(joh.lr1 > joh.cvt[:, 1]))
use_vecm = n_coint >= 1

print(f"\n  Johansen: {n_coint} cointegrating vector(s) → using {'VECM' if use_vecm else 'VAR'}")
report["var_vecm"]["cointegrating_rank"] = n_coint
report["var_vecm"]["model_chosen"]       = "VECM" if use_vecm else "VAR"

# ── VECM branch ───────────────────────────────
if use_vecm:
    vecm = VECM(log_cls, k_ar_diff=1,
                coint_rank=max(n_coint, 1),
                deterministic="ci")
    res  = vecm.fit()

    # α = adjustment speed per stock toward equilibrium
    alpha_df = pd.DataFrame(
        res.alpha, index=STOCKS,
        columns=[f"EC{i+1}" for i in range(res.alpha.shape[1])]
    )

    # β = the cointegrating (long-run) relationship
    beta_df = pd.DataFrame(
        res.beta, columns=STOCKS,
        index=[f"CV{i+1}" for i in range(res.beta.shape[0])]
    )

    report["var_vecm"]["alpha"] = alpha_df.round(4).to_dict()
    report["var_vecm"]["beta"]  = beta_df.round(4).to_dict()

    print("\n  α (adjustment speed) — negative = corrects toward equilibrium:")
    print(alpha_df.iloc[:, 0].round(4).to_string())
    print("\n  β CV1 (long-run relationship weights):")
    print(beta_df.iloc[0].round(4).to_string())

    # Bar chart of adjustment speeds
    fig, ax = plt.subplots(figsize=(10, 5))
    vals   = alpha_df.iloc[:, 0].values
    colors = ["#4CAF50" if v < 0 else "#F44336" for v in vals]
    ax.bar([STOCK_FULL[s] for s in STOCKS], vals, color=colors, alpha=0.8)
    ax.axhline(0, color="black", lw=1.0)
    ax.set_title("VECM Error Correction Speed (α)\n"
                 "Negative = stock corrects back to equilibrium (expected)",
                 fontweight="bold")
    ax.set_ylabel("α")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    savefig("04_vecm_adjustment")

# ── VAR branch ────────────────────────────────
else:
    var_model = VAR(log_rets)
    lag_sel   = var_model.select_order(maxlags=10)
    best_lag  = lag_sel.aic          # AIC-optimal lag
    res       = var_model.fit(maxlags=best_lag, ic="aic")

    report["var_vecm"]["lag_order"] = int(best_lag)
    report["var_vecm"]["aic"]       = round(res.aic, 2)

    print(f"\n  VAR optimal lag (AIC): {best_lag}  |  AIC={res.aic:.2f}")

    # Impulse Response: how does a shock to 'tata' affect all others?
    irf       = res.irf(10)
    shock_idx = STOCKS.index("tata")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("VAR Impulse Response: Tata Power Shock → All Stocks",
                 fontsize=12, fontweight="bold")

    for ax, stock in zip(axes.flat, STOCKS):
        ridx     = STOCKS.index(stock)
        response = irf.irfs[:, ridx, shock_idx]
        # stderr   = irf.cum_effect_stderr[:, ridx, shock_idx]
        stderr = irf.cum_effect_stderr()[:, ridx, shock_idx]
        periods  = range(len(response))

        ax.plot(periods, response, color=COLORS[stock], lw=2)
        ax.fill_between(periods,
                        response - 1.96 * stderr,
                        response + 1.96 * stderr,
                        alpha=0.2, color=COLORS[stock])
        ax.axhline(0, color="black", lw=0.8, linestyle="--")
        ax.set_title(STOCK_FULL[stock], fontsize=10)
        ax.set_xlabel("Days after shock")
        ax.set_ylabel("Return response")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    savefig("03_var_irf")

    # Forecast Error Variance Decomposition at 10-day horizon
    fevd    = res.fevd(10)
    fevd_df = pd.DataFrame(
        fevd.decomp[:, -1, :],
        index=STOCKS, columns=STOCKS
    )
    report["var_vecm"]["fevd_10day"] = fevd_df.round(4).to_dict()

    fig, ax = plt.subplots(figsize=(10, 6))
    fevd_df.plot(kind="bar", ax=ax, colormap="tab20", alpha=0.85)
    ax.set_title("Forecast Error Variance Decomposition — 10 days\n"
                 "How much of each stock's variance comes from other stocks?",
                 fontweight="bold")
    ax.set_ylabel("Fraction explained")
    ax.set_xticklabels([STOCK_FULL[s] for s in STOCKS], rotation=20)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    savefig("03_var_fevd")


# ══════════════════════════════════════════════
#  MODEL 3 — PCA FACTOR MODEL
#
#  6 stocks move together because of 2-3 shared
#  sector "forces" (factors). PCA extracts them.
#
#  PC1 = sector beta (whole sector up/down)
#  PC2 = relative movement (large vs small cap)
#  PC3 = sub-sector (solar vs hydro)
#
#  Idiosyncratic return = return - factor return
#  → stock-specific alpha, used in ML features
# ══════════════════════════════════════════════

hdr("MODEL 3 — PCA Factor Model")

ret_clean = log_rets.dropna()
scaler    = StandardScaler()
X_scaled  = scaler.fit_transform(ret_clean)

pca = PCA(n_components=len(STOCKS))
pca.fit(X_scaled)

explained  = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)
n_factors  = int(np.argmax(cumulative >= 0.80) + 1)  # factors to reach 80%

# Factor scores: daily value of each hidden factor
factor_scores = pd.DataFrame(
    pca.transform(X_scaled),
    index=ret_clean.index,
    columns=[f"PC{i+1}" for i in range(len(STOCKS))]
)

# Factor loadings: how much each stock loads on each factor
loadings = pd.DataFrame(
    pca.components_.T,
    index=STOCKS,
    columns=[f"PC{i+1}" for i in range(len(STOCKS))]
)

# Idiosyncratic returns: remove shared factor effects
factor_ret_scaled = factor_scores.iloc[:, :n_factors].values @ \
                    pca.components_[:n_factors]
factor_ret = pd.DataFrame(
    scaler.inverse_transform(factor_ret_scaled),
    index=ret_clean.index, columns=STOCKS
)
idio_returns = ret_clean - factor_ret

report["pca"] = {
    "factors_for_80pct": n_factors,
    "variance_explained": {f"PC{i+1}": round(float(v), 4)
                           for i, v in enumerate(explained)},
    "loadings": loadings.round(4).to_dict(),
}

print(f"\n  Factors for 80% variance: {n_factors}")
for i, v in enumerate(explained):
    print(f"  PC{i+1}: {v*100:5.1f}%  {'█' * int(v*40)}")

print("\n  Loadings (PC1 = sector direction):")
print(loadings[["PC1","PC2","PC3"]].round(3).to_string())

# Plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("PCA Factor Model", fontsize=13, fontweight="bold")

# Variance explained bars
axes[0].bar(range(1, len(STOCKS)+1), explained*100, color="#2196F3", alpha=0.8)
for i, v in enumerate(explained):
    axes[0].text(i+1, v*100+0.3, f"{v*100:.1f}%", ha="center", fontsize=8)
axes[0].set_title("Variance Explained per Component")
axes[0].set_xlabel("PC")
axes[0].set_ylabel("Variance (%)")
axes[0].grid(axis="y", alpha=0.3)

# Loadings heatmap
sns.heatmap(
    loadings[["PC1","PC2","PC3"]], ax=axes[1],
    annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.5,
    xticklabels=["PC1\nSector","PC2\nLg/Sm","PC3\nSolar/Hydro"],
    yticklabels=[STOCK_FULL[s] for s in STOCKS]
)
axes[1].set_title("Factor Loadings")

# Factor scores rolling mean
axes[2].plot(factor_scores.index,
             factor_scores["PC1"].rolling(20).mean(),
             color="#2196F3", lw=1.5, label="PC1 (sector)")
axes[2].plot(factor_scores.index,
             factor_scores["PC2"].rolling(20).mean(),
             color="#FF9800", lw=1.5, label="PC2 (divergence)")
axes[2].axhline(0, color="black", lw=0.8, linestyle="--")
axes[2].set_title("Factor Scores Over Time (20d rolling mean)")
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
savefig("05_pca_factors")

# Save idiosyncratic returns for downstream ML models
os.makedirs("data/processed", exist_ok=True)
idio_returns.to_csv("../../data/processed/idiosyncratic_returns.csv")
print("\n  Idiosyncratic returns → data/processed/idiosyncratic_returns.csv")
print("  (Stock-specific alpha — use as features in ML forecasting)")


# ─────────────────────────────────────────────
# SAVE REPORT
# ─────────────────────────────────────────────

with open(REPORT, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*55}")
print(f"  Report  → {REPORT}")
print(f"  Figures → {FIG_DIR}/")
print(f"{'═'*55}")
print("\nEconometric modeling completed successfully.")