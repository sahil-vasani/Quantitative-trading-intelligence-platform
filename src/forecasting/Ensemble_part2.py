"""
ensemble_forecasting_part2.py  —  Stage 14  (Part 2 of 2)
Quantitative Renewable-Sector Forecasting Pipeline

Requires: ensemble_forecasting_part1.py executed first
          (ensemble_store dict must be in memory)

Part 2 covers:
  - Coverage test (conformal interval validation)
  - Quantile sharpness / calibration  (reliability diagram)
  - Per-stock full evaluation table
  - Regime-conditional performance breakdown
  - Ensemble vs individual model comparison plots
  - Uncertainty band plots (quantile + conformal together)
  - Combined next-day ranking  (ensemble + uncertainty)
  - Full JSON report save
"""

import sys
from pathlib import Path
_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))
if str(_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_DIR.parent))

try:
    from Ensemble_part1 import *   # noqa: F401, F403
except ImportError:
    from forecasting.Ensemble_part1 import *   # noqa: F401, F403

import torch.nn.functional as F

# ─────────────────────────────────────────────────────────────
# 1.  COVERAGE TEST
#     Validates that conformal intervals achieve claimed coverage
#
#     Target: 90% of true returns fall inside the interval.
#     If actual coverage << 90% → q̂ is too small (overconfident).
#     If actual coverage >> 90% → q̂ is too large (conservative).
# ─────────────────────────────────────────────────────────────

def coverage_test(
    actual:   np.ndarray,
    lower:    np.ndarray,
    upper:    np.ndarray,
    target:   float = 1 - CONFORMAL_ALPHA,
    label:    str   = "",
) -> dict:
    """
    Empirical coverage = fraction of samples where lower ≤ actual ≤ upper.
    Also computes mean interval width and efficiency score.
    """
    inside     = (actual >= lower) & (actual <= upper)
    cov        = float(inside.mean())
    width      = float((upper - lower).mean())
    efficiency = cov / (width + 1e-10)   # coverage per unit width

    result = {
        "target_coverage":   round(target, 3),
        "actual_coverage":   round(cov, 4),
        "mean_width":        round(width, 6),
        "coverage_gap":      round(cov - target, 4),
        "efficiency":        round(efficiency, 4),
        "valid":             bool(cov >= target - 0.05),   # within 5% tolerance
    }

    status = "✓ VALID" if result["valid"] else "✗ UNDER-COVERED"
    if label:
        print(f"  {label:20s}  "
              f"Coverage={cov*100:.1f}% (target={target*100:.0f}%)  "
              f"Width={width*100:.3f}%  {status}")
    return result


# ─────────────────────────────────────────────────────────────
# 2.  RELIABILITY DIAGRAM  (quantile calibration check)
#     Also called "probability calibration plot" for quantiles.
#
#     For a well-calibrated model, the q-th quantile prediction
#     should be exceeded by (1-q)% of actual returns.
#     Plot: nominal quantile vs observed exceedance fraction.
#     Perfect calibration = 45-degree diagonal.
# ─────────────────────────────────────────────────────────────

def reliability_diagram(
    actual:      np.ndarray,
    q_preds:     pd.DataFrame,   # columns: q05, q10, ..., q95
    quantiles:   list[float],
    stock:       str,
    split_label: str = "OOS",
):
    """Plots nominal quantile vs observed exceedance fraction."""
    nominal     = quantiles
    observed    = []

    for q, col in zip(quantiles, q_preds.columns):
        q_vals   = q_preds[col].values
        # Fraction of actuals BELOW this quantile prediction
        frac_below = float((actual <= q_vals).mean())
        observed.append(frac_below)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect calibration")
    ax.plot(nominal, observed, "o-", color="#2196F3", lw=2,
            markersize=7, label=f"Model ({split_label})")

    ax.fill_between([0, 1], [0 - 0.05, 1 - 0.05],
                    [0 + 0.05, 1 + 0.05],
                    alpha=0.1, color="gray", label="±5% tolerance")

    ax.set_xlabel("Nominal Quantile")
    ax.set_ylabel("Observed Fraction Below")
    ax.set_title(
        f"Reliability Diagram — {STOCK_FULL[stock]}\n"
        f"Points on diagonal = perfectly calibrated",
        fontweight="bold"
    )
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    savefig(f"reliability_{stock}")
    return nominal, observed


# ─────────────────────────────────────────────────────────────
# 3.  UNCERTAINTY BAND PLOT
#     Shows ensemble prediction with both:
#       - Quantile bands (q10–q90, q25–q75)
#       - Conformal 90% interval
# ─────────────────────────────────────────────────────────────

def plot_uncertainty_bands(
    master:   pd.DataFrame,
    stock:    str,
    n_train:  int,
):
    oos = master.iloc[n_train:]
    if len(oos) < 5:
        return

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    fig.suptitle(
        f"Ensemble Forecast with Uncertainty — {STOCK_FULL[stock]}\n"
        f"Quantile bands (inner=50%, outer=80%) + Conformal 90% CI",
        fontsize=12, fontweight="bold"
    )

    # Panel 1: return forecast with bands
    ax = axes[0]
    ax.plot(oos.index, oos["actual_ret"] * 100,
            color="black", lw=0.9, alpha=0.75, label="Actual")
    ax.plot(oos.index, oos["best_ret"] * 100,
            color=COLORS[stock], lw=1.3, label="Ensemble (best)")

    if "q10" in oos.columns and "q90" in oos.columns:
        ax.fill_between(oos.index,
                        oos["q10"] * 100, oos["q90"] * 100,
                        alpha=0.20, color=COLORS[stock],
                        label="10th–90th percentile")
    if "q25" in oos.columns and "q75" in oos.columns:
        ax.fill_between(oos.index,
                        oos["q25"] * 100, oos["q75"] * 100,
                        alpha=0.35, color=COLORS[stock],
                        label="25th–75th percentile")
    if "conf_lo_90" in oos.columns:
        ax.fill_between(oos.index,
                        oos["conf_lo_90"] * 100,
                        oos["conf_hi_90"] * 100,
                        alpha=0.12, color="orange",
                        label="Conformal 90% CI")

    ax.axhline(0, color="gray", lw=0.7, linestyle="--")
    ax.set_ylabel("Log Return (%)")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3)

    # Panel 2: regime background + correct/wrong markers
    REGIME_COLOR = {
        "Bull": "#4CAF50", "Bear": "#F44336",
        "High-Vol": "#FF9800", "Sideways": "#2196F3",
    }
    ax2 = axes[1]
    ax2.plot(oos.index, oos["best_prob"],
             color=COLORS[stock], lw=1.0, alpha=0.7, label="P(UP)")
    ax2.axhline(0.5, color="black", lw=0.9, linestyle="--")

    for regime, rcolor in REGIME_COLOR.items():
        mask = oos["regime"] == regime
        ax2.fill_between(oos.index, 0, 1,
                         where=mask, alpha=0.12,
                         color=rcolor, label=regime)

    correct = oos[(oos["best_prob"] >= 0.5) == (oos["actual_dir"] == 1)]
    wrong   = oos[(oos["best_prob"] >= 0.5) != (oos["actual_dir"] == 1)]
    ax2.scatter(correct.index, correct["best_prob"],
                color="green", s=7, alpha=0.5, label="Correct")
    ax2.scatter(wrong.index,   wrong["best_prob"],
                color="red",   s=7, alpha=0.3, label="Wrong")

    ax2.set_ylabel("P(UP)")
    ax2.set_ylim(0, 1)
    ax2.legend(fontsize=7, ncol=5)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    savefig(f"uncertainty_{stock}")


# ─────────────────────────────────────────────────────────────
# 4.  REGIME-CONDITIONAL PERFORMANCE BREAKDOWN
#     How does each ensemble strategy perform in each regime?
#     This reveals which strategy to trust in each regime.
# ─────────────────────────────────────────────────────────────

def regime_performance_table(
    master:  pd.DataFrame,
    stock:   str,
    n_train: int,
) -> dict:
    """
    Splits OOS data by regime and computes IC + DA per strategy.
    Returns nested dict: regime → strategy → metrics.
    """
    oos  = master.iloc[n_train:]
    out  = {}

    strategies = {
        "simple":   ("ens_ret_simple",  "ens_prob_simple"),
        "stacking": ("ens_ret_stack",   "ens_prob_stack"),
        "regime":   ("ens_ret_regime",  "ens_prob_regime"),
    }

    for regime in REGIME_LIST:
        mask    = oos["regime"] == regime
        n_r     = mask.sum()
        if n_r < 5:
            continue
        out[regime] = {"n_samples": int(n_r)}
        sub = oos[mask]

        for strat, (rc, pc) in strategies.items():
            if rc not in sub.columns:
                continue
            ic_v, _ = spearmanr(sub[rc].values, sub["actual_ret"].values)
            da_v = float(np.mean(
                np.sign(sub[rc].values) == np.sign(sub["actual_ret"].values)
            ))
            out[regime][strat] = {
                "ic": round(float(ic_v), 4),
                "da": round(da_v, 4),
            }

    return out


# ─────────────────────────────────────────────────────────────
# 5.  ENSEMBLE vs INDIVIDUAL MODEL COMPARISON PLOT
# ─────────────────────────────────────────────────────────────

def plot_ensemble_vs_individual(
    df:       pd.DataFrame,
    master:   pd.DataFrame,
    stock:    str,
    n_train:  int,
):
    oos       = master.iloc[n_train:]
    df_oos    = df.loc[oos.index]
    act_r     = oos["actual_ret"].values
    act_d     = oos["actual_dir"].values
    ret_cols, prob_cols = get_model_cols(df)

    model_labels  = []
    ic_scores     = []
    da_scores     = []
    auc_scores    = []

    # Individual models
    for rc, pc in zip(ret_cols, prob_cols):
        if rc not in df_oos.columns:
            continue
        ic_v, _  = spearmanr(df_oos[rc].values, act_r)
        da_v = float(np.mean(np.sign(df_oos[rc].values) == np.sign(act_r)))
        try:
            auc_v = float(roc_auc_score(act_d, df_oos[pc].values))
        except Exception:
            auc_v = 0.5
        model_labels.append(rc.replace("_ret", ""))
        ic_scores.append(round(float(ic_v), 4))
        da_scores.append(round(da_v * 100, 2))
        auc_scores.append(round(auc_v, 4))

    # Ensemble strategies
    for strat, rc, pc in [
        ("simple",   "ens_ret_simple",  "ens_prob_simple"),
        ("stacking", "ens_ret_stack",   "ens_prob_stack"),
        ("regime",   "ens_ret_regime",  "ens_prob_regime"),
        ("best",     "best_ret",        "best_prob"),
    ]:
        if rc not in oos.columns:
            continue
        ic_v, _ = spearmanr(oos[rc].values, act_r)
        da_v = float(np.mean(np.sign(oos[rc].values) == np.sign(act_r)))
        try:
            auc_v = float(roc_auc_score(act_d, oos[pc].values))
        except Exception:
            auc_v = 0.5
        model_labels.append(f"ens_{strat}")
        ic_scores.append(round(float(ic_v), 4))
        da_scores.append(round(da_v * 100, 2))
        auc_scores.append(round(auc_v, 4))

    n_m  = len(model_labels)
    bar_colors = [
        "#90CAF9" if not l.startswith("ens") else COLORS[stock]
        for l in model_labels
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f"Ensemble vs Individual Models — {STOCK_FULL[stock]} (OOS)",
        fontsize=12, fontweight="bold"
    )
    for ax, vals, metric, baseline in zip(
        axes,
        [ic_scores, da_scores, auc_scores],
        ["IC (Spearman)", "DA (%)", "AUC"],
        [0.0, 50.0, 0.5],
    ):
        bars = ax.bar(model_labels, vals, color=bar_colors, alpha=0.85)
        ax.axhline(baseline, color="red", lw=1.2, linestyle="--",
                   label="Random baseline")
        ax.set_title(metric)
        ax.set_ylabel(metric)
        ax.set_xticklabels(model_labels, rotation=30, ha="right", fontsize=8)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + abs(baseline) * 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    savefig(f"ensemble_vs_individual_{stock}")


# ─────────────────────────────────────────────────────────────
# 6.  MAIN EVALUATION + PLOTTING LOOP
# ─────────────────────────────────────────────────────────────

hdr("EVALUATION + VISUALISATION")

if not ensemble_store:
    print("  ensemble_store is empty. Run Part 1 first.")
else:
    for stock, store in ensemble_store.items():

        print(f"\n{'─'*60}")
        print(f"  {STOCK_FULL[stock].upper()}")
        print(f"{'─'*60}")

        master   = store["master"]
        n_train  = store["n_train"]
        n_calib  = store["n_calib"]
        q_hat    = store["q_hat"]
        best_nm  = store["best_name"]

        # Reload original df for individual model columns
        df = load_forecasts(stock)
        if df is None:
            continue

        n_total  = len(master)
        oos_start = n_train + n_calib
        oos = master.iloc[oos_start:]

        if len(oos) < 10:
            print(f"  OOS too small ({len(oos)}) — skipping evaluation.")
            continue

        # ── Coverage test ─────────────────────────────────────
        print(f"\n  Coverage test:")
        cov_result = coverage_test(
            oos["actual_ret"].values,
            oos["conf_lo_90"].values,
            oos["conf_hi_90"].values,
            target=1 - CONFORMAL_ALPHA,
            label="conformal 90%",
        )

        # ── Reliability diagram ────────────────────────────────
        q_cols = [f"q{int(q*100):02d}" for q in QUANTILES]
        q_cols_present = [c for c in q_cols if c in oos.columns]
        if len(q_cols_present) >= 3:
            q_preds_oos = oos[q_cols_present]
            actual_oos  = oos["actual_ret"].values
            quantiles_used = [q for q, c in zip(QUANTILES, q_cols)
                              if c in q_cols_present]
            reliability_diagram(
                actual_oos, q_preds_oos, quantiles_used, stock
            )

        # ── Uncertainty band plot ──────────────────────────────
        plot_uncertainty_bands(master, stock, n_train + n_calib)

        # ── Regime performance table ───────────────────────────
        regime_perf = regime_performance_table(master, stock, n_train + n_calib)
        print(f"\n  Regime-conditional IC:")
        print(f"  {'Regime':12s}  {'N':>5}  {'Simple IC':>10}  "
              f"{'Stack IC':>10}  {'Regime IC':>10}")
        for reg, vals in regime_perf.items():
            n_s = vals.get("n_samples", 0)
            ic_s = vals.get("simple",   {}).get("ic", 0)
            ic_k = vals.get("stacking", {}).get("ic", 0)
            ic_r = vals.get("regime",   {}).get("ic", 0)
            print(f"  {reg:12s}  {n_s:>5}  {ic_s:>10.4f}  "
                  f"{ic_k:>10.4f}  {ic_r:>10.4f}")

        # ── Ensemble vs individual ─────────────────────────────
        plot_ensemble_vs_individual(df, master, stock, n_train + n_calib)

        # ── Full eval metrics for best ensemble ───────────────
        print(f"\n  Full OOS metrics — best={best_nm}:")
        full_m = compute_metrics(
            oos["actual_ret"].values,
            oos["best_ret"].values,
            oos["actual_dir"].values,
            oos["best_prob"].values,
            label=f"ens_{best_nm}",
        )

        # Store in report
        report["stocks"][stock]["full_oos_metrics"] = full_m
        report["stocks"][stock]["coverage"]          = cov_result
        report["stocks"][stock]["regime_performance"]= regime_perf


# ─────────────────────────────────────────────────────────────
# 7.  NEXT-DAY COMBINED RANKING
#     Includes predicted return + P(UP) + conformal interval
#     + quantile 50th (median forecast) + uncertainty width
# ─────────────────────────────────────────────────────────────

hdr("NEXT-DAY COMBINED RANKING")

ranking_rows = []

for stock, store in ensemble_store.items():
    master  = store["master"]
    best_nm = store["best_name"]
    q_hat   = store["q_hat"]
    mm      = report["stocks"].get(stock, {}).get("full_oos_metrics", {})

    if master.empty:
        continue

    last = master.iloc[-1]

    # Interval width as inverse confidence proxy
    interval_width = float(last.get("conf_hi_90", 0) - last.get("conf_lo_90", 0))
    confidence     = round(max(0, 1 - interval_width / (4 * q_hat + 1e-8)), 4)

    ranking_rows.append({
        "stock":          stock,
        "stock_name":     STOCK_FULL[stock],
        "best_strategy":  best_nm,
        "pred_ret_pct":   round(float(last["best_ret"]) * 100, 4),
        "prob_up":        round(float(last["best_prob"]), 4),
        "direction":      "UP" if float(last["best_ret"]) > 0 else "DOWN",
        "conf_lo_90_pct": round(float(last.get("conf_lo_90", 0)) * 100, 4),
        "conf_hi_90_pct": round(float(last.get("conf_hi_90", 0)) * 100, 4),
        "q50_pct":        round(float(last.get("q50", last["best_ret"])) * 100, 4),
        "interval_width": round(interval_width * 100, 4),
        "confidence":     confidence,
        "ic":             round(mm.get("ic",  0), 4),
        "r2":             round(mm.get("r2",  0), 4),
        "auc":            round(mm.get("auc", 0.5), 4),
        "da_pct":         round(mm.get("da",  0.5) * 100, 2),
        "current_regime": str(master.iloc[-1].get("regime", "Unknown")),
    })

ranking_rows.sort(key=lambda x: x["pred_ret_pct"], reverse=True)
for i, r in enumerate(ranking_rows):
    r["rank"] = i + 1

ranking_df = pd.DataFrame(ranking_rows)
ranking_df.to_csv(f"{ENS_DIR}/combined_ensemble_ranking.csv", index=False)

print(f"\n  {'Rk':>3}  {'Stock':12s}  {'Strat':8s}  "
      f"{'Ret%':>8s}  {'P(UP)':>6s}  {'Dir':>5s}  "
      f"{'90% CI':>22s}  {'Width':>7s}  {'Conf':>6s}")
for _, row in ranking_df.iterrows():
    ci = f"[{row['conf_lo_90_pct']:+.3f}%, {row['conf_hi_90_pct']:+.3f}%]"
    print(
        f"  {row['rank']:>3}  {row['stock_name']:12s}  "
        f"{row['best_strategy']:8s}  "
        f"{row['pred_ret_pct']:>+8.4f}  "
        f"{row['prob_up']:>6.4f}  {row['direction']:>5s}  "
        f"{ci:>22s}  {row['interval_width']:>6.3f}%  "
        f"{row['confidence']:>6.3f}"
    )

# ── Ranking bar chart ─────────────────────────────────────────
if not ranking_df.empty:
    fig, ax = plt.subplots(figsize=(13, 6))
    colors  = [
        "#4CAF50" if v > 0 else "#F44336"
        for v in ranking_df["pred_ret_pct"]
    ]
    bars = ax.bar(
        ranking_df["stock_name"],
        ranking_df["pred_ret_pct"],
        color=colors, alpha=0.85
    )
    ax.errorbar(
        ranking_df["stock_name"],
        ranking_df["pred_ret_pct"],
        yerr=[
            ranking_df["pred_ret_pct"] - ranking_df["conf_lo_90_pct"],
            ranking_df["conf_hi_90_pct"] - ranking_df["pred_ret_pct"],
        ],
        fmt="none", color="black", capsize=6, lw=1.5,
        label="Conformal 90% CI",
    )
    ax.axhline(0, color="black", lw=1.0)
    for bar, row in zip(bars, ranking_df.itertuples()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005 * np.sign(bar.get_height() + 1e-9),
            f"Rank {row.rank}\n{row.best_strategy}\n"
            f"IC={row.ic:.3f}",
            ha="center", va="bottom", fontsize=7,
        )
    ax.set_title(
        "Ensemble Next-Day Forecast Ranking\n"
        "Error bars = Conformal 90% CI  |  "
        "Label = rank / strategy / IC",
        fontweight="bold",
    )
    ax.set_ylabel("Predicted Return (%)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    savefig("combined_ranking")
    print(f"\n  Saved: combined_ranking.png")

# ─────────────────────────────────────────────────────────────
# 8.  SAVE FULL REPORT
# ─────────────────────────────────────────────────────────────

report["ranking"] = ranking_df.to_dict(orient="records")

with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*62}")
print(f"  Report   → {REPORT_PATH}")
print(f"  Forecasts → {ENS_DIR}/")
print(f"  Figures  → {FIG_DIR}/")
print(f"{'═'*62}")
print("\nEnsemble & Probabilistic Forecasting (Stage 14) complete.")