"""
stat_arb.py  —  Stage 17
Quantitative Renewable-Sector Forecasting Pipeline — Trading Layer

Statistical Arbitrage: pairs trading + basket strategy.

Both pairs + basket stat arb.
Entry: Z-score threshold + Kalman filter dynamic hedge ratio.
Pairs: re-tested fresh here (all combinations of 6 stocks).

Outputs:
  data/stat_arb/pair_signals.csv
  data/stat_arb/basket_signals.csv
  data/stat_arb/next_day_stat_arb.csv
  reports/figures/stat_arb/*.png
  reports/stat_arb_report.json
"""

import os, json, warnings
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from pykalman import KalmanFilter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1.  CONFIG
# ─────────────────────────────────────────────

STOCKS = ["tata", "ntpc", "nhpc", "sjvn", "jsw", "suzlon"]
STOCK_FULL = {
    "tata":"Tata Power","ntpc":"NTPC","nhpc":"NHPC",
    "sjvn":"SJVN","jsw":"JSW Energy","suzlon":"Suzlon",
}
COLORS = {
    "tata":"#2196F3","ntpc":"#FF9800","nhpc":"#4CAF50",
    "sjvn":"#9C27B0","jsw":"#F44336","suzlon":"#00BCD4",
}

PREP_PATH = "data/processed/preprocessed_data.csv"
FEAT_PATH = "data/processed/features_data.csv"

STAT_ARB_DIR = "data/stat_arb"
FIG_DIR      = "reports/figures/stat_arb"
REPORT_PATH  = "reports/stat_arb_report.json"

Path(STAT_ARB_DIR).mkdir(parents=True, exist_ok=True)
Path(FIG_DIR).mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(exist_ok=True)

# Cointegration & spread params
COINT_ALPHA    = 0.05
MAX_HALF_LIFE  = 60       # days — ignore pairs too slow to trade
MIN_HALF_LIFE  = 2        # days — ignore pairs too fast (noise)
Z_ENTRY        = 2.0      # z-score to enter trade
Z_EXIT         = 0.5      # z-score to exit trade
Z_STOP         = 3.5      # emergency exit if spread keeps widening
ROLLING_WINDOW = 60       # z-score rolling mean/std window
TRAIN_RATIO    = 0.70

# Kalman filter process noise
KALMAN_DELTA   = 1e-5     # smaller = slower adaptation of hedge ratio

# Half-Kelly position sizing
HALF_KELLY     = 0.5
MAX_LEG_PCT    = 0.15     # max 15% of portfolio per leg

def savefig(name):
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

def hdr(t):
    print(f"\n{'═'*56}\n  {t}\n{'═'*56}")

# ─────────────────────────────────────────────
# 2.  LOAD CLOSE PRICES
# ─────────────────────────────────────────────

hdr("LOADING DATA")

df = pd.read_csv(PREP_PATH, parse_dates=["Date"], index_col="Date")

closes = pd.DataFrame(
    {s: df[f"{s}_close"] for s in STOCKS if f"{s}_close" in df.columns}
).dropna()

log_rets = np.log(closes / closes.shift(1)).dropna()

n        = len(closes)
n_train  = int(n * TRAIN_RATIO)
n_test   = n - n_train

closes_train = closes.iloc[:n_train]
closes_test  = closes.iloc[n_train:]

print(f"  Loaded: {n} rows | Train: {n_train} | Test: {n_test}")
print(f"  Train: {closes_train.index[0].date()} → {closes_train.index[-1].date()}")
print(f"  Test:  {closes_test.index[0].date()}  → {closes_test.index[-1].date()}")

report = {
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "pairs_tested":  0,
    "valid_pairs":   [],
    "pair_metrics":  {},
    "basket_metrics": {},
}

# ─────────────────────────────────────────────
# 3.  HELPER FUNCTIONS
# ─────────────────────────────────────────────

def hurst_exponent(series: pd.Series, max_lag: int = 100) -> float:
    """H < 0.5 = mean-reverting, H = 0.5 = random walk."""
    vals = series.dropna().values
    n    = len(vals)
    lags, rs = [], []
    for lag in range(2, min(max_lag, n // 2)):
        chunks = [vals[i:i+lag] for i in range(0, n - lag, lag)]
        rv = []
        for c in chunks:
            if len(c) < 2: continue
            m   = np.mean(c)
            dev = np.cumsum(c - m)
            R   = dev.max() - dev.min()
            S   = np.std(c, ddof=1)
            if S > 0: rv.append(R / S)
        if rv:
            lags.append(lag)
            rs.append(np.mean(rv))
    if len(lags) < 2: return 0.5
    H, _ = np.polyfit(np.log(lags), np.log(rs), 1)
    return float(np.clip(H, 0, 1))


def half_life_ou(spread: pd.Series) -> float:
    """Half-life of Ornstein-Uhlenbeck mean reversion."""
    s   = spread.dropna()
    lag = s.shift(1).dropna()
    d   = s.diff().dropna()
    idx = lag.index.intersection(d.index)
    lag, d = lag[idx], d[idx]
    X   = add_constant(lag)
    lam = OLS(d, X).fit().params.iloc[1]
    if lam >= 0: return np.inf
    return float(-np.log(2) / np.log(1 + lam))


def kalman_hedge(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """
    Kalman filter: estimates time-varying hedge ratio β_t.
    State = [β, α], Observation = p1_t.
    Returns array of β estimates (one per day).
    """
    n    = len(p1)
    obs  = np.concatenate([p2.reshape(-1,1),
                           np.ones((n,1))], axis=1).reshape(n,1,2)
    tc   = KALMAN_DELTA / (1 - KALMAN_DELTA) * np.eye(2)

    kf = KalmanFilter(
        n_dim_obs=1, n_dim_state=2,
        initial_state_mean=[0,0],
        initial_state_covariance=np.eye(2),
        transition_matrices=np.eye(2),
        observation_matrices=obs,
        observation_covariance=[[1.0]],
        transition_covariance=tc,
    )
    state_means, _ = kf.filter(p1.reshape(-1,1))
    return state_means[:, 0]   # β_t


def build_spread(p1: pd.Series, p2: pd.Series,
                 beta: np.ndarray, alpha: float = 0.0) -> pd.Series:
    """Spread = p1 − β×p2 − α."""
    return pd.Series(
        p1.values - beta * p2.values - alpha,
        index=p1.index
    )


def zscore_series(spread: pd.Series, window: int = ROLLING_WINDOW) -> pd.Series:
    """Rolling z-score of spread."""
    mu  = spread.rolling(window).mean()
    sig = spread.rolling(window).std()
    return (spread - mu) / sig.replace(0, np.nan)


def kelly_position(spread_mean: float, spread_var: float) -> float:
    """Half-Kelly position size, capped at MAX_LEG_PCT."""
    if spread_var < 1e-12 or spread_mean <= 0:
        return MAX_LEG_PCT * 0.5   # default small size
    fk = spread_mean / spread_var * HALF_KELLY
    return float(np.clip(fk, 0.01, MAX_LEG_PCT))


# ─────────────────────────────────────────────
# 4.  COINTEGRATION SCREENING  (fresh, all pairs)
# ─────────────────────────────────────────────

hdr("COINTEGRATION SCREENING — ALL PAIRS")

all_pairs = list(combinations(STOCKS, 2))
valid_pairs = []

print(f"\n  Testing {len(all_pairs)} pairs on training data ...")
print(f"\n  {'Pair':28s}  {'EG p':>7s}  {'Half-life':>10s}  "
      f"{'Hurst':>7s}  {'Valid':>6s}")

for s1, s2 in all_pairs:
    if s1 not in closes_train.columns or s2 not in closes_train.columns:
        continue
    p1_tr = closes_train[s1]
    p2_tr = closes_train[s2]

    # Engle-Granger test
    try:
        _, eg_p, _ = coint(p1_tr, p2_tr)
    except Exception:
        continue

    if eg_p > COINT_ALPHA:
        print(f"  {s1+'_vs_'+s2:28s}  {eg_p:>7.4f}  {'—':>10s}  "
              f"{'—':>7s}  {'✗':>6s}")
        continue

    # OLS hedge ratio on training data
    X    = add_constant(p2_tr)
    res  = OLS(p1_tr, X).fit()
    beta = float(res.params.iloc[1])
    alph = float(res.params.iloc[0])

    # Build spread and check stationarity
    spread_tr = build_spread(p1_tr, p2_tr, np.full(len(p1_tr), beta), alph)
    adf_p     = adfuller(spread_tr.dropna(), autolag="AIC")[1]
    hl        = half_life_ou(spread_tr)
    H         = hurst_exponent(spread_tr)

    valid = (adf_p < COINT_ALPHA and
             MIN_HALF_LIFE <= hl <= MAX_HALF_LIFE and
             H < 0.5)

    flag = "✓" if valid else "✗"
    print(f"  {s1+'_vs_'+s2:28s}  {eg_p:>7.4f}  {hl:>10.1f}d  "
          f"{H:>7.3f}  {flag:>6s}")

    if valid:
        valid_pairs.append({
            "s1": s1, "s2": s2,
            "beta_ols": round(beta, 4),
            "alpha_ols": round(alph, 4),
            "eg_pval":  round(float(eg_p), 6),
            "half_life": round(hl, 1),
            "hurst":    round(H, 4),
        })

report["pairs_tested"] = len(all_pairs)
report["valid_pairs"]  = [f"{p['s1']}_vs_{p['s2']}" for p in valid_pairs]

print(f"\n  Valid pairs: {len(valid_pairs)} / {len(all_pairs)}")

# ─────────────────────────────────────────────
# 5.  PAIRS TRADING — SIGNAL GENERATION
# ─────────────────────────────────────────────

hdr("PAIRS TRADING SIGNALS")

pair_signal_rows  = []
pair_perf_rows    = []

for pair in valid_pairs:
    s1, s2  = pair["s1"], pair["s2"]
    hl      = pair["half_life"]
    max_hold = int(2 * hl)
    key     = f"{s1}_vs_{s2}"

    p1_full = closes[s1]
    p2_full = closes[s2]

    # ── Kalman hedge ratio on full series ─────────────────────
    beta_kalman = kalman_hedge(p1_full.values, p2_full.values)

    # Static OLS alpha (intercept doesn't change much)
    alpha_ols   = pair["alpha_ols"]

    # ── Build spread with Kalman β ─────────────────────────────
    spread_full = build_spread(p1_full, p2_full, beta_kalman, alpha_ols)

    # Z-score (rolling window)
    zscore      = zscore_series(spread_full, ROLLING_WINDOW)

    # ── Kelly sizing from training spread ─────────────────────
    spread_tr = spread_full.iloc[:n_train].dropna()
    sp_mean   = abs(float(spread_tr.mean()))
    sp_var    = float(spread_tr.var())
    pos_size  = kelly_position(sp_mean, sp_var)

    # ── Signal generation on TEST data only ───────────────────
    z_test    = zscore.iloc[n_train:].dropna()
    p1_test   = p1_full.iloc[n_train:]
    p2_test   = p2_full.iloc[n_train:]
    sp_test   = spread_full.iloc[n_train:]
    bk_test   = beta_kalman[n_train:]

    position  = 0    # current position: +1=long spread, -1=short spread, 0=flat
    entry_date = None
    days_held  = 0
    trade_rets = []

    for i, (date, z) in enumerate(z_test.items()):
        if pd.isna(z):
            continue

        # Compute daily P&L if in position
        if position != 0 and i > 0:
            ret_s1 = float(log_rets[s1].loc[date]) if date in log_rets.index else 0.0
            ret_s2 = float(log_rets[s2].loc[date]) if date in log_rets.index else 0.0
            pnl    = position * (ret_s1 - bk_test[i] * ret_s2)
            trade_rets.append(pnl)
            days_held += 1

        # Exit conditions
        exit_signal = False
        if position != 0:
            if abs(z) < Z_EXIT:            # profit target
                exit_signal = True
            elif abs(z) > Z_STOP:          # emergency stop (spread diverging)
                exit_signal = True
            elif days_held >= max_hold:    # time stop
                exit_signal = True

        if exit_signal:
            position  = 0
            days_held = 0

        # Entry conditions (only if flat)
        if position == 0:
            if z > Z_ENTRY:                # spread too wide → short spread
                position   = -1
                entry_date = date
                days_held  = 0
            elif z < -Z_ENTRY:             # spread too narrow → long spread
                position   = +1
                entry_date = date
                days_held  = 0

        # Record signal
        signal_str = ("SHORT_SPREAD" if position == -1 else
                      "LONG_SPREAD"  if position == +1 else "FLAT")

        pair_signal_rows.append({
            "date":         date,
            "pair":         key,
            "s1":           s1,  "s2": s2,
            "signal":       signal_str,
            "z_score":      round(float(z), 4),
            "spread":       round(float(sp_test.loc[date]) if date in sp_test.index else np.nan, 4),
            "beta_kalman":  round(float(bk_test[i]), 4),
            "beta_ols":     pair["beta_ols"],
            "position_pct": round(pos_size * 100, 3),
            "days_held":    days_held,
        })

    # ── Pair performance metrics ───────────────────────────────
    if trade_rets:
        ret_arr = np.array(trade_rets)
        sharpe  = (ret_arr.mean() / (ret_arr.std() + 1e-10)) * np.sqrt(252)
        win_r   = float((ret_arr > 0).mean())
        pf      = abs(ret_arr[ret_arr>0].sum() /
                      (ret_arr[ret_arr<0].sum() + 1e-10))
        ic_v, _ = spearmanr(
            [1 if p>0 else -1 for p in trade_rets],
            trade_rets
        )
    else:
        sharpe = win_r = pf = 0.0
        ic_v = 0.0

    report["pair_metrics"][key] = {
        "half_life":     pair["half_life"],
        "hurst":         pair["hurst"],
        "n_trade_days":  len(trade_rets),
        "sharpe":        round(float(sharpe), 4),
        "win_rate":      round(float(win_r),  4),
        "profit_factor": round(float(pf),     4),
    }

    pair_perf_rows.append({
        "pair": key, "sharpe": sharpe,
        "win_rate": win_r, "profit_factor": pf,
        "half_life": hl,
    })

    print(f"  {key:28s}  "
          f"Sharpe={sharpe:+.3f}  WR={win_r*100:.1f}%  "
          f"PF={pf:.2f}  HL={hl:.1f}d")


# ─────────────────────────────────────────────
# 6.  BASKET STAT ARB  (stock vs sector factor)
# ─────────────────────────────────────────────

hdr("BASKET STAT ARB — STOCK vs SECTOR")

# PCA sector factor from training returns
ret_tr      = log_rets.iloc[:n_train]
scaler_pca  = StandardScaler()
X_sc        = scaler_pca.fit_transform(ret_tr)
pca         = PCA(n_components=1)
pca.fit(X_sc)

# PC1 loading per stock (how much each stock loads on sector factor)
loadings = pd.Series(pca.components_[0], index=ret_tr.columns)

basket_signal_rows = []

for stock in STOCKS:
    if stock not in log_rets.columns:
        continue

    # Sector factor return (training fit, applied to full data)
    ret_full    = log_rets[stock]
    X_full      = scaler_pca.transform(log_rets)
    pc1_full    = pd.Series(pca.transform(X_full)[:, 0],
                            index=log_rets.index)
    loading_s   = float(loadings[stock])

    # Idiosyncratic return = actual − loading × sector_factor
    idio = ret_full - loading_s * pc1_full
    idio = idio.dropna()

    # Z-score of rolling idiosyncratic return
    idio_z = zscore_series(idio, ROLLING_WINDOW)

    # Kelly from training idio spread
    idio_tr  = idio.iloc[:n_train].dropna()
    idio_var = float(idio_tr.var())
    idio_mean= abs(float(idio_tr.mean()))
    pos_size = kelly_position(idio_mean, idio_var)

    # Signal generation on test period
    z_test = idio_z.iloc[n_train:].dropna()

    for date, z in z_test.items():
        if pd.isna(z):
            continue

        if z > Z_ENTRY:
            sig = "SHORT"    # stock ran ahead of sector → expect reversion
        elif z < -Z_ENTRY:
            sig = "LONG"     # stock lagged sector → expect catchup
        else:
            sig = "FLAT"

        basket_signal_rows.append({
            "date":         date,
            "stock":        stock,
            "stock_name":   STOCK_FULL[stock],
            "signal":       sig,
            "idio_z":       round(float(z), 4),
            "loading_pc1":  round(float(loading_s), 4),
            "position_pct": round(pos_size * 100, 3),
        })

basket_df = pd.DataFrame(basket_signal_rows)

# Quick eval
if not basket_df.empty:
    basket_df_eval = basket_df.copy()
    basket_df_eval["actual_ret"] = basket_df_eval.apply(
        lambda r: float(log_rets[r["stock"]].loc[r["date"]])
                  if r["date"] in log_rets.index else np.nan,
        axis=1
    )
    basket_df_eval.dropna(subset=["actual_ret"], inplace=True)
    basket_df_eval["trade_ret"] = basket_df_eval.apply(
        lambda r: r["actual_ret"] * (1 if r["signal"]=="LONG" else
                                     -1 if r["signal"]=="SHORT" else 0),
        axis=1
    )
    active_b = basket_df_eval[basket_df_eval["signal"] != "FLAT"]
    if len(active_b) > 5:
        arr_b    = active_b["trade_ret"].values
        b_sharpe = float(arr_b.mean() / (arr_b.std()+1e-10) * np.sqrt(252))
        b_wr     = float((arr_b > 0).mean())
        print(f"\n  Basket stats:  Sharpe={b_sharpe:+.3f}  WR={b_wr*100:.1f}%  "
              f"n_active={len(active_b)}")
        report["basket_metrics"] = {
            "sharpe": round(b_sharpe, 4),
            "win_rate": round(b_wr, 4),
            "n_active_signals": int(len(active_b)),
        }


# ─────────────────────────────────────────────
# 7.  SAVE DATA FILES
# ─────────────────────────────────────────────

hdr("SAVING OUTPUTS")

pair_df   = pd.DataFrame(pair_signal_rows)
if not pair_df.empty:
    pair_df.to_csv(f"{STAT_ARB_DIR}/pair_signals.csv", index=False)

if not basket_df.empty:
    basket_df.to_csv(f"{STAT_ARB_DIR}/basket_signals.csv", index=False)

# Combined next-day signals (last available date)
combined_rows = []
last_date = None
if not pair_df.empty:
    last_date = pd.to_datetime(pair_df["date"]).max()
    nd_pairs  = pair_df[pd.to_datetime(pair_df["date"]) == last_date]
    for _, r in nd_pairs.iterrows():
        if r["signal"] != "FLAT":
            combined_rows.append({
                "strategy": "pairs",
                "pair_or_stock": r["pair"],
                "signal": r["signal"],
                "z_score": r["z_score"],
                "position_pct": r["position_pct"],
            })

if not basket_df.empty:
    last_date_b = pd.to_datetime(basket_df["date"]).max()
    nd_basket   = basket_df[pd.to_datetime(basket_df["date"]) == last_date_b]
    for _, r in nd_basket.iterrows():
        if r["signal"] != "FLAT":
            combined_rows.append({
                "strategy": "basket",
                "pair_or_stock": r["stock_name"],
                "signal": r["signal"],
                "z_score": r["idio_z"],
                "position_pct": r["position_pct"],
            })

nd_df = pd.DataFrame(combined_rows)
if not nd_df.empty:
    nd_df.to_csv(f"{STAT_ARB_DIR}/next_day_stat_arb.csv", index=False)
    hdr("NEXT-DAY STAT ARB SIGNALS")
    print(f"\n  {'Strategy':8s}  {'Target':28s}  {'Signal':14s}  "
          f"{'Z-score':>8s}  {'Pos%':>6s}")
    for _, r in nd_df.iterrows():
        print(f"  {r['strategy']:8s}  {r['pair_or_stock']:28s}  "
              f"{r['signal']:14s}  {r['z_score']:>8.3f}  "
              f"{r['position_pct']:>5.2f}%")


# ─────────────────────────────────────────────
# 8.  FIGURES
# ─────────────────────────────────────────────

# Fig 1: Spread + Z-score per valid pair (top 4 by Sharpe)
top_pairs = sorted(pair_perf_rows, key=lambda x: x["sharpe"], reverse=True)[:4]

if top_pairs and not pair_df.empty:
    n_p = len(top_pairs)
    fig, axes = plt.subplots(n_p, 2, figsize=(16, 4 * n_p))
    if n_p == 1: axes = axes.reshape(1, 2)
    fig.suptitle("Top Pairs: Spread & Z-Score (Test Period)",
                 fontsize=13, fontweight="bold")

    for i, prow in enumerate(top_pairs):
        key = prow["pair"]
        sub = pair_df[pair_df["pair"] == key].copy()
        sub["date"] = pd.to_datetime(sub["date"])

        # Spread
        ax1 = axes[i, 0]
        ax1.plot(sub["date"], sub["spread"],
                 color="#2196F3", lw=1.0)
        ax1.axhline(sub["spread"].mean(), color="black",
                    lw=0.8, linestyle="--", label="Mean")
        ax1.set_title(f"{key} — Spread", fontsize=9)
        ax1.legend(fontsize=7)
        ax1.grid(alpha=0.3)

        # Z-score with entry/exit bands
        ax2 = axes[i, 1]
        ax2.plot(sub["date"], sub["z_score"],
                 color="#FF9800", lw=1.0, alpha=0.8)
        ax2.axhline( Z_ENTRY, color="red",   lw=1.2, linestyle="--",
                    label=f"+{Z_ENTRY}")
        ax2.axhline(-Z_ENTRY, color="green", lw=1.2, linestyle="--",
                    label=f"-{Z_ENTRY}")
        ax2.axhline( Z_EXIT,  color="gray",  lw=0.8, linestyle=":")
        ax2.axhline(-Z_EXIT,  color="gray",  lw=0.8, linestyle=":")
        ax2.axhline(0, color="black", lw=0.6)

        long_mask  = sub["signal"] == "LONG_SPREAD"
        short_mask = sub["signal"] == "SHORT_SPREAD"
        ax2.fill_between(sub["date"], sub["z_score"],
                         where=long_mask, alpha=0.3, color="green")
        ax2.fill_between(sub["date"], sub["z_score"],
                         where=short_mask, alpha=0.3, color="red")
        ax2.set_title(
            f"{key} — Z-score | Sharpe={prow['sharpe']:+.2f}  "
            f"HL={prow['half_life']:.1f}d",
            fontsize=9
        )
        ax2.legend(fontsize=7, ncol=2)
        ax2.grid(alpha=0.3)

    plt.tight_layout()
    savefig("01_spread_zscore")
    print(f"\n  Saved: 01_spread_zscore.png")

# Fig 2: Kalman vs static hedge ratio (best pair)
if top_pairs and valid_pairs:
    best_pair = next((p for p in valid_pairs
                      if f"{p['s1']}_vs_{p['s2']}" == top_pairs[0]["pair"]),
                     valid_pairs[0])
    s1, s2 = best_pair["s1"], best_pair["s2"]
    bk = kalman_hedge(closes[s1].values, closes[s2].values)

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(closes.index, bk, color="#2196F3", lw=1.5,
            label="Kalman (dynamic)")
    ax.axhline(best_pair["beta_ols"], color="red", lw=1.5,
               linestyle="--", label=f"OLS static={best_pair['beta_ols']:.3f}")
    ax.axvline(closes.index[n_train], color="black", lw=1.0,
               linestyle=":", label="Train/Test split")
    ax.set_title(
        f"Kalman vs Static Hedge Ratio — {s1} vs {s2}",
        fontweight="bold"
    )
    ax.set_ylabel("β (hedge ratio)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    savefig("02_kalman_hedge")
    print(f"  Saved: 02_kalman_hedge.png")

# Fig 3: Pair performance summary bar chart
if pair_perf_rows:
    perf_df = pd.DataFrame(pair_perf_rows).sort_values("sharpe", ascending=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Pairs Trading Performance (Walk-Forward Test)",
                 fontsize=12, fontweight="bold")

    for ax, col, title, baseline in zip(
        axes,
        ["sharpe", "win_rate", "profit_factor"],
        ["Sharpe Ratio", "Win Rate", "Profit Factor"],
        [0.0, 0.5, 1.0]
    ):
        colors = [COLORS.get(p.split("_vs_")[0], "#90A4AE")
                  for p in perf_df["pair"]]
        ax.bar(perf_df["pair"], perf_df[col], color=colors, alpha=0.8)
        ax.axhline(baseline, color="red", lw=1.2, linestyle="--")
        ax.set_title(title)
        ax.set_xticklabels(perf_df["pair"], rotation=30, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    savefig("03_pair_performance")
    print(f"  Saved: 03_pair_performance.png")

# Fig 4: Basket Z-score heatmap (last 40 days)
if not basket_df.empty:
    basket_df["date"] = pd.to_datetime(basket_df["date"])
    pivot = basket_df.pivot(index="date", columns="stock", values="idio_z")
    pivot = pivot.tail(40)

    if not pivot.empty:
        fig, ax = plt.subplots(figsize=(14, 5))
        sns.heatmap(
            pivot.T, ax=ax, cmap="RdYlGn", center=0,
            linewidths=0.3, annot=False,
            vmin=-3, vmax=3,
            yticklabels=[STOCK_FULL.get(s,s) for s in pivot.columns],
            cbar_kws={"label":"Idiosyncratic Z-score"},
        )
        ax.set_title(
            "Basket Stat Arb: Idiosyncratic Z-score (Last 40 Days)\n"
            "Red > +2 = SHORT | Green < -2 = LONG",
            fontweight="bold"
        )
        plt.tight_layout()
        savefig("04_basket_signals")
        print(f"  Saved: 04_basket_signals.png")


# ─────────────────────────────────────────────
# 9.  SAVE REPORT
# ─────────────────────────────────────────────

with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*56}")
print(f"  Report   → {REPORT_PATH}")
print(f"  Signals  → {STAT_ARB_DIR}/")
print(f"  Figures  → {FIG_DIR}/")
print(f"{'═'*56}")
print("\nStatistical Arbitrage (Stage 17) completed successfully.")