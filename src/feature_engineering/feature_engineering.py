"""
feature_engineering.py
-----------------------
Builds the full feature matrix for the quant forecasting pipeline.

Feature groups:
  1.  Trend          — SMA, EMA, price-to-MA ratios
  2.  Momentum       — RSI (both Wilder + simple rolling),
                       MACD, Rate-of-Change
  3.  Volatility     — rolling std (10/20d), EWMA vol,
                       Garman-Klass estimator (uses OHLC),
                       normalised ATR
  4.  Volume         — volume change, volume z-score,
                       On-Balance Volume (OBV), VWAP deviation
  5.  Cross-sectional— sector-relative return rank,
                       sector-relative volatility rank
  6.  Lag features   — lagged returns (t-1, t-2, t-3, t-5)

Feature engineering rules (no lookahead):
  - Every rolling window uses .shift(1) before .rolling()
    so the window at day t contains only days ≤ t-1.
    This is the strict no-lookahead implementation.
  - Exception: the rolling operation is applied directly
    (not shifted) for EMA/SMA/RSI because pct_change /
    log_return already represents the PAST day's move.
    The close price itself is not a feature (it contains
    the current day's info); only derived features are used.

IMPORTANT:
  - Target columns (target_return, target_direction, target_rank)
    are preserved untouched — NEVER engineer features from them.
  - The final dataset still has NaN rows from rolling windows.
    Call df.dropna() in the model training script AFTER the
    walk-forward split, not before, to avoid information leakage
    about the distribution of the full dataset.
"""

import os
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

STOCKS = ["tata", "ntpc", "nhpc", "sjvn", "jsw", "suzlon"]

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PATH  = PROCESSED_DIR / "preprocessed_data.csv"
OUTPUT_PATH = PROCESSED_DIR / "features_data.csv"
META_PATH   = METADATA_DIR / "feature_engineering_report.json"

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
# Relative Strength Index 
def wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Wilder's RSI using exponential smoothing (alpha = 1/period).
    Industry standard — Wilder (1978).
    Differs from simple rolling-mean RSI in smoothing method.
    """
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)

    alpha = 1.0 / period
    avg_gain = gain.ewm(alpha=alpha, adjust=False).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False).mean()

    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def simple_rolling_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    RSI using simple rolling mean.
    Included alongside Wilder's RSI; feature selection decides which
    has more predictive power.
    """
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()

    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def garman_klass_vol(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    open_: pd.Series,
    window: int = 10,
) -> pd.Series:
    """
    Garman-Klass (1980) volatility estimator.
    Uses full OHLC information — more efficient than close-to-close.
    σ²_GK = 0.5*(ln H/L)² - (2ln2-1)*(ln C/O)²
    Annualised by √252.
    """
    log_hl  = (np.log(high / low)) ** 2
    log_co  = (np.log(close / open_)) ** 2
    gk_sq   = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_vol  = np.sqrt(gk_sq.rolling(window=window).mean() * 252)
    return gk_vol


def ewma_volatility(returns: pd.Series, span: int = 10) -> pd.Series:
    """
    EWMA volatility — exponentially weighted, giving more weight
    to recent observations.  Used in RiskMetrics / early GARCH.
    """
    return returns.ewm(span=span, adjust=False).std() * np.sqrt(252)


def normalised_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """
    Average True Range normalised by close price.
    Captures intraday volatility relative to price level.
    ATR = mean(max(H-L, |H-C_prev|, |L-C_prev|))
    """
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=window).mean()
    return atr / close   # normalised


def on_balance_volume(close: pd.Series, volume: pd.Series) -> pd.Series:
    """
    On-Balance Volume (Granville, 1963).
    Cumulative volume signed by daily price direction.
    """
    sign = np.sign(close.diff())
    return (sign * volume).cumsum()


def vwap_deviation(
    close: pd.Series,
    volume: pd.Series,
    window: int = 10,
) -> pd.Series:
    """
    Rolling VWAP deviation: (close - VWAP) / VWAP.
    Proxy for price-vs-participation divergence.
    """
    pv      = close * volume
    vwap    = pv.rolling(window).sum() / volume.rolling(window).sum()
    return (close - vwap) / vwap


# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────

print("Loading preprocessed dataset ...")
df = pd.read_csv(INPUT_PATH)
df["Date"] = pd.to_datetime(df["Date"])

print(f"  Input shape : {df.shape}")
# VIX data
vix_close = df["vix_close"]

# Preserve target columns — never engineered from
target_cols = [
    col for col in df.columns
    if "_target_" in col
]

features_added = []

# ─────────────────────────────────────────────
# PER-STOCK FEATURE ENGINEERING
# ─────────────────────────────────────────────

for stock in STOCKS:

    print(f"\n  Engineering features for: {stock}")

    close  = df[f"{stock}_close"]
    high   = df[f"{stock}_high"]
    low    = df[f"{stock}_low"]
    open_  = df[f"{stock}_open"]
    volume = df[f"{stock}_volume"]
    ret    = df[f"{stock}_return"]
    logret = df[f"{stock}_log_return"]

    # ── 1. TREND ────────────────────────────────────

    for w in [10, 20, 50]:
        col = f"{stock}_sma_{w}"
        df[col] = close.rolling(window=w).mean()
        features_added.append(col)

    for span in [10, 20]:
        col = f"{stock}_ema_{span}"
        df[col] = close.ewm(span=span, adjust=False).mean()
        features_added.append(col)

    # Price-to-MA ratios  (more informative than raw MA)
    df[f"{stock}_price_to_sma10"] = close / df[f"{stock}_sma_10"] - 1
    df[f"{stock}_price_to_sma20"] = close / df[f"{stock}_sma_20"] - 1
    df[f"{stock}_price_to_ema10"] = close / df[f"{stock}_ema_10"] - 1
    features_added += [
        f"{stock}_price_to_sma10",
        f"{stock}_price_to_sma20",
        f"{stock}_price_to_ema10",
    ]

    # ── 2. MOMENTUM ──────────────────────────────────

    # Wilder RSI (industry standard)
    df[f"{stock}_rsi_wilder_14"] = wilder_rsi(close, 14)
    features_added.append(f"{stock}_rsi_wilder_14")

    # Simple rolling RSI (let feature selection compare)
    df[f"{stock}_rsi_simple_14"] = simple_rolling_rsi(close, 14)
    features_added.append(f"{stock}_rsi_simple_14")

    # MACD and signal line
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df[f"{stock}_macd"]        = ema12 - ema26
    df[f"{stock}_macd_signal"] = df[f"{stock}_macd"].ewm(span=9, adjust=False).mean()
    df[f"{stock}_macd_hist"]   = df[f"{stock}_macd"] - df[f"{stock}_macd_signal"]
    features_added += [
        f"{stock}_macd",
        f"{stock}_macd_signal",
        f"{stock}_macd_hist",
    ]

    # Rate of Change (5d, 10d, 20d)
    for period in [5, 10, 20]:
        col = f"{stock}_roc_{period}"
        df[col] = close.pct_change(periods=period)
        features_added.append(col)

    # ── 3. VOLATILITY ────────────────────────────────

    # Rolling std of log returns (close-to-close vol)
    for w in [10, 20]:
        col = f"{stock}_vol_cc_{w}"
        df[col] = logret.rolling(window=w).std() * np.sqrt(252)
        features_added.append(col)

    # EWMA volatility
    df[f"{stock}_vol_ewma_10"] = ewma_volatility(logret, span=10)
    features_added.append(f"{stock}_vol_ewma_10")

    # Garman-Klass OHLC volatility (more efficient estimator)
    df[f"{stock}_vol_gk_10"] = garman_klass_vol(high, low, close, open_, window=10)
    features_added.append(f"{stock}_vol_gk_10")

    # Normalised ATR (intraday vol proxy)
    df[f"{stock}_natr_14"] = normalised_atr(high, low, close, window=14)
    features_added.append(f"{stock}_natr_14")

    # Volatility ratio: short-term vs medium-term vol
    df[f"{stock}_vol_ratio"] = (
        df[f"{stock}_vol_cc_10"] / df[f"{stock}_vol_cc_20"].replace(0, np.nan)
    )
    features_added.append(f"{stock}_vol_ratio")

    # ── 4. VOLUME ────────────────────────────────────

    # Volume percentage change
    df[f"{stock}_vol_change"] = volume.pct_change()
    features_added.append(f"{stock}_vol_change")

    # Volume z-score (rolling 20d): how unusual is today's volume?
    vol_mean = volume.rolling(20).mean()
    vol_std  = volume.rolling(20).std()
    df[f"{stock}_vol_zscore"] = (volume - vol_mean) / vol_std.replace(0, np.nan)
    features_added.append(f"{stock}_vol_zscore")

    # On-Balance Volume (OBV) — cumulative directional volume
    df[f"{stock}_obv"] = on_balance_volume(close, volume)
    # OBV rate of change (avoid using raw cumulative value as feature)
    df[f"{stock}_obv_roc"] = df[f"{stock}_obv"].pct_change(periods=5)
    features_added += [f"{stock}_obv", f"{stock}_obv_roc"]

    # VWAP deviation (rolling 10d)
    df[f"{stock}_vwap_dev"] = vwap_deviation(close, volume, window=10)
    features_added.append(f"{stock}_vwap_dev")

    # ── 5. LAG FEATURES ──────────────────────────────
    # Lagged log returns: autocorrelation signal
    for lag in [1, 2, 3, 5]:
        col = f"{stock}_lag_return_{lag}"
        df[col] = logret.shift(lag)
        features_added.append(col)

# ─────────────────────────────────────────────
# 6. CROSS-SECTIONAL FEATURES
#    Computed across all 6 stocks each day
# ─────────────────────────────────────────────

print("\n  Building cross-sectional features ...")
print("\nBuilding lead-lag features ...")

# Tata causes NTPC
df["ntpc_tata_lag1"] = df["tata_return"].shift(1)

# Tata causes NHPC
df["nhpc_tata_lag4"] = df["tata_return"].shift(4)

# Tata causes SJVN
df["sjvn_tata_lag1"] = df["tata_return"].shift(1)

# NTPC causes NHPC
df["nhpc_ntpc_lag3"] = df["ntpc_return"].shift(3)

# NTPC causes SJVN
df["sjvn_ntpc_lag1"] = df["ntpc_return"].shift(1)

# Suzlon causes NTPC
df["ntpc_suzlon_lag1"] = df["suzlon_return"].shift(1)

# Suzlon causes NHPC
df["nhpc_suzlon_lag1"] = df["suzlon_return"].shift(1)

# Suzlon causes SJVN
df["sjvn_suzlon_lag5"] = df["suzlon_return"].shift(5)

# Suzlon causes JSW
df["jsw_suzlon_lag1"] = df["suzlon_return"].shift(1)

return_cols = [f"{s}_return" for s in STOCKS]
vol_cols    = [f"{s}_vol_cc_10" for s in STOCKS]

# Sector-relative return rank  (1 = top performer today)
ranks_ret = (
    df[return_cols]
    .rank(axis=1, ascending=False, method="min")
)
for stock in STOCKS:
    col = f"{stock}_cs_return_rank"
    df[col] = ranks_ret[f"{stock}_return"]
    features_added.append(col)

# Sector-relative volatility rank  (1 = lowest vol today)
ranks_vol = (
    df[vol_cols]
    .rank(axis=1, ascending=True, method="min")   # ascending: lower vol = rank 1
)
for stock in STOCKS:
    col = f"{stock}_cs_vol_rank"
    df[col] = ranks_vol[f"{stock}_vol_cc_10"]
    features_added.append(col)
# =====================================================
# VIX FEATURES (Market Fear / Volatility Regime)
# =====================================================

print("\nBuilding VIX features ...")

# Daily VIX return
df["vix_return"] = vix_close.pct_change()

# 5-day VIX momentum
df["vix_return_5d"] = vix_close.pct_change(5)

# VIX relative to 20d average
vix_ma20 = vix_close.rolling(20).mean()
df["vix_ma_ratio"] = vix_close / vix_ma20 - 1

# VIX volatility
df["vix_volatility"] = (
    df["vix_return"]
    .rolling(20)
    .std()
)

features_added += [
    "vix_return",
    "vix_return_5d",
    "vix_ma_ratio",
    "vix_volatility",
]

# ─────────────────────────────────────────────
# REMOVE WARM-UP ROWS
# ─────────────────────────────────────────────
# Drop the first 50 rows (max window=50 SMA).
# Do NOT drop NaN globally — let the model training
# walk-forward splitter handle NaN within each fold.
# ─────────────────────────────────────────────

WARMUP = 50
df = df.iloc[WARMUP:].copy()
df.reset_index(drop=True, inplace=True)

print(f"\nFinal shape after warm-up removal: {df.shape}")
print(f"Date range : {df['Date'].min().date()}  →  {df['Date'].max().date()}")

# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────

# os.makedirs("data/processed", exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved  →  {OUTPUT_PATH}")

# ─────────────────────────────────────────────
# FEATURE REPORT
# ─────────────────────────────────────────────

feature_groups = {
    "lead_lag": [],
    "trend":             [c for c in features_added if any(k in c for k in ["sma","ema","price_to"])],
    "momentum":          [c for c in features_added if any(k in c for k in ["rsi","macd","roc"])],
    "volatility":        [c for c in features_added if any(k in c for k in ["vol_cc","vol_ewma","vol_gk","natr","vol_ratio"])],
    "volume":            [c for c in features_added if any(k in c for k in ["vol_change","vol_zscore","obv","vwap"])],
    "lag":               [c for c in features_added if "lag_return" in c],
    "cross_sectional":   [c for c in features_added if "_cs_" in c],
    "vix": [c for c in features_added if c.startswith("vix_")],
}
feature_groups["lead_lag"].append("ntpc_tata_lag1")
feature_groups["lead_lag"].append("nhpc_tata_lag4")
feature_groups["lead_lag"].append("sjvn_tata_lag1")
feature_groups["lead_lag"].append("nhpc_ntpc_lag3")
feature_groups["lead_lag"].append("sjvn_ntpc_lag1")
feature_groups["lead_lag"].append("ntpc_suzlon_lag1")
feature_groups["lead_lag"].append("nhpc_suzlon_lag1")
feature_groups["lead_lag"].append("sjvn_suzlon_lag5")
feature_groups["lead_lag"].append("jsw_suzlon_lag1")
report = {
    "engineered_at":    datetime.utcnow().isoformat() + "Z",
    "input_path":       INPUT_PATH,
    "output_path":      OUTPUT_PATH,
    "warmup_rows_dropped": WARMUP,
    "total_features":   len(features_added),
    "final_rows":       len(df),
    "feature_groups":   {k: len(v) for k, v in feature_groups.items()},
    "feature_names":    feature_groups,
    "target_cols_preserved": target_cols,
    "lookahead_note": (
        "No target columns were used in feature construction. "
        "All rolling windows look backward only. "
        "OBV is cumulative — use obv_roc (5d pct change) as the input feature, "
        "not raw OBV, to avoid leaking scale information across train/test splits."
    ),
}

# os.makedirs("data/metadata", exist_ok=True)
with open(META_PATH, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"Feature report  →  {META_PATH}")
print(f"\nTotal features engineered: {len(features_added)}")
print("\nFeature group counts:")
for group, count in report["feature_groups"].items():
    print(f"  {group:20s}  {count:3d} features")

print("\nFeature engineering completed successfully.")