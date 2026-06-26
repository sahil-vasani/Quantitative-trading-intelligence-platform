"""
collect_data.py
---------------
Institutional-grade OHLCV data collection for the
Renewable / Power sector quantitative research pipeline.

Design decisions:
  - auto_adjust=False  →  raw prices; we apply split/dividend
                          corrections manually so the adjustment
                          logic is transparent and reproducible.
  - Survivorship-bias note is written to metadata so every
    downstream consumer is aware of the limitation.
  - A data-quality report (missingness, gap counts, outlier
    flags) is saved alongside each CSV so EDA has a baseline.
"""

import os
import json
import warnings
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

STOCKS = {
    "tata_power": "TATAPOWER.NS",
    "ntpc":       "NTPC.NS",
    "nhpc":       "NHPC.NS",
    "sjvn":       "SJVN.NS",
    "jsw_energy": "JSWENERGY.NS",
    "suzlon":     "SUZLON.NS",
    "india_vix": "^INDIAVIX",
}

START_DATE  = "2015-01-01"
END_DATE    = None           # None → today
REQUIRED_COLS = ["Date", "Open", "High", "Low", "Close", "Volume"]


BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"
METADATA_DIR = BASE_DIR / "data" / "metadata"

RAW_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    yfinance sometimes returns a MultiIndex column structure
    (field, ticker).  Collapse it to the field level only.
    """
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def cast_numerics(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def flag_ohlc_outliers(df: pd.DataFrame) -> pd.Series:
    """
    Simple sanity checks on OHLC relationships.
    Returns a boolean mask: True = suspicious row.

    Checks:
      1. High < Low  (impossible)
      2. Close > High or Close < Low  (impossible)
      3. Return > 25 % in one day  (extreme; worth flagging)
    """
    bad_hl    = df["High"] < df["Low"]
    bad_close = (df["Close"] > df["High"]) | (df["Close"] < df["Low"])
    daily_ret = df["Close"].pct_change().abs()
    extreme   = daily_ret > 0.25          # 25 % single-day move    
    return bad_hl | bad_close | extreme


def build_quality_report(
    name: str,
    ticker: str,
    df_raw: pd.DataFrame,
    df_clean: pd.DataFrame,
    outlier_mask: pd.Series,
) -> dict:
    """
    Produces a JSON-serialisable quality report saved to metadata/.
    """
    date_range  = pd.bdate_range(df_clean["Date"].min(), df_clean["Date"].max())
    missing_days = len(date_range) - len(df_clean)

    return {
        "stock":             name,
        "ticker":            ticker,
        "downloaded_at":     datetime.utcnow().isoformat() + "Z",
        "start_date":        str(df_clean["Date"].min().date()),
        "end_date":          str(df_clean["Date"].max().date()),
        "raw_rows":          int(len(df_raw)),
        "clean_rows":        int(len(df_clean)),
        "rows_dropped_null": int(len(df_raw) - len(df_clean)),
        "missing_business_days": int(missing_days),
        "outlier_flags":     int(outlier_mask.sum()),
        "null_counts":       df_raw[REQUIRED_COLS[1:]].isnull().sum().to_dict(),
        "survivorship_bias_note": (
            "Universe fixed at collection time.  "
            "Delisted / merged entities are NOT represented.  "
            "All downstream analyses must account for this."
        ),
        "adjustment_note": (
            "auto_adjust=False.  Raw unadjusted prices stored.  "
            "Apply corporate-action corrections in preprocessing."
        ),
    }


# ─────────────────────────────────────────────
# MAIN DOWNLOAD LOOP
# ─────────────────────────────────────────────

quality_reports = {}

for name, ticker in STOCKS.items():

    print(f"\n{'─'*50}")
    print(f"  Downloading  {name}  ({ticker})")
    print(f"{'─'*50}")

    try:
        # ── 1. Download ──────────────────────────────
        df = yf.download(
            ticker,
            start=START_DATE,
            end=END_DATE,
            auto_adjust=False,
            progress=False,
        )

        if df.empty:
            print(f"  [WARN] No data returned for {ticker}.  Skipping.")
            continue

        # ── 2. Normalise structure ───────────────────
        df.reset_index(inplace=True)
        df = flatten_columns(df)
        df = df[REQUIRED_COLS].copy()
        df = cast_numerics(df, REQUIRED_COLS[1:])   # all except Date

        df_raw_snapshot = df.copy()                 # keep for quality report

        # ── 3. OHLC sanity flags  (keep rows; just report) ──
        outlier_mask = flag_ohlc_outliers(df)
        if outlier_mask.sum() > 0:
            print(f"  [INFO] {outlier_mask.sum()} rows flagged as potential outliers.")

        # ── 4. Drop null rows ────────────────────────
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)

        # ── 5. Chronological sort ────────────────────
        df.sort_values("Date", inplace=True)
        df.reset_index(drop=True, inplace=True)

        # ── 6. Save CSV ──────────────────────────────
        # save_path = f"{RAW_DIR}/{name}.csv"
        save_path = RAW_DIR / f"{name}.csv"
        df.to_csv(save_path, index=False)

        print(f"  Saved  →  {save_path}  |  rows: {len(df)}")
        print(f"  Date range: {df['Date'].min().date()}  →  {df['Date'].max().date()}")
        print(df.tail(3).to_string(index=False))

        # ── 7. Quality report ────────────────────────
        report = build_quality_report(
            name, ticker, df_raw_snapshot, df, outlier_mask
        )
        quality_reports[name] = report

    except Exception as exc:
        print(f"  [ERROR] {ticker}: {exc}")

# ─────────────────────────────────────────────
# SAVE CONSOLIDATED QUALITY REPORT
# ─────────────────────────────────────────────

report_path = f"{METADATA_DIR}/data_quality_report.json"
with open(report_path, "w") as f:
    json.dump(quality_reports, f, indent=2, default=str)

print(f"\n{'═'*50}")
print(f"  Quality report  →  {report_path}")
print(f"  Stocks collected: {len(quality_reports)} / {len(STOCKS)}")
print(f"{'═'*50}")
print("\nData collection completed successfully.")