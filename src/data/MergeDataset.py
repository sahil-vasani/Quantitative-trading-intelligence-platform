"""
merge_data.py
-------------
Merges individual stock CSVs into a single sector-aware
multivariate time-series dataset.

Design decisions:
  - Inner join on trading dates → only dates all 6 stocks
    traded simultaneously are kept.  This prevents lookahead
    from forward-filled prices on non-trading days.
  - A merge-quality report documents how many dates each
    stock contributed and how many were lost to the inner join.
  - Calendar alignment metadata is saved so downstream
    walk-forward splits can respect the true trading calendar.
"""

import os
import json
import pandas as pd
from functools import reduce
from datetime import datetime
from pathlib import Path
# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

RAW_DIR = DATA_DIR / "raw"

PROCESSED_DIR = DATA_DIR / "processed"

METADATA_DIR = DATA_DIR / "metadata"

RAW_DIR.mkdir(parents=True, exist_ok=True)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

METADATA_DIR.mkdir(parents=True, exist_ok=True)

STOCK_FILES = {
    "tata":   RAW_DIR / "tata_power.csv",
    "ntpc":   RAW_DIR / "ntpc.csv",
    "nhpc":   RAW_DIR / "nhpc.csv",
    "sjvn":   RAW_DIR / "sjvn.csv",
    "jsw":    RAW_DIR / "jsw_energy.csv",
    "suzlon": RAW_DIR / "suzlon.csv",
    "vix":    RAW_DIR / "india_vix.csv",
}

OHLCV = ["Open", "High", "Low", "Close", "Volume"]

# ─────────────────────────────────────────────
# LOAD & RENAME
# ─────────────────────────────────────────────

individual_shapes = {}   # for merge quality report
dfs = []

for stock_name, file_path in STOCK_FILES.items():

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Raw file not found: {file_path}\n"
            f"Run collect_data.py first."
        )

    print(f"Loading  {stock_name}  ←  {file_path}")

    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"])

    # Record individual shape before merge
    individual_shapes[stock_name] = {
        "rows": len(df),
        "start": str(df["Date"].min().date()),
        "end":   str(df["Date"].max().date()),
    }

    # Rename OHLCV columns with stock prefix
    rename_map = {col: f"{stock_name}_{col.lower()}" for col in OHLCV}
    df.rename(columns=rename_map, inplace=True)

    dfs.append(df)

# ─────────────────────────────────────────────
# MERGE (inner join on Date)
# ─────────────────────────────────────────────

print("\nMerging all stocks on Date (inner join) ...")

merged_df = reduce(
    lambda left, right: pd.merge(left, right, on="Date", how="inner"),
    dfs,
)

# ─────────────────────────────────────────────
# SORT & RESET
# ─────────────────────────────────────────────

merged_df.sort_values("Date", inplace=True)
merged_df.reset_index(drop=True, inplace=True)

# ─────────────────────────────────────────────
# COLUMN ORDER  (Date | tata_* | ntpc_* | ...)
# ─────────────────────────────────────────────

ordered_cols = ["Date"]
for stock_name in STOCK_FILES.keys():
    for col in OHLCV:
        ordered_cols.append(f"{stock_name}_{col.lower()}")

merged_df = merged_df[ordered_cols]

# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────

save_path = PROCESSED_DIR / "merged_market_data.csv"
merged_df.to_csv(save_path, index=False)

print(f"\nSaved  →  {save_path}")
print(f"Shape  :  {merged_df.shape}")
print(f"Dates  :  {merged_df['Date'].min().date()}  →  {merged_df['Date'].max().date()}")
print(merged_df.head(3).to_string(index=False))

# ─────────────────────────────────────────────
# MERGE QUALITY REPORT
# ─────────────────────────────────────────────

rows_lost = {}
for name, info in individual_shapes.items():
    rows_lost[name] = info["rows"] - len(merged_df)

merge_report = {
    "merged_at":         datetime.utcnow().isoformat() + "Z",
    "merge_type":        "inner join on Date",
    "final_rows":        len(merged_df),
    "final_cols":        len(merged_df.columns),
    "date_start":        str(merged_df["Date"].min().date()),
    "date_end":          str(merged_df["Date"].max().date()),
    "individual_stocks": individual_shapes,
    "rows_lost_per_stock_vs_merged": rows_lost,
    "note": (
        "Inner join keeps only dates where ALL 6 stocks have data. "
        "Rows lost reflects NSE holidays, listing gaps, or data gaps "
        "specific to each stock.  No forward-fill applied — "
        "downstream models must not assume price continuity."
    ),
}

report_path = METADATA_DIR / "merge_quality_report.json"
with open(report_path, "w") as f:
    json.dump(merge_report, f, indent=2, default=str)

print(f"\nMerge quality report  →  {report_path}")
print("\nMerge completed successfully.")