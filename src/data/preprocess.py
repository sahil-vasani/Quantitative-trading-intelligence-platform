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

INPUT_PATH  = PROCESSED_DIR / "merged_market_data.csv"
OUTPUT_PATH = PROCESSED_DIR / "preprocessed_data.csv"
META_PATH   = METADATA_DIR / "preprocessing_report.json"

MAX_FFILL_DAYS = 2    # maximum consecutive forward-fill days allowed

# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────

print("Loading merged dataset ...")
df = pd.read_csv(INPUT_PATH)
df["Date"] = pd.to_datetime(df["Date"])

print(f"  Raw shape : {df.shape}")

# ─────────────────────────────────────────────
# 1. CHRONOLOGICAL SORT
# ─────────────────────────────────────────────

df.sort_values("Date", inplace=True)
df.reset_index(drop=True, inplace=True)

# ─────────────────────────────────────────────
# 2. DUPLICATE DATE CHECK
# ─────────────────────────────────────────────

dup_count = df["Date"].duplicated().sum()
if dup_count > 0:
    print(f"  [WARN] {dup_count} duplicate dates found.  Keeping last occurrence.")
    df.drop_duplicates(subset="Date", keep="last", inplace=True)
    df.reset_index(drop=True, inplace=True)
else:
    print(f"  No duplicate dates found.")

# ─────────────────────────────────────────────
# 3. MISSING VALUE AUDIT + LIMITED FORWARD-FILL
# ─────────────────────────────────────────────

null_before = df.isnull().sum().sum()

# Forward-fill up to MAX_FFILL_DAYS only (NSE settlement gaps)
close_cols = [f"{s}_close" for s in STOCKS]
df[close_cols] = df[close_cols].ffill(limit=MAX_FFILL_DAYS)

# Any remaining nulls: drop the row
df.dropna(subset=close_cols, inplace=True)

null_after = df.isnull().sum().sum()
print(f"  Nulls before ffill: {null_before}  |  after: {null_after}")

df.reset_index(drop=True, inplace=True)

# ─────────────────────────────────────────────
# 4 & 5. RETURNS
# ─────────────────────────────────────────────

print("\nComputing returns ...")

for stock in STOCKS:

    close = df[f"{stock}_close"]

    # Simple return
    df[f"{stock}_return"] = close.pct_change()

    # Log return  (preferred for statistical models)
    df[f"{stock}_log_return"] = np.log(close / close.shift(1))

# ─────────────────────────────────────────────
# 6. EXCESS RETURN vs EQUAL-WEIGHT SECTOR MEAN
#    captures idiosyncratic alpha component
# ─────────────────────────────────────────────

return_cols = [f"{s}_return" for s in STOCKS]
df["sector_mean_return"] = df[return_cols].mean(axis=1)

for stock in STOCKS:
    df[f"{stock}_excess_return"] = (
        df[f"{stock}_return"] - df["sector_mean_return"]
    )

# ─────────────────────────────────────────────
# 7. TARGET VARIABLES  (shift(-1) = next day)
#    These are forward-looking by construction.
#    Store them here but NEVER use as model input features.
# ─────────────────────────────────────────────

print("Building target variables (lookahead-safe via shift(-1)) ...")

for stock in STOCKS:

    # (a) Regression target: next-day log return
    df[f"{stock}_target_return"] = df[f"{stock}_log_return"].shift(-1)

    # (b) Classification target: next-day direction
    #     1 = positive return, 0 = zero or negative
    df[f"{stock}_target_direction"] = (
        df[f"{stock}_target_return"] > 0
    ).astype(int)

# (c) Ranking target: each day, rank the 6 stocks by expected
#     next-day return.  Rank 1 = highest expected return.
#     Built from the regression targets (already shifted -1).
target_return_cols = [f"{s}_target_return" for s in STOCKS]

# rank(ascending=False) → stock with highest next-day return = rank 1
ranks = (
    df[target_return_cols]
    .rank(axis=1, ascending=False, method="min")
    .astype("Int64")   # nullable int handles NaN in last row
)
for stock in STOCKS:
    df[f"{stock}_target_rank"] = ranks[f"{stock}_target_return"]

# ─────────────────────────────────────────────
# 8. REMOVE INITIAL NaN ROWS
#    - First row: return = NaN  (no previous price)
#    - Last row: target = NaN   (no next day price)
# ─────────────────────────────────────────────

df = df.iloc[1:-1].copy()
df.reset_index(drop=True, inplace=True)

print(f"\nFinal shape after preprocessing: {df.shape}")
print(f"Date range: {df['Date'].min().date()}  →  {df['Date'].max().date()}")

# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────

# os.makedirs("data/processed", exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved  →  {OUTPUT_PATH}")

# ─────────────────────────────────────────────
# PREPROCESSING REPORT
# ─────────────────────────────────────────────

report = {
    "preprocessed_at":  datetime.utcnow().isoformat() + "Z",
    "input_path":       INPUT_PATH,
    "output_path":      OUTPUT_PATH,
    "final_rows":       len(df),
    "final_cols":       len(df.columns),
    "date_start":       str(df["Date"].min().date()),
    "date_end":         str(df["Date"].max().date()),
    "ffill_cap_days":   MAX_FFILL_DAYS,
    "nulls_removed":    int(null_before - null_after),
    "target_columns": {
        "regression":      [f"{s}_target_return"    for s in STOCKS],
        "classification":  [f"{s}_target_direction" for s in STOCKS],
        "ranking":         [f"{s}_target_rank"      for s in STOCKS],
    },
    "lookahead_guard_note": (
        "All target_* columns are next-day values via .shift(-1). "
        "Feature engineering must use only rows t to predict targets at t+1. "
        "Walk-forward CV must respect this boundary strictly."
    ),
}

# os.makedirs("data/metadata", exist_ok=True)
with open(META_PATH, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"Preprocessing report  →  {META_PATH}")
print("\nPreprocessing completed successfully.")

# ─────────────────────────────────────────────
# QUICK SANITY PRINT
# ─────────────────────────────────────────────

print("\nReturn summary (log returns):")
log_ret_cols = [f"{s}_log_return" for s in STOCKS]
print(df[log_ret_cols].describe().round(5).to_string())

print("\nTarget distribution (classification — % positive days):")
for stock in STOCKS:
    pct = df[f"{stock}_target_direction"].mean() * 100
    print(f"  {stock:10s}  →  {pct:.1f}% positive-return days")