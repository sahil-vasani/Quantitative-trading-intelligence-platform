"""
opportunity_ranking.py  —  Stage 15
Quantitative Renewable-Sector Forecasting Pipeline (Trading Layer)

What this does:
  Ranks all 6 stocks daily by risk-adjusted opportunity quality.
  Uses ALL previous stage outputs as inputs.

Ranking components (5 per stock):
  1. IC-weighted return     — predicted return × signal quality
  2. Direction confidence   — |P(UP) - 0.5| × 2
  3. Risk-adjusted return   — predicted return / expected volatility
  4. Regime boost           — regime-conditional score multiplier
  5. Interval sharpness     — 1 / (1 + conformal_interval_width)

Model:
  Small neural net (RankNet/LambdaRank loss) learns optimal
  combination of the 5 components from historical data.
  Walk-forward trained — no lookahead.

Key metrics:
  NDCG        — ranking quality (1.0 = perfect)
  Rank IC     — Spearman(predicted_rank, actual_rank_by_return)
  Transfer Coefficient — how much raw IC survives ranking constraints

Outputs:
  data/rankings/daily_opportunity_ranking.csv
  data/rankings/next_day_ranking.csv
  reports/figures/ranking/*.png
  reports/opportunity_ranking_report.json
"""

import os, json, random, warnings
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import ndcg_score
from scipy.stats import spearmanr, rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 1.  SEED + DEVICE
# ─────────────────────────────────────────────────────────────

GLOBAL_SEED = 42

def seed_everything(seed: int = GLOBAL_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    os.environ["PYTHONHASHSEED"] = str(seed)

seed_everything()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU  : {torch.cuda.get_device_name(0)}")

# ─────────────────────────────────────────────────────────────
# 2.  CONFIG
# ─────────────────────────────────────────────────────────────

STOCKS = ["tata", "ntpc", "nhpc", "sjvn", "jsw", "suzlon"]
STOCK_FULL = {
    "tata":"Tata Power","ntpc":"NTPC","nhpc":"NHPC",
    "sjvn":"SJVN","jsw":"JSW Energy","suzlon":"Suzlon",
}
COLORS = {
    "tata":"#2196F3","ntpc":"#FF9800","nhpc":"#4CAF50",
    "sjvn":"#9C27B0","jsw":"#F44336","suzlon":"#00BCD4",
}

# Paths
ENS_DIR       = "data/ensemble_forecasts"   # Stage 14
REGIME_PATH   = "data/processed/regime_labels.csv"
PREPROCESSED  = "data/processed/preprocessed_data.csv"

RANK_DIR      = "data/rankings"
FIG_DIR       = "reports/figures/ranking"
REPORT_PATH   = "reports/opportunity_ranking_report.json"

Path(RANK_DIR).mkdir(parents=True, exist_ok=True)
Path(FIG_DIR).mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(exist_ok=True)

# Walk-forward config
TRAIN_RATIO   = 0.65
RETRAIN_STEP  = 21
MIN_TRAIN     = 120     # minimum days to train ranker (need pairs)
EMBARGO_DAYS  = 5

# RankNet training
RANK_EPOCHS   = 50
RANK_LR       = 5e-4
RANK_BATCH    = 128     # pairs per batch
RANK_PATIENCE = 15
RANK_HIDDEN   = 16

# Regime multipliers (from Stage 14 regime-conditional analysis)
REGIME_MULT = {
    "Bull":     {"pos": 1.15, "neg": 0.85},
    "Bear":     {"pos": 1.05, "neg": 0.90},
    "High-Vol": {"pos": 0.70, "neg": 0.70},
    "Sideways": {"pos": 1.00, "neg": 1.00},
}

def savefig(name):
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

def hdr(t):
    print(f"\n{'═'*60}\n  {t}\n{'═'*60}")

# ─────────────────────────────────────────────────────────────
# 3.  LOAD ENSEMBLE FORECASTS
#     Reads Stage 14 outputs for all stocks and merges on date.
# ─────────────────────────────────────────────────────────────

def load_all_ensemble(stocks: list[str]) -> pd.DataFrame | None:
    """
    Loads ensemble forecast CSV for each stock.
    Pivots to wide format: each row = one trading day,
    columns = per-stock values.

    Required columns from Stage 14 CSV:
      best_ret, best_prob, conf_lo_90, conf_hi_90,
      actual_ret, actual_dir, regime, q50
    """
    frames = []
    for stock in stocks:
        path = f"{ENS_DIR}/{stock}_ensemble_forecasts.csv"
        if not Path(path).exists():
            print(f"  [WARN] Missing: {path}")
            continue

        # df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
        df = pd.read_csv(path)

        if "Unnamed: 0" in df.columns:
            df.rename(
                columns={"Unnamed: 0": "date"},
                inplace=True
            )

        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df.set_index("date", inplace=True)
        else:
            raise ValueError(
                f"No date column found in {path}. "
                f"Columns = {df.columns.tolist()}"
            )
        # Rename columns with stock prefix
        needed = {
            "best_ret":    f"{stock}_pred_ret",
            "best_prob":   f"{stock}_prob_up",
            "conf_lo_90":  f"{stock}_conf_lo",
            "conf_hi_90":  f"{stock}_conf_hi",
            "actual_ret":  f"{stock}_actual_ret",
            "actual_dir":  f"{stock}_actual_dir",
            "q50":         f"{stock}_q50",
        }
        rename = {k: v for k, v in needed.items() if k in df.columns}
        sub    = df[list(rename.keys())].rename(columns=rename)
        frames.append(sub)

    if len(frames) < 2:
        print("  Fewer than 2 stocks loaded — cannot rank.")
        return None

    merged = frames[0]
    for f in frames[1:]:
        merged = merged.join(f, how="inner")

    # Add sector regime (one column, not per-stock)
    regimes = pd.read_csv(REGIME_PATH, parse_dates=["Date"], index_col="Date")
    merged["sector_regime"] = (
        regimes["sector_regime"].reindex(merged.index).ffill().fillna("Sideways")
    )
    merged["sector_regime_code"] = (
        regimes["sector_regime_code"].reindex(merged.index).ffill().fillna(1).astype(int)
    )

    merged.dropna(how="all", inplace=True)
    return merged


# ─────────────────────────────────────────────────────────────
# 4.  COMPUTE RANKING COMPONENTS
#     5 components per stock per day
# ─────────────────────────────────────────────────────────────

def compute_ranking_components(
    wide_df: pd.DataFrame,
    stocks:  list[str],
    ic_stats: dict,       # stock → ic_tstat from Stage 12/13
) -> pd.DataFrame:
    """
    Builds a DataFrame of shape (T × N_stocks, 5_components + metadata).
    Each row = (date, stock, component values, actual_ret, regime).

    Components:
      ic_weighted_ret   — predicted_return × tanh(ic_tstat / 3)
      dir_confidence    — |P(UP) - 0.5| × 2
      risk_adj_ret      — predicted_return / approx_daily_vol
      regime_score      — regime multiplier applied to pred_ret
      sharpness         — 1 / (1 + interval_width)
    """
    rows = []

    for date, row in wide_df.iterrows():
        regime = str(row.get("sector_regime", "Sideways"))

        for stock in stocks:
            pred_ret   = row.get(f"{stock}_pred_ret",  np.nan)
            prob_up    = row.get(f"{stock}_prob_up",   0.5)
            conf_lo    = row.get(f"{stock}_conf_lo",   np.nan)
            conf_hi    = row.get(f"{stock}_conf_hi",   np.nan)
            actual_ret = row.get(f"{stock}_actual_ret", np.nan)
            actual_dir = row.get(f"{stock}_actual_dir", np.nan)

            if pd.isna(pred_ret):
                continue

            ic_t = ic_stats.get(stock, {}).get("ic_tstat", 0.0)

            # ── Component 1: IC-weighted return ───────────────
            # tanh(ic_t/3) squashes IC t-stat into (-1, +1)
            # t-stat=3 → tanh(1.0) = 0.76  (good signal quality)
            # t-stat=1 → tanh(0.33) = 0.32 (weak signal, discounted)
            ic_w = float(pred_ret * np.tanh(ic_t / 3.0))

            # ── Component 2: Direction confidence ─────────────
            dir_conf = float(abs(float(prob_up) - 0.5) * 2)

            # ── Component 3: Risk-adjusted return ─────────────
            if not (pd.isna(conf_lo) or pd.isna(conf_hi)):
                # Approximate 1-sigma from 90% CI: width / (2×1.645)
                approx_vol = (conf_hi - conf_lo) / (2 * 1.645) + 1e-8
            else:
                approx_vol = abs(pred_ret) * 0.5 + 1e-8
            risk_adj = float(pred_ret / approx_vol)

            # ── Component 4: Regime score ─────────────────────
            mult_key = "pos" if pred_ret >= 0 else "neg"
            mult     = REGIME_MULT.get(regime, {"pos":1.0,"neg":1.0})[mult_key]
            regime_s = float(pred_ret * mult)

            # ── Component 5: Interval sharpness ───────────────
            if not (pd.isna(conf_lo) or pd.isna(conf_hi)):
                width     = abs(conf_hi - conf_lo)
                sharpness = float(1.0 / (1.0 + width))
            else:
                sharpness = 0.5

            rows.append({
                "date":           date,
                "stock":          stock,
                "ic_weighted_ret":ic_w,
                "dir_confidence": dir_conf,
                "risk_adj_ret":   risk_adj,
                "regime_score":   regime_s,
                "sharpness":      sharpness,
                "pred_ret":       float(pred_ret),
                "prob_up":        float(prob_up),
                "actual_ret":     float(actual_ret) if not pd.isna(actual_ret) else np.nan,
                "actual_dir":     int(actual_dir)   if not pd.isna(actual_dir) else np.nan,
                "regime":         regime,
                "conf_lo":        float(conf_lo) if not pd.isna(conf_lo) else np.nan,
                "conf_hi":        float(conf_hi) if not pd.isna(conf_hi) else np.nan,
            })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# 5.  RANKNET — PAIRWISE RANKING NEURAL NETWORK
#
#     Architecture: small FC net, outputs a scalar score per stock.
#     Loss: pairwise cross-entropy on all stock pairs per day.
#       For stock_i with higher actual_return vs stock_j:
#         We want score(i) > score(j).
#         Loss = -log(sigmoid(score_i - score_j))
#
#     Why pairwise and not pointwise?
#     Pointwise (MSE on scores) optimises absolute values.
#     Pairwise (RankNet) optimises ORDER — which is what trading cares about.
#     Whether JSW returns +1% or +0.5% matters less than
#     "did we know JSW would beat NTPC today?"
# ─────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "ic_weighted_ret", "dir_confidence", "risk_adj_ret",
    "regime_score", "sharpness",
]
N_FEATURES = len(FEATURE_COLS)


class RankNet(nn.Module):
    """
    Small FC net: maps 5 ranking components → scalar score.
    Sigmoid output keeps scores in (0, 1) for interpretability.
    """
    def __init__(self, input_dim: int = N_FEATURES,
                 hidden: int = RANK_HIDDEN, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),            # score ∈ (0, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)   # (B,)


# ─────────────────────────────────────────────────────────────
# 6.  PAIRWISE DATASET
#     Builds all (stock_i, stock_j) pairs for days where
#     actual_ret is available.
#     Label = 1 if actual_ret(i) > actual_ret(j), else 0.
# ─────────────────────────────────────────────────────────────

class PairwiseDataset(Dataset):
    """
    Each sample = (features_i, features_j, label).
    label = 1 → stock_i should rank higher than stock_j.
    """

    def __init__(self, comp_df: pd.DataFrame, scaler: StandardScaler | None = None):
        """
        comp_df: output of compute_ranking_components,
                 must have FEATURE_COLS + actual_ret columns.
        """
        clean  = comp_df.dropna(subset=FEATURE_COLS + ["actual_ret"])
        dates  = clean["date"].unique()

        fi_list, fj_list, labels = [], [], []

        for date in dates:
            day  = clean[clean["date"] == date]
            stks = day["stock"].tolist()
            if len(stks) < 2:
                continue

            for si, sj in combinations(range(len(stks)), 2):
                ri = float(day.iloc[si]["actual_ret"])
                rj = float(day.iloc[sj]["actual_ret"])
                if ri == rj:
                    continue   # ties are uninformative

                fi = day.iloc[si][FEATURE_COLS].values.astype(np.float32)
                fj = day.iloc[sj][FEATURE_COLS].values.astype(np.float32)

                fi_list.append(fi)
                fj_list.append(fj)
                labels.append(1.0 if ri > rj else 0.0)

        fi_arr = np.array(fi_list, dtype=np.float32)
        fj_arr = np.array(fj_list, dtype=np.float32)

        if scaler is not None:
            fi_arr = scaler.transform(fi_arr)
            fj_arr = scaler.transform(fj_arr)

        self.fi  = torch.tensor(fi_arr)
        self.fj  = torch.tensor(fj_arr)
        self.lbl = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.lbl)

    def __getitem__(self, idx):
        return self.fi[idx], self.fj[idx], self.lbl[idx]


def pairwise_ranknet_loss(
    score_i: torch.Tensor,   # (B,)
    score_j: torch.Tensor,   # (B,)
    label:   torch.Tensor,   # (B,)  1 = i should rank higher
) -> torch.Tensor:
    """
    RankNet loss:  -[y × log σ(si-sj) + (1-y) × log σ(sj-si)]
    Minimising this pushes score_i > score_j when label=1.
    """
    diff = score_i - score_j
    loss = -( label * torch.log(torch.sigmoid(diff) + 1e-8)
            + (1 - label) * torch.log(1 - torch.sigmoid(diff) + 1e-8) )
    return loss.mean()


# ─────────────────────────────────────────────────────────────
# 7.  TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────

def train_ranknet(
    comp_train: pd.DataFrame,
    comp_val:   pd.DataFrame,
) -> tuple[RankNet, StandardScaler]:
    """
    Trains RankNet on training pairs.
    Returns best model + fitted scaler.
    """
    seed_everything(GLOBAL_SEED)

    # Fit scaler on training features only
    scaler = StandardScaler()
    clean_tr = comp_train.dropna(subset=FEATURE_COLS)
    scaler.fit(clean_tr[FEATURE_COLS].values)

    train_ds = PairwiseDataset(comp_train, scaler=scaler)
    val_ds   = PairwiseDataset(comp_val,   scaler=scaler)

    if len(train_ds) < 10:
        # Not enough pairs — return untrained model
        model = RankNet().to(DEVICE)
        return model, scaler

    train_ldr = DataLoader(
        train_ds, batch_size=RANK_BATCH, shuffle=True, num_workers=0
    )
    val_ldr   = DataLoader(
        val_ds,   batch_size=RANK_BATCH, shuffle=False, num_workers=0
    )

    model     = RankNet().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=RANK_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=RANK_EPOCHS, eta_min=RANK_LR * 0.05
    )
    scaler_amp = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    best_val  = float("inf")
    best_w    = deepcopy(model.state_dict())
    wait      = 0

    for epoch in range(RANK_EPOCHS):
        # ── Train ───────────────────────────────────────────
        model.train()
        for fi, fj, lbl in train_ldr:
            fi  = fi.to(DEVICE)
            fj  = fj.to(DEVICE)
            lbl = lbl.to(DEVICE)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=DEVICE.type,
                                    enabled=(DEVICE.type == "cuda")):
                si  = model(fi)
                sj  = model(fj)
                loss = pairwise_ranknet_loss(si, sj, lbl)

            if DEVICE.type == "cuda":
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler_amp.step(optimizer)
                scaler_amp.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        scheduler.step()

        # ── Validate ─────────────────────────────────────────
        model.eval()
        val_losses = []
        with torch.no_grad():
            for fi, fj, lbl in val_ldr:
                fi  = fi.to(DEVICE)
                fj  = fj.to(DEVICE)
                lbl = lbl.to(DEVICE)
                si  = model(fi)
                sj  = model(fj)
                val_losses.append(pairwise_ranknet_loss(si, sj, lbl).item())

        vl = float(np.mean(val_losses)) if val_losses else float("inf")

        if vl < best_val - 1e-7:
            best_val = vl
            best_w   = deepcopy(model.state_dict())
            wait     = 0
        else:
            wait += 1
            if wait >= RANK_PATIENCE:
                break

    model.load_state_dict(best_w)
    return model, scaler


# ─────────────────────────────────────────────────────────────
# 8.  PREDICT SCORES  (inference on a set of stock features)
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_scores(
    model:  RankNet,
    scaler: StandardScaler,
    comp:   pd.DataFrame,     # component rows for one day (6 stocks)
) -> pd.Series:
    """
    Returns a Series of ranking scores indexed by stock name.
    Higher score = better opportunity.
    """
    model.eval()
    clean = comp.dropna(subset=FEATURE_COLS)
    if clean.empty:
        return pd.Series(dtype=float)

    X = scaler.transform(clean[FEATURE_COLS].values.astype(np.float32))
    X_t = torch.tensor(X).to(DEVICE)

    with torch.amp.autocast(device_type=DEVICE.type,
                            enabled=(DEVICE.type == "cuda")):
        scores = model(X_t).cpu().numpy()

    return pd.Series(scores, index=clean["stock"].values)


# ─────────────────────────────────────────────────────────────
# 9.  RANKING METRICS
# ─────────────────────────────────────────────────────────────

def rank_ic(predicted_scores, actual_returns):
    
    if len(predicted_scores) < 2:
        return 0.0

    ic, _ = spearmanr(predicted_scores, actual_returns)

    if np.isnan(ic):
        return 0.0

    return float(ic)


def ndcg_at_k(
    predicted_scores: np.ndarray,
    actual_returns:   np.ndarray,
    k: int = 3,
) -> float:
    """
    NDCG@k: rewards correct placement of top-k stocks.
    Gains = actual returns (shifted to be non-negative).
    """
    if len(predicted_scores) < 2:
        return 0.0
    gains = actual_returns - actual_returns.min() + 1e-8
    try:
        return float(ndcg_score(
            gains.reshape(1, -1),
            predicted_scores.reshape(1, -1),
            k=k
        ))
    except Exception:
        return 0.0


def transfer_coefficient(
    final_scores:     np.ndarray,
    ic_raw_forecasts: np.ndarray,  # unconstrained: just predicted return × IC
) -> float:
    """
    TC = Spearman(final_rank, unconstrained_IC_rank).
    Measures how much raw IC signal survives the ranking adjustments.
    """
    if len(final_scores) < 2:
        return 1.0
    tc, _ = spearmanr(final_scores, ic_raw_forecasts)
    return float(tc)


# ─────────────────────────────────────────────────────────────
# 10.  WALK-FORWARD RANKING LOOP
# ─────────────────────────────────────────────────────────────

hdr("LOADING DATA")

wide_df = load_all_ensemble(STOCKS)
if wide_df is None:
    raise SystemExit("No ensemble data found. Run Stage 14 first.")

print(f"  Loaded: {len(wide_df)} rows | "
      f"{wide_df.index[0].date()} → {wide_df.index[-1].date()}")

# Load IC statistics from previous stages (best available)
# Try Stage 13 DL report first, fall back to Stage 12 ML
ic_stats: dict = {}
for report_path in [
    "reports/dl_forecasting_report.json",
    "reports/ml_forecasting_report.json",
]:
    if Path(report_path).exists():
        with open(report_path) as f:
            prev_report = json.load(f)
        for stock in STOCKS:
            if stock in prev_report.get("stocks", {}):
                stock_data = prev_report["stocks"][stock]
                # Grab best model metrics
                all_m = stock_data.get("all_model_metrics", {})
                best_m_name = stock_data.get("best_model", "")
                m = all_m.get(best_m_name, {})
                if not m and "metrics" in stock_data:
                    m = stock_data["metrics"]
                if m:
                    ic_stats[stock] = {
                        "ic_tstat": m.get("ic_tstat", 1.0),
                        "ic":       m.get("ic", 0.0),
                        "auc":      m.get("auc", 0.5),
                    }
        if ic_stats:
            print(f"  IC stats loaded from: {report_path}")
            break

# Fill missing ic_stats with neutral defaults
for stock in STOCKS:
    if stock not in ic_stats:
        ic_stats[stock] = {"ic_tstat": 1.0, "ic": 0.0, "auc": 0.5}

# Build component matrix
hdr("COMPUTING RANKING COMPONENTS")
comp_df = compute_ranking_components(wide_df, STOCKS, ic_stats)

print(f"  Component rows: {len(comp_df)} "
      f"({len(comp_df['date'].unique())} days × ~{len(STOCKS)} stocks)")

# Walk-forward split
dates    = sorted(comp_df["date"].unique())
n_dates  = len(dates)
n_train0 = max(MIN_TRAIN, int(n_dates * TRAIN_RATIO))

hdr("WALK-FORWARD RANKING")

# Storage for daily ranking results
daily_ranking_rows = []
wf_rank_ic     = []
wf_ndcg        = []
wf_tc          = []
wf_dates_eval  = []

current_model  = None
current_scaler = None
last_retrain   = -RETRAIN_STEP   # force first retrain

for t_idx in range(n_train0, n_dates):
    date = dates[t_idx]

    # ── Retrain if needed ──────────────────────────────────────
    if t_idx - last_retrain >= RETRAIN_STEP:
        train_end = max(0, t_idx - EMBARGO_DAYS)
        val_start = int(train_end * 0.85)

        train_dates = dates[:val_start]
        val_dates   = dates[val_start:train_end]

        comp_tr = comp_df[comp_df["date"].isin(train_dates)]
        comp_vl = comp_df[comp_df["date"].isin(val_dates)]

        if len(comp_tr["date"].unique()) >= MIN_TRAIN // 2:
            seed_everything(GLOBAL_SEED + t_idx)
            current_model, current_scaler = train_ranknet(comp_tr, comp_vl)
            last_retrain = t_idx

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    if current_model is None:
        continue

    # ── Predict scores for today ───────────────────────────────
    today_comp = comp_df[comp_df["date"] == date].copy()
    if today_comp.empty:
        continue

    scores = predict_scores(current_model, current_scaler, today_comp)
    if scores.empty:
        continue

    # Merge scores into today_comp
    today_comp = today_comp[today_comp["stock"].isin(scores.index)].copy()
    today_comp["ranking_score"] = today_comp["stock"].map(scores)

    # Sort by ranking score descending
    today_comp = today_comp.sort_values("ranking_score", ascending=False)
    today_comp["rank"] = range(1, len(today_comp) + 1)

    # ── Compute daily metrics (if actual returns available) ────
    has_actual = today_comp["actual_ret"].notna().all()
    if has_actual:
        act_r  = today_comp["actual_ret"].values
        pred_s = today_comp["ranking_score"].values
        ric    = rank_ic(pred_s, act_r)
        ndcg_v = ndcg_at_k(pred_s, act_r, k=3)

        # Transfer coefficient: compare final score vs raw IC-weighted return
        raw_ic_signal = today_comp["ic_weighted_ret"].values
        tc_v = transfer_coefficient(pred_s, raw_ic_signal)

        wf_rank_ic.append(ric)
        wf_ndcg.append(ndcg_v)
        wf_tc.append(tc_v)
        wf_dates_eval.append(date)

    # ── Store daily ranking ────────────────────────────────────
    for _, row in today_comp.iterrows():
        daily_ranking_rows.append({
            "date":          date,
            "stock":         row["stock"],
            "stock_name":    STOCK_FULL.get(row["stock"], row["stock"]),
            "rank":          int(row["rank"]),
            "ranking_score": round(float(row["ranking_score"]), 5),
            "pred_ret_pct":  round(float(row["pred_ret"]) * 100, 4),
            "prob_up":       round(float(row["prob_up"]), 4),
            "direction":     "UP" if row["pred_ret"] >= 0 else "DOWN",
            "ic_weighted":   round(float(row["ic_weighted_ret"]), 6),
            "dir_conf":      round(float(row["dir_confidence"]), 4),
            "risk_adj":      round(float(row["risk_adj_ret"]), 4),
            "regime_score":  round(float(row["regime_score"]), 6),
            "sharpness":     round(float(row["sharpness"]), 4),
            "regime":        row["regime"],
            "actual_ret_pct": round(float(row["actual_ret"]) * 100, 4)
                              if not pd.isna(row["actual_ret"]) else None,
        })

print(f"\n  Walk-forward complete.")
print(f"  Days evaluated : {len(wf_dates_eval)}")
if wf_rank_ic:
    print(f"  Mean Rank IC   : {np.mean(wf_rank_ic):.4f}")
    print(f"  Mean NDCG@3    : {np.mean(wf_ndcg):.4f}")
    print(f"  Mean TC        : {np.mean(wf_tc):.4f}")

# ─────────────────────────────────────────────────────────────
# 11.  SAVE DAILY RANKING CSV
# ─────────────────────────────────────────────────────────────

daily_df = pd.DataFrame(daily_ranking_rows)
daily_df.to_csv(f"{RANK_DIR}/daily_opportunity_ranking.csv", index=False)
print(f"\n  Daily ranking → {RANK_DIR}/daily_opportunity_ranking.csv")

# ─────────────────────────────────────────────────────────────
# 12.  NEXT-DAY RANKING  (latest prediction)
# ─────────────────────────────────────────────────────────────

hdr("NEXT-DAY OPPORTUNITY RANKING")

# Use last available date's components
last_date  = comp_df["date"].max()
last_comp  = comp_df[comp_df["date"] == last_date].copy()

if current_model is not None and not last_comp.empty:
    scores    = predict_scores(current_model, current_scaler, last_comp)
    last_comp = last_comp[last_comp["stock"].isin(scores.index)].copy()
    last_comp["ranking_score"] = last_comp["stock"].map(scores)
    last_comp = last_comp.sort_values("ranking_score", ascending=False)
    last_comp["rank"] = range(1, len(last_comp) + 1)

    # Load conformal intervals for width calculation
    conf_width = {}
    for stock in STOCKS:
        lo = float(last_comp[last_comp["stock"]==stock]["conf_lo"].values[0]) \
             if stock in last_comp["stock"].values else np.nan
        hi = float(last_comp[last_comp["stock"]==stock]["conf_hi"].values[0]) \
             if stock in last_comp["stock"].values else np.nan
        conf_width[stock] = abs(hi - lo) if not (np.isnan(lo) or np.isnan(hi)) else np.nan

    next_day_rows = []
    for _, row in last_comp.iterrows():
        stock = row["stock"]
        cw    = conf_width.get(stock, np.nan)
        conf  = round(float(row["ranking_score"]) * row["sharpness"], 4)

        next_day_rows.append({
            "rank":          int(row["rank"]),
            "stock":         stock,
            "stock_name":    STOCK_FULL.get(stock, stock),
            "pred_ret_pct":  round(float(row["pred_ret"]) * 100, 4),
            "prob_up":       round(float(row["prob_up"]), 4),
            "direction":     "UP" if row["pred_ret"] >= 0 else "DOWN",
            "ranking_score": round(float(row["ranking_score"]), 5),
            "confidence":    conf,
            "regime":        row["regime"],
            "conf_lo_pct":   round(float(row["conf_lo"])*100, 4)
                             if not pd.isna(row.get("conf_lo", np.nan)) else None,
            "conf_hi_pct":   round(float(row["conf_hi"])*100, 4)
                             if not pd.isna(row.get("conf_hi", np.nan)) else None,
        })

    nd_df = pd.DataFrame(next_day_rows)
    nd_df.to_csv(f"{RANK_DIR}/next_day_ranking.csv", index=False)

    print(f"\n  {'Rk':>3}  {'Stock':12s}  {'Ret%':>8s}  "
          f"{'P(UP)':>6s}  {'Dir':>5s}  {'Score':>7s}  "
          f"{'Conf':>6s}  {'Regime':>10s}")
    for _, row in nd_df.iterrows():
        print(f"  {row['rank']:>3}  {row['stock_name']:12s}  "
              f"{row['pred_ret_pct']:>+8.4f}  {row['prob_up']:>6.4f}  "
              f"{row['direction']:>5s}  {row['ranking_score']:>7.5f}  "
              f"{row['confidence']:>6.4f}  {row['regime']:>10s}")

# ─────────────────────────────────────────────────────────────
# 13.  FIGURES
# ─────────────────────────────────────────────────────────────

# ── Fig 1: Walk-forward Rank IC and NDCG over time ────────────
if wf_dates_eval:
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    fig.suptitle("Walk-Forward Ranking Quality",
                 fontsize=13, fontweight="bold")

    ax1 = axes[0]
    ax1.plot(wf_dates_eval, wf_rank_ic, color="#2196F3", lw=1.0, alpha=0.6)
    ax1.plot(wf_dates_eval,
             pd.Series(wf_rank_ic).rolling(21).mean().values,
             color="#1565C0", lw=2.0, label="21-day rolling mean")
    ax1.axhline(0, color="black", lw=0.8, linestyle="--")
    ax1.set_ylabel("Rank IC")
    ax1.set_title("Rank IC (Spearman correlation of ranking vs actual returns)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.plot(wf_dates_eval, wf_ndcg, color="#4CAF50", lw=1.0, alpha=0.6)
    ax2.plot(wf_dates_eval,
             pd.Series(wf_ndcg).rolling(21).mean().values,
             color="#2E7D32", lw=2.0, label="21-day rolling mean")
    ax2.axhline(0.5, color="red", lw=0.8, linestyle="--", label="Baseline (0.5)")
    ax2.set_ylabel("NDCG@3")
    ax2.set_title("NDCG@3 (ranking quality for top 3 stocks)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    savefig("03_ndcg_walkforward")
    print("\n  Saved: 03_ndcg_walkforward.png")

# ── Fig 2: Rank IC by regime ──────────────────────────────────
if wf_dates_eval and len(daily_df) > 0:
    regime_ic = {}
    for regime in ["Bull", "Bear", "High-Vol", "Sideways"]:
        # Join wf metrics with regime labels
        wf_m_df = pd.DataFrame({
            "date":    wf_dates_eval,
            "rank_ic": wf_rank_ic,
        })
        regime_col = wide_df["sector_regime"].reindex(
            pd.DatetimeIndex(wf_dates_eval)
        ).ffill()
        mask = regime_col == regime
        subset_ic = np.array(wf_rank_ic)[mask.values] if mask.sum() > 0 else []
        regime_ic[regime] = {
            "mean_ic": round(float(np.mean(subset_ic)), 4) if len(subset_ic) else 0,
            "n":       int(len(subset_ic)),
        }

    fig, ax = plt.subplots(figsize=(10, 5))
    regimes_plot = list(regime_ic.keys())
    mean_ics     = [regime_ic[r]["mean_ic"] for r in regimes_plot]
    ns           = [regime_ic[r]["n"] for r in regimes_plot]
    rcolors = {"Bull":"#4CAF50","Bear":"#F44336",
                "High-Vol":"#FF9800","Sideways":"#2196F3"}
    bars = ax.bar(regimes_plot, mean_ics,
                  color=[rcolors[r] for r in regimes_plot], alpha=0.8)
    ax.axhline(0, color="black", lw=0.8, linestyle="--")
    ax.set_title("Rank IC by Market Regime\n"
                 "(positive = ranking skill present in that regime)",
                 fontweight="bold")
    ax.set_ylabel("Mean Rank IC")
    ax.grid(axis="y", alpha=0.3)
    for bar, r, n in zip(bars, regimes_plot, ns):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.002,
                f"n={n}", ha="center", fontsize=9)
    plt.tight_layout()
    savefig("02_rank_ic_by_regime")
    print("  Saved: 02_rank_ic_by_regime.png")

# ── Fig 3: Next-day ranking bar chart ────────────────────────
if current_model is not None and "nd_df" in dir() and not nd_df.empty:
    fig, ax = plt.subplots(figsize=(12, 6))
    bar_colors = [
        "#4CAF50" if v > 0 else "#F44336"
        for v in nd_df["pred_ret_pct"]
    ]
    bars = ax.bar(nd_df["stock_name"], nd_df["ranking_score"],
                  color=bar_colors, alpha=0.85)
    ax.set_title(
        f"Next-Day Opportunity Ranking — {last_date.date()}\n"
        "Score = composite IC-weighted + regime-adjusted signal quality",
        fontweight="bold"
    )
    ax.set_ylabel("Ranking Score (0–1)")
    ax.grid(axis="y", alpha=0.3)
    for bar, row in zip(bars, nd_df.itertuples()):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"Rank {row.rank}\n{row.pred_ret_pct:+.3f}%\n{row.regime}",
                ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    savefig("04_next_day_ranking")
    print("  Saved: 04_next_day_ranking.png")

# ── Fig 4: Component contribution heatmap (last 60 days) ─────
if len(daily_df) > 0:
    last_60 = daily_df.tail(60 * len(STOCKS))
    pivot_ic  = last_60.pivot(
        index="date", columns="stock", values="ic_weighted"
    )
    if not pivot_ic.empty:
        fig, ax = plt.subplots(figsize=(14, 5))
        sns.heatmap(
            pivot_ic.tail(30).T, ax=ax,
            cmap="RdYlGn", center=0,
            linewidths=0.3, annot=False,
            cbar_kws={"label": "IC-weighted return"},
            yticklabels=[STOCK_FULL.get(s, s) for s in pivot_ic.columns],
        )
        ax.set_title(
            "IC-Weighted Return Component — Last 30 Days\n"
            "Green = positive signal | Red = negative signal",
            fontweight="bold"
        )
        ax.set_xlabel("Date")
        plt.tight_layout()
        savefig("06_component_heatmap")
        print("  Saved: 06_component_heatmap.png")

# ─────────────────────────────────────────────────────────────
# 14.  SAVE REPORT
# ─────────────────────────────────────────────────────────────

report = {
    "generated_at":      datetime.utcnow().isoformat() + "Z",
    "device":            str(DEVICE),
    "seed":              GLOBAL_SEED,
    "n_days_evaluated":  len(wf_dates_eval),
    "mean_rank_ic":      round(float(np.mean(wf_rank_ic)),  4) if wf_rank_ic else None,
    "mean_ndcg_3":       round(float(np.mean(wf_ndcg)),     4) if wf_ndcg    else None,
    "mean_tc":           round(float(np.mean(wf_tc)),       4) if wf_tc      else None,
    "regime_rank_ic":    regime_ic if "regime_ic" in dir() else {},
    "ic_stats_used":     ic_stats,
    "next_day_ranking":  nd_df.to_dict(orient="records")
                         if "nd_df" in dir() and not nd_df.empty else [],
}

with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*60}")
print(f"  Report         → {REPORT_PATH}")
print(f"  Daily ranking  → {RANK_DIR}/daily_opportunity_ranking.csv")
print(f"  Next-day       → {RANK_DIR}/next_day_ranking.csv")
print(f"  Figures        → {FIG_DIR}/")
print(f"{'═'*60}")
print("\nOpportunity Ranking (Stage 15) completed successfully.")