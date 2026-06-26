"""
ensemble_forecasting_part1.py  —  Stage 14  (Part 1 of 2)
Quantitative Renewable-Sector Forecasting Pipeline

What this stage does:
  Combines ALL previous stage forecasts into one superior ensemble.
  Three ensemble strategies (all three run, best selected per stock):
    1. Simple Average    — equal-weight baseline
    2. Stacking          — meta-model (Ridge) learns optimal weights
                          from walk-forward CV on previous forecasts
    3. Regime-Conditional — different weights per market regime
                          (Bull/Bear/High-Vol/Sideways)

Part 1 covers:
  - Device + seed setup
  - Forecast loader  (reads all Stage 11/12/13 outputs)
  - Forecast alignment  (common dates across all models)
  - Simple Average ensemble
  - Stacking ensemble  (Ridge meta-learner, walk-forward)
  - Regime-conditional ensemble
  - PyTorch quantile regression model  (for Part 2 uncertainty)
  - Conformal prediction calibration sets  (for Part 2 coverage)
"""

import os, json, random, warnings
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error,
    roc_auc_score, accuracy_score, r2_score,
)
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 1.  REPRODUCIBILITY + DEVICE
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
    print(f"  VRAM : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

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

# Input forecast directories
STAT_FORE_DIR = "data/forecasts"           # Stage 11: ARIMA-GARCH, VAR
ML_FORE_DIR   = "data/ml_forecasts"        # Stage 12: XGBoost, LightGBM, RF
DL_FORE_DIR   = "data/dl_forecasts"        # Stage 13: LSTM, GRU, TFT
REGIME_PATH   = "data/processed/regime_labels.csv"
PREPROCESSED  = "data/processed/preprocessed_data.csv"

# Output
ENS_DIR     = "data/ensemble_forecasts"
FIG_DIR     = "reports/figures/ensemble"
REPORT_PATH = "reports/ensemble_report.json"

Path(ENS_DIR).mkdir(parents=True, exist_ok=True)
Path(FIG_DIR).mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(exist_ok=True)

# Walk-forward stacking config
STACK_TRAIN_RATIO = 0.60   # first 60% of aligned forecasts = stacking train
EMBARGO_DAYS      = 5      # purge buffer

# Quantile regression
QUANTILES   = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
QR_EPOCHS   = 100
QR_LR       = 1e-3
QR_HIDDEN   = 64
QR_BATCH    = 64

# Conformal
CONFORMAL_ALPHA = 0.10    # target coverage = 1 - alpha = 90%

# ─────────────────────────────────────────────────────────────
# 3.  METRICS (consistent with all previous stages)
# ─────────────────────────────────────────────────────────────

def compute_metrics(act_ret, pred_ret, act_dir, pred_prob, label=""):
    """RMSE / MAE / R² / DA / IC / IC-tstat / AUC."""
    rmse = float(np.sqrt(mean_squared_error(act_ret, pred_ret)))
    mae  = float(mean_absolute_error(act_ret, pred_ret))
    r2   = float(r2_score(act_ret, pred_ret))
    da   = float(np.mean(np.sign(act_ret) == np.sign(pred_ret)))
    ic, ic_p = spearmanr(pred_ret, act_ret)
    ic, ic_p = float(ic), float(ic_p)
    n = len(act_ret)
    ic_t = ic * np.sqrt(n) / np.sqrt(max(1 - ic**2, 1e-9))
    pred_cls = (np.array(pred_prob) >= 0.5).astype(int)
    acc = float(accuracy_score(act_dir, pred_cls))
    try:
        auc = float(roc_auc_score(act_dir, pred_prob))
    except Exception:
        auc = 0.5
    signal = np.where(pred_ret > 0, 1, -1)

    strategy_ret = signal * act_ret

    if np.std(strategy_ret) > 1e-8:
        sharpe = (
            np.sqrt(252)
            * np.mean(strategy_ret)
            / np.std(strategy_ret)
        )
    else:
        sharpe = 0.0
    # m["sharpe"] = round(sharpe, 4)
    m = {"rmse":round(rmse,6),"mae":round(mae,6),"r2":round(r2,4),
         "da":round(da,4),"ic":round(ic,4),"ic_pval":round(ic_p,4),
         "ic_tstat":round(ic_t,3),"accuracy":round(acc,4),"auc":round(auc,4)}
    m["sharpe"] = round(sharpe, 4)
    if label:
        print(f"  {label:22s}  RMSE={rmse:.5f}  R²={r2:+.3f}  "
              f"DA={da*100:.1f}%  IC={ic:.4f}(t={ic_t:.2f})  AUC={auc:.3f}")
    return m

def savefig(name):
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

def hdr(t):
    print(f"\n{'═'*62}\n  {t}\n{'═'*62}")

# ─────────────────────────────────────────────────────────────
# 4.  FORECAST LOADER
#     Reads CSVs from all previous stages and aligns on date
# ─────────────────────────────────────────────────────────────

def load_forecasts(stock: str) -> pd.DataFrame | None:
    """
    Loads all available per-stock forecast CSVs.
    Returns a DataFrame indexed by date with columns:
      stat_ret, stat_prob      — Stage 11 ARIMA-GARCH
      ml_ret,   ml_prob        — Stage 12 best ML model
      dl_ret,   dl_prob        — Stage 13 best DL model
      actual_ret, actual_dir   — ground truth
      regime                   — sector regime label

    Returns None if fewer than 2 model sources available.
    """
    dfs = []
 
    # Stage 11: statistical forecast
    stat_path = f"{STAT_FORE_DIR}/{stock}_arima_garch_forecasts.csv"

    if Path(stat_path).exists():

        s = pd.read_csv(
            stat_path,
            parse_dates=["date"],
            index_col="date"
        )

        if "predicted_prob_up" not in s.columns:

            direction = (
                s["predicted_direction"]
                .astype(str)
                .str.upper()
            )

            conf = s["confidence"].fillna(0.5)

            s["predicted_prob_up"] = np.where(
                direction == "UP",
                0.5 + 0.5 * conf,
                0.5 - 0.5 * conf
            )

        s = s[
            [
                "actual_return",
                "predicted_return",
                "predicted_prob_up"
            ]
        ].copy()

        s.columns = [
            "actual_ret",
            "stat_ret",
            "stat_prob"
        ]

        dfs.append(s)

    # Stage 12: ML forecast
    ml_path = f"{ML_FORE_DIR}/{stock}_ml_forecasts.csv"
    if Path(ml_path).exists():
        m = pd.read_csv(ml_path, parse_dates=["date"], index_col="date")
        # print("\nML columns:")
        # print(m.columns.tolist())
        m = m[["predicted_return","predicted_prob_up"]].copy()
        m.columns = ["ml_ret","ml_prob"]
        dfs.append(m)

    # Stage 13: DL forecast
    dl_path = f"{DL_FORE_DIR}/{stock}_dl_forecasts.csv"
    if Path(dl_path).exists():
        d = pd.read_csv(dl_path)

        # DL forecast files saved index as Unnamed: 0
        if "Unnamed: 0" in d.columns:

            d.rename(
                columns={"Unnamed: 0": "date"},
                inplace=True
            )

            d["date"] = pd.to_datetime(d["date"])

            d.set_index("date", inplace=True)

        # print("\nDL columns:")
        # print(d.columns.tolist())

        d = d[["pred_ret", "prob_up"]].copy()

        d.columns = [
            "dl_ret",
            "dl_prob"
        ]

        dfs.append(d)
        d.columns = ["dl_ret","dl_prob"]
        dfs.append(d)

    if len(dfs) < 2:
        print(f"  [{stock}] < 2 model sources — skipping.")
        return None

    # Merge on common dates (inner join)
    merged = dfs[0]

    for i, df in enumerate(dfs[1:], start=1):

        # overlap = merged.columns.intersection(df.columns)

        # if len(overlap) > 0:
        #     print(
        #         f"\nOverlapping columns in DF {i}:"
        #     )
        #     print(list(overlap))

        merged = merged.join(
            df,
            how="inner",
            rsuffix=f"_{i}"
        )

    # Add actual direction
    if "actual_ret" in merged.columns:
        merged["actual_dir"] = (merged["actual_ret"] > 0).astype(int)

    # Add regime labels
    regimes = pd.read_csv(REGIME_PATH, parse_dates=["Date"], index_col="Date")
    merged["regime"] = (
        regimes["sector_regime"]
        .reindex(merged.index)
        .ffill()
        .fillna("Sideways")
    )
    merged["regime_code"] = (
        regimes["sector_regime_code"]
        .reindex(merged.index)
        .ffill()
        .fillna(1)
        .astype(int)
    )

    merged.dropna(subset=["actual_ret"], inplace=True)
    return merged


# ─────────────────────────────────────────────────────────────
# 5.  IDENTIFY AVAILABLE MODEL COLUMNS
# ─────────────────────────────────────────────────────────────

def get_model_cols(df: pd.DataFrame):
    """
    Returns lists of return-prediction and prob-prediction columns
    that are present in the DataFrame.
    """
    ret_candidates  = ["stat_ret","ml_ret","dl_ret"]
    prob_candidates = ["stat_prob","ml_prob","dl_prob"]
    ret_cols  = [c for c in ret_candidates  if c in df.columns]
    prob_cols = [c for c in prob_candidates if c in df.columns]
    return ret_cols, prob_cols


# ─────────────────────────────────────────────────────────────
# 6.  ENSEMBLE STRATEGY 1 — SIMPLE AVERAGE
#
#     The dumbest ensemble — equally weight all models.
#     Surprisingly hard to beat because errors cancel out.
#     This is our baseline. Every other method must beat this.
# ─────────────────────────────────────────────────────────────

def simple_average_ensemble(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns DataFrame with:
      ens_ret_simple  — mean of all return forecasts
      ens_prob_simple — mean of all probability forecasts
    """
    ret_cols, prob_cols = get_model_cols(df)

    out = df[["actual_ret","actual_dir","regime"]].copy()
    out["ens_ret_simple"]  = df[ret_cols].mean(axis=1)
    out["ens_prob_simple"] = df[prob_cols].mean(axis=1).clip(0.01, 0.99)
    return out


# ─────────────────────────────────────────────────────────────
# 7.  ENSEMBLE STRATEGY 2 — STACKING (RIDGE META-LEARNER)
#
#     Walk-forward version:
#       Train a Ridge regression meta-model on the first
#       STACK_TRAIN_RATIO of the aligned forecast history.
#       For each subsequent day, the meta-model predicts
#       the optimal weighted combination.
#
#     Why Ridge (not neural net)?
#       - Only 3 input features (stat/ml/dl forecasts)
#       - Ridge is robust with few features
#       - No overfitting risk
#       - Interpretable: each coefficient = model's weight
#
#     Separate Ridge for regression (return) and
#     classification (direction probability).
# ─────────────────────────────────────────────────────────────

def stacking_ensemble(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fits Ridge meta-learner on first STACK_TRAIN_RATIO of data.
    Predicts on remainder (no lookahead).
    Returns DataFrame with ens_ret_stack, ens_prob_stack.
    """
    ret_cols, prob_cols = get_model_cols(df)

    n       = len(df)
    n_train = max(30, int(n * STACK_TRAIN_RATIO))

    # ── Regression stacking ────────────────────────────────────
    X_ret   = df[ret_cols].values            # (T, n_models)
    y_ret   = df["actual_ret"].values

    X_tr_r, y_tr_r = X_ret[:n_train], y_ret[:n_train]
    X_te_r         = X_ret[n_train:]

    # RidgeCV: automatically selects best alpha
    ridge_ret = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=5)
    ridge_ret.fit(X_tr_r, y_tr_r)
    pred_stack_ret = np.concatenate([
        ridge_ret.predict(X_tr_r),   # in-sample (for completeness)
        ridge_ret.predict(X_te_r),
    ])

    # ── Classification stacking ────────────────────────────────
    X_prob  = df[prob_cols].values
    y_dir   = df["actual_dir"].values

    X_tr_p = X_prob[:n_train]
    X_te_p = X_prob[n_train:]
    y_tr_p = y_dir[:n_train].astype(float)

    ridge_prob = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0], cv=5)
    ridge_prob.fit(X_tr_p, y_tr_p)
    pred_stack_prob = np.clip(
        np.concatenate([
            ridge_prob.predict(X_tr_p),
            ridge_prob.predict(X_te_p),
        ]),
        0.01, 0.99
    )

    out = df[["actual_ret","actual_dir","regime"]].copy()
    out["ens_ret_stack"]  = pred_stack_ret
    out["ens_prob_stack"] = pred_stack_prob

    # Store weights for reporting
    weights = {
        "return_weights": {
            col: round(float(w), 4)
            for col, w in zip(ret_cols, ridge_ret.coef_)
        },
        "prob_weights": {
            col: round(float(w), 4)
            for col, w in zip(prob_cols, ridge_prob.coef_)
        },
        "ridge_ret_alpha":  float(ridge_ret.alpha_),
        "ridge_prob_alpha": float(ridge_prob.alpha_),
    }
    return out, weights


# ─────────────────────────────────────────────────────────────
# 8.  ENSEMBLE STRATEGY 3 — REGIME-CONDITIONAL
#
#     Insight from Stage 10 (Ernie Chan book):
#     "Most strategies work better in some regimes than others."
#
#     For each regime, learn separate Ridge weights.
#     At test time, use the weights for today's detected regime.
#
#     Bull regime     → trend-following models may lead
#     Bear regime     → mean-reversion models may lead
#     High-Vol regime → DL models (capture nonlinear vol patterns)
#     Sideways regime → Statistical models (mean + vol stable)
#
#     This requires enough in-regime training samples.
#     Minimum 20 samples per regime; fall back to global otherwise.
# ─────────────────────────────────────────────────────────────

REGIME_LIST    = ["Bull", "Bear", "High-Vol", "Sideways"]
MIN_REGIME_OBS = 20   # minimum samples to fit regime-specific Ridge

def regime_conditional_ensemble(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Fits one Ridge per regime on training split.
    At test time, routes each prediction to the correct regime model.
    Returns DataFrame with ens_ret_regime, ens_prob_regime.
    """
    ret_cols, prob_cols = get_model_cols(df)
    n       = len(df)
    n_train = max(30, int(n * STACK_TRAIN_RATIO))

    train_df = df.iloc[:n_train]
    test_df  = df.iloc[n_train:]

    # ── Fit one Ridge per regime ───────────────────────────────
    regime_models_ret  = {}
    regime_models_prob = {}
    regime_weights     = {}

    for regime in REGIME_LIST:
        mask = train_df["regime"] == regime
        n_in = mask.sum()

        if n_in < MIN_REGIME_OBS:
            # Fall back: global model will be used
            regime_weights[regime] = {
                "status": f"fallback (only {n_in} samples)"
            }
            continue

        X_r = train_df.loc[mask, ret_cols].values
        y_r = train_df.loc[mask, "actual_ret"].values
        X_p = train_df.loc[mask, prob_cols].values
        y_p = train_df.loc[mask, "actual_dir"].values.astype(float)

        m_ret  = RidgeCV(alphas=[0.01,0.1,1.0,10.0], cv=min(5, n_in//4+1))
        m_prob = RidgeCV(alphas=[0.01,0.1,1.0,10.0], cv=min(5, n_in//4+1))
        m_ret.fit(X_r, y_r)
        m_prob.fit(X_p, y_p)

        regime_models_ret[regime]  = m_ret
        regime_models_prob[regime] = m_prob
        regime_weights[regime] = {
            "n_samples": int(n_in),
            "ret_weights":  {c: round(float(w), 4)
                             for c, w in zip(ret_cols,  m_ret.coef_)},
            "prob_weights": {c: round(float(w), 4)
                             for c, w in zip(prob_cols, m_prob.coef_)},
        }

    # Global fallback model (trained on all training data)
    global_ret  = RidgeCV(alphas=[0.01,0.1,1.0,10.0], cv=5)
    global_prob = RidgeCV(alphas=[0.01,0.1,1.0,10.0], cv=5)
    global_ret.fit( train_df[ret_cols].values,
                    train_df["actual_ret"].values)
    global_prob.fit(train_df[prob_cols].values,
                    train_df["actual_dir"].values.astype(float))

    # ── Predict on full dataset ────────────────────────────────
    pred_ret_all  = np.zeros(n)
    pred_prob_all = np.zeros(n)

    for i, (date, row) in enumerate(df.iterrows()):
        regime  = row["regime"]
        X_r_row = row[ret_cols].values.reshape(1, -1)
        X_p_row = row[prob_cols].values.reshape(1, -1)

        if regime in regime_models_ret:
            pred_ret_all[i]  = regime_models_ret[regime].predict(X_r_row)[0]
            pred_prob_all[i] = regime_models_prob[regime].predict(X_p_row)[0]
        else:
            pred_ret_all[i]  = global_ret.predict(X_r_row)[0]
            pred_prob_all[i] = global_prob.predict(X_p_row)[0]

    out = df[["actual_ret","actual_dir","regime"]].copy()
    out["ens_ret_regime"]  = pred_ret_all
    out["ens_prob_regime"] = np.clip(pred_prob_all, 0.01, 0.99)

    return out, regime_weights


# ─────────────────────────────────────────────────────────────
# 9.  BEST ENSEMBLE SELECTOR
#
#     Evaluates all 3 ensemble strategies on out-of-sample
#     portion (test split = rows after STACK_TRAIN_RATIO).
#     Selects best by composite IC + AUC score.
# ─────────────────────────────────────────────────────────────

def select_best_ensemble(
    simple_df:  pd.DataFrame,
    stack_df:   pd.DataFrame,
    regime_df:  pd.DataFrame,
    stock:      str,
) -> tuple[str, pd.Series, pd.Series]:
    """
    Evaluates each strategy on out-of-sample rows.
    Returns (best_strategy_name, best_ret_series, best_prob_series).
    """
    n       = len(simple_df)
    n_train = int(n * STACK_TRAIN_RATIO)
    oos     = slice(n_train, n)

    act_r = simple_df["actual_ret"].iloc[oos].values
    act_d = simple_df["actual_dir"].iloc[oos].values

    candidates = {
        "simple":  (simple_df["ens_ret_simple"].iloc[oos].values,
                    simple_df["ens_prob_simple"].iloc[oos].values),
        "stacking":(stack_df["ens_ret_stack"].iloc[oos].values,
                    stack_df["ens_prob_stack"].iloc[oos].values),
        "regime":  (regime_df["ens_ret_regime"].iloc[oos].values,
                    regime_df["ens_prob_regime"].iloc[oos].values),
    }

    best_score = -np.inf
    best_name  = "simple"

    print(f"\n  Ensemble comparison (OOS):")
    for name, (pr, pp) in candidates.items():
        m  = compute_metrics(act_r, pr, act_d, pp, label=name)
        # score = 0.5 * max(m["ic"], 0) + 0.5 * m["auc"]
        score = (
            0.7 * max(m["ic"], 0)
            + 0.3 * m["auc"]
        )
        if score > best_score:
            best_score = score
            best_name  = name

    print(f"  → Best ensemble: {best_name.upper()}")

    # Return full series (not just OOS) for downstream use
    ret_map  = {
        "simple":   simple_df["ens_ret_simple"],
        "stacking": stack_df["ens_ret_stack"],
        "regime":   regime_df["ens_ret_regime"],
    }
    prob_map = {
        "simple":   simple_df["ens_prob_simple"],
        "stacking": stack_df["ens_prob_stack"],
        "regime":   regime_df["ens_prob_regime"],
    }
    return best_name, ret_map[best_name], prob_map[best_name]


# ─────────────────────────────────────────────────────────────
# 10.  QUANTILE REGRESSION NEURAL NET  (PyTorch)
#      For probabilistic uncertainty intervals
#
#      Why a neural net vs linear quantile regression?
#      - Can capture nonlinear heteroskedasticity
#        (uncertainty depends on regime AND volatility level)
#      - Small network (2 hidden layers) avoids overfit
#      - Pinball loss is the proper quantile loss
#
#      Architecture:
#        Input: all model forecasts + regime code + realized vol
#        → FC(64) → GELU → Dropout → FC(64) → GELU → FC(n_quantiles)
#        Each output neuron = one quantile prediction
#
#      Pinball loss:
#        L(q, y, ŷ) = q × max(y − ŷ, 0) + (1−q) × max(ŷ − y, 0)
#        Asymmetric: over-predicting a high quantile is cheap,
#        under-predicting it is expensive.
# ─────────────────────────────────────────────────────────────

class QuantileNet(nn.Module):
    """
    Multi-quantile regression network.
    Predicts ALL quantiles simultaneously in one forward pass.
    Monotonicity constraint: sort outputs to prevent crossing.
    """

    def __init__(self, input_dim: int, n_quantiles: int,
                 hidden: int = QR_HIDDEN, dropout: float = 0.2):
        super().__init__()
        self.n_q = n_quantiles
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x)                      # (B, n_q)
        # Enforce monotonicity: Q1 ≤ Q2 ≤ ... ≤ Qn
        # Sort along quantile dimension
        sorted_q, _ = torch.sort(raw, dim=1)
        return sorted_q                        # (B, n_q)


class PinballLoss(nn.Module):
    """
    Pinball (quantile) loss for all quantiles simultaneously.
    L = mean over quantiles and samples of pinball(q, y, ŷ_q).
    """

    def __init__(self, quantiles: list[float]):
        super().__init__()
        self.register_buffer(
            "q",
            torch.tensor(quantiles, dtype=torch.float32)
        )

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # preds  : (B, n_q)
        # targets: (B,) → expand to (B, 1)
        y = targets.unsqueeze(1).expand_as(preds)
        e = y - preds                          # residuals
        # Pinball: q × max(e, 0) + (1-q) × max(-e, 0)
        loss = torch.max(
            self.q * e,
            (self.q - 1) * e
        )
        return loss.mean()


def build_qr_features(
    df:          pd.DataFrame,
    ensemble_ret: pd.Series,
    ensemble_prob: pd.Series,
) -> np.ndarray:
    """
    Feature matrix for quantile regression:
      - All individual model return forecasts
      - All individual model probabilities
      - Best ensemble return + probability
      - Regime code (0-3)
      - Rolling 10-day realised volatility of actual returns
      - Absolute ensemble return (proxy for uncertainty magnitude)
    """
    ret_cols, prob_cols = get_model_cols(df)

    feats = pd.DataFrame(index=df.index)
    for c in ret_cols + prob_cols:
        feats[c] = df[c]
    feats["ens_ret"]  = ensemble_ret
    feats["ens_prob"] = ensemble_prob
    feats["regime_code"] = df["regime_code"]

    # Realised vol: rolling 10-day std of actual returns
    feats["real_vol_10"] = (
        df["actual_ret"]
        .rolling(10, min_periods=3)
        .std()
        .fillna(df["actual_ret"].std())
    )
    feats["abs_ens_ret"] = ensemble_ret.abs()

    return feats.ffill().fillna(0).values.astype(np.float32)


def train_quantile_net(
    X_train:  np.ndarray,
    y_train:  np.ndarray,
    X_val:    np.ndarray,
    y_val:    np.ndarray,
    quantiles: list[float],
) -> QuantileNet:
    """
    Trains QuantileNet with early stopping.
    Returns best model weights.
    """
    seed_everything(GLOBAL_SEED)

    input_dim = X_train.shape[1]
    model     = QuantileNet(input_dim, len(quantiles)).to(DEVICE)
    criterion = PinballLoss(quantiles).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=QR_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=QR_EPOCHS, eta_min=QR_LR * 0.05
    )

    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.float32)
    X_vl = torch.tensor(X_val,   dtype=torch.float32).to(DEVICE)
    y_vl = torch.tensor(y_val,   dtype=torch.float32).to(DEVICE)

    ds_train   = TensorDataset(X_tr, y_tr)
    loader     = DataLoader(ds_train, batch_size=QR_BATCH,
                            shuffle=True, num_workers=0)

    best_val   = float("inf")
    best_w     = deepcopy(model.state_dict())
    patience   = 15
    wait       = 0

    for epoch in range(QR_EPOCHS):
        model.train()
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=DEVICE.type,
                                    enabled=(DEVICE.type == "cuda")):
                preds = model(xb)
                loss  = criterion(preds, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_preds = model(X_vl)
            v_loss  = criterion(v_preds, y_vl).item()

        if v_loss < best_val - 1e-7:
            best_val = v_loss
            best_w   = deepcopy(model.state_dict())
            wait     = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_w)
    return model


@torch.no_grad()
def predict_quantiles(
    model:    QuantileNet,
    X:        np.ndarray,
    quantiles: list[float],
) -> pd.DataFrame:
    """
    Returns DataFrame with one column per quantile.
    Column names: q05, q10, q25, q50, q75, q90, q95.
    """
    model.eval()
    X_t   = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    preds = model(X_t).cpu().numpy()   # (T, n_q)
    cols  = [f"q{int(q*100):02d}" for q in quantiles]
    return pd.DataFrame(preds, columns=cols)


# ─────────────────────────────────────────────────────────────
# 11.  CONFORMAL PREDICTION CALIBRATION
#
#      Conformal prediction gives GUARANTEED coverage:
#      "90% of future true returns will fall inside the interval"
#      WITHOUT any distributional assumption.
#
#      How it works (split conformal):
#        1. Split data into calibration set + test set
#        2. Compute nonconformity scores on calibration:
#           score_i = |actual_i - predicted_i|
#        3. Find quantile q̂ = (1 - alpha) level of scores
#        4. Test interval = [predicted ± q̂]
#
#      Why this beats GARCH intervals:
#        GARCH assumes Gaussian residuals (wrong for stocks).
#        Conformal makes NO distributional assumption.
#        Coverage guarantee holds for any distribution.
# ─────────────────────────────────────────────────────────────

def calibrate_conformal(
    calib_actual:    np.ndarray,
    calib_predicted: np.ndarray,
    alpha:           float = CONFORMAL_ALPHA,
) -> float:
    """
    Computes conformal quantile from calibration set.
    Returns: q̂  (the half-width of the prediction interval).
    """
    scores = np.abs(calib_actual - calib_predicted)
    n      = len(scores)
    # Exact finite-sample quantile:  ceil((n+1)(1-alpha)) / n
    level  = np.ceil((n + 1) * (1 - alpha)) / n
    level  = min(level, 1.0)
    q_hat  = float(np.quantile(scores, level))
    return q_hat


def apply_conformal(
    predicted:   np.ndarray,
    q_hat:       float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Applies conformal interval: [pred - q̂, pred + q̂].
    Returns (lower, upper) arrays.
    """
    return predicted - q_hat, predicted + q_hat


# ─────────────────────────────────────────────────────────────
# 12.  MAIN ENSEMBLE LOOP (run per stock, store results)
# ─────────────────────────────────────────────────────────────

hdr("STAGE 14 — ENSEMBLE & PROBABILISTIC FORECASTING")

report = {
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "device": str(DEVICE),
    "stocks": {},
}

# Storage for Part 2
ensemble_store = {}   # stock → dict with all ensemble results

for stock in STOCKS:

    print(f"\n{'─'*62}")
    print(f"  {STOCK_FULL[stock].upper()}")
    print(f"{'─'*62}")

    # Load and align all forecasts
    df = load_forecasts(stock)
    if df is None or len(df) < 60:
        print(f"  Skipping — insufficient aligned data.")
        continue

    ret_cols, prob_cols = get_model_cols(df)
    print(f"  Models available: {ret_cols}  |  rows: {len(df)}")

    # ── Strategy 1: Simple average ─────────────────────────────
    simple_df = simple_average_ensemble(df)

    # ── Strategy 2: Stacking ───────────────────────────────────
    stack_df, stack_weights = stacking_ensemble(df)

    # ── Strategy 3: Regime-conditional ────────────────────────
    regime_df, regime_weights = regime_conditional_ensemble(df)

    # ── Select best strategy ───────────────────────────────────
    best_name, best_ret, best_prob = select_best_ensemble(
        simple_df, stack_df, regime_df, stock
    )

    # Build master ensemble DataFrame
    master = df[["actual_ret","actual_dir","regime","regime_code"]].copy()
    master["ens_ret_simple"]  = simple_df["ens_ret_simple"]
    master["ens_prob_simple"] = simple_df["ens_prob_simple"]
    master["ens_ret_stack"]   = stack_df["ens_ret_stack"]
    master["ens_prob_stack"]  = stack_df["ens_prob_stack"]
    master["ens_ret_regime"]  = regime_df["ens_ret_regime"]
    master["ens_prob_regime"] = regime_df["ens_prob_regime"]
    master["best_ret"]        = best_ret
    master["best_prob"]       = best_prob
    master["best_strategy"]   = best_name

    # ── Quantile regression features ──────────────────────────
    qr_X = build_qr_features(df, best_ret, best_prob)

    n_total  = len(master)
    n_train  = int(n_total * STACK_TRAIN_RATIO)
    n_calib  = int((n_total - n_train) * 0.5)   # half of OOS = calibration

    X_qr_tr = qr_X[:n_train]
    y_qr_tr = master["actual_ret"].values[:n_train].astype(np.float32)
    # Use first half of OOS as validation for early stopping
    X_qr_vl = qr_X[n_train:n_train + n_calib]
    y_qr_vl = master["actual_ret"].values[n_train:n_train + n_calib].astype(np.float32)

    print(f"  Training QuantileNet ...")
    qr_model = train_quantile_net(
        X_qr_tr, y_qr_tr, X_qr_vl, y_qr_vl, QUANTILES
    )

    # Predict quantiles on full dataset
    q_preds_df = predict_quantiles(qr_model, qr_X, QUANTILES)
    q_preds_df.index = master.index
    for col in q_preds_df.columns:
        master[col] = q_preds_df[col].values

    # ── Conformal calibration ──────────────────────────────────
    # Calibration set = second half of OOS
    calib_start = n_train + n_calib
    calib_act   = master["actual_ret"].values[n_train:calib_start]
    calib_pred  = best_ret.values[n_train:calib_start]

    if len(calib_act) >= 10:
        q_hat = calibrate_conformal(calib_act, calib_pred, CONFORMAL_ALPHA)
    else:
        # Fallback: use std of training residuals
        train_resid = (
            master["actual_ret"].values[:n_train]
            - best_ret.values[:n_train]
        )
        q_hat = float(np.std(train_resid) * 1.645)   # 90th percentile normal

    conf_lo, conf_hi = apply_conformal(best_ret.values, q_hat)
    master["conf_lo_90"] = conf_lo
    master["conf_hi_90"] = conf_hi
    master["conf_q_hat"] = q_hat   # scalar, same for all rows

    # ── Store for Part 2 ──────────────────────────────────────
    ensemble_store[stock] = {
        "master":         master,
        "best_name":      best_name,
        "stack_weights":  stack_weights,
        "regime_weights": regime_weights,
        "q_hat":          q_hat,
        "n_train":        n_train,
        "n_calib":        n_calib,
    }

    # ── Save master CSV ────────────────────────────────────────
    master.to_csv(f"{ENS_DIR}/{stock}_ensemble_forecasts.csv")

    # ── Quick eval print ───────────────────────────────────────
    oos = master.iloc[n_train + n_calib:]
    if len(oos) >= 10:
        hdr_s = f"  {STOCK_FULL[stock]} OOS Metrics:"
        print(hdr_s)
        for strat, rc, pc in [
            ("simple",   "ens_ret_simple",  "ens_prob_simple"),
            ("stacking", "ens_ret_stack",   "ens_prob_stack"),
            ("regime",   "ens_ret_regime",  "ens_prob_regime"),
        ]:
            if rc in oos.columns:
                compute_metrics(
                    oos["actual_ret"].values,
                    oos[rc].values,
                    oos["actual_dir"].values,
                    oos[pc].values,
                    label=strat,
                )

    report["stocks"][stock] = {
        "best_strategy":   best_name,
        "n_models_used":   len(ret_cols),
        "n_train":         n_train,
        "n_calib":         n_calib,
        "conformal_q_hat": round(q_hat, 6),
        "stack_weights":   stack_weights,
        "regime_weights":  regime_weights,
    }

    print(f"  Conformal q̂ = {q_hat:.5f}  "
          f"(90% CI half-width ≈ {q_hat*100:.3f}%)")

print(f"\nPart 1 complete.  {len(ensemble_store)} stocks processed.")
print("ensemble_store is ready for Part 2.")