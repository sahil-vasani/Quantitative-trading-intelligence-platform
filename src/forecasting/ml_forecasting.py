"""
ml_forecasting.py  —  Stage 12
Quantitative Renewable-Sector Forecasting Pipeline

Models: XGBoost | LightGBM | Random Forest
Tasks:  Regression (return) | Classification (direction)
Method: Purged Walk-Forward Validation (no lookahead)
SHAP:   Global | Local | Rolling stability | Regime-conditional
Output: Best model per stock → combined next-day ranking

Inputs (all from previous stages):
  data/processed/features_data.csv
  data/processed/regime_labels.csv
  data/processed/idiosyncratic_returns.csv
  data/processed/selected_features.json      ← from Stage 7 (feature_relationship_analysis.py)
  data/forecasts/combined_forecast_ranking.csv  (Stage 11 forecasts)

NOTE ON FEATURE SELECTION:
  Feature selection (Variance → Correlation → MI → SHAP pipeline) is now
  owned entirely by Stage 7 (feature_relationship_analysis.py), which writes
  data/processed/selected_features.json.  This stage simply loads that file
  and uses the pre-selected feature list for each stock.  Running Stage 7
  before this stage is therefore required.
"""

import os, json, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import shap
import optuna
from optuna.samplers import TPESampler

from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, accuracy_score,
                              f1_score, mean_squared_error, mean_absolute_error)
from scipy.stats import spearmanr

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

STOCKS = ["tata", "ntpc", "nhpc", "sjvn", "jsw", "suzlon"]
STOCK_FULL = {
    "tata":"Tata Power","ntpc":"NTPC","nhpc":"NHPC",
    "sjvn":"SJVN","jsw":"JSW Energy","suzlon":"Suzlon"
}
COLORS = {
    "tata":"#2196F3","ntpc":"#FF9800","nhpc":"#4CAF50",
    "sjvn":"#9C27B0","jsw":"#F44336","suzlon":"#00BCD4"
}

FEATURES_PATH       = "data/processed/features_data.csv"
REGIME_PATH         = "data/processed/regime_labels.csv"
IDIO_PATH           = "data/processed/idiosyncratic_returns.csv"
STAT_FORE_PATH      = "data/forecasts/combined_forecast_ranking.csv"
SELECTED_FEATS_PATH = "data/processed/selected_features.json"   # ← written by Stage 7

ML_FORECAST_DIR = "data/ml_forecasts"
FIG_DIR         = "reports/figures/ml_forecasting"
REPORT_PATH     = "reports/ml_forecasting_report.json"

os.makedirs(ML_FORECAST_DIR, exist_ok=True)
os.makedirs(FIG_DIR,         exist_ok=True)
os.makedirs("reports",       exist_ok=True)

# Walk-forward config  (TRAIN_RATIO must match Stage 7)
TRAIN_RATIO   = 0.70
RETRAIN_STEP  = 21       # retrain monthly
MIN_TRAIN     = 300      # minimum training rows
EMBARGO_DAYS  = 5        # purge buffer days between train and test

# Bayesian optimisation trials
N_OPTUNA_TRIALS = 40

# SHAP stability rolling windows
N_SHAP_WINDOWS  = 15

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

print("Loading data ...")

feat_df = pd.read_csv(FEATURES_PATH, parse_dates=["Date"], index_col="Date")
regimes = pd.read_csv(REGIME_PATH,   parse_dates=["Date"], index_col="Date")
idio    = pd.read_csv(IDIO_PATH,     parse_dates=["Date"], index_col="Date")

# ── Load pre-selected features from Stage 7 ───────────────────
if not os.path.exists(SELECTED_FEATS_PATH):
    raise FileNotFoundError(
        f"Selected features file not found: {SELECTED_FEATS_PATH}\n"
        f"Please run Stage 7 (feature_relationship_analysis.py) first."
    )

with open(SELECTED_FEATS_PATH) as f:
    selected_feature_dict = json.load(f)

print(f"  Loaded pre-selected features from {SELECTED_FEATS_PATH}")
for stock, feats in selected_feature_dict.items():
    print(f"    {STOCK_FULL.get(stock, stock):12s} → {len(feats)} features")

# Load Stage 11 statistical forecasts (used as ML feature)
try:
    stat_fore = pd.read_csv(STAT_FORE_PATH)
    stat_fore_dict = {
        row["stock"]: row["ensemble_predicted_return_pct"] / 100
        for _, row in stat_fore.iterrows()
    }
except Exception:
    stat_fore_dict = {}
    print("  [WARN] Stage 11 forecasts not found. Skipping as feature.")

print(f"  Features shape: {feat_df.shape}")
print(f"  Date range: {feat_df.index[0].date()} → {feat_df.index[-1].date()}")

report = {
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "stocks": {},
    "best_models": {},
}

def savefig(name):
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

def hdr(t):
    print(f"\n{'═'*60}\n  {t}\n{'═'*60}")

# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────

def da(actual, predicted):
    """Directional accuracy: % times sign(predicted) = sign(actual)."""
    return float(np.mean(np.sign(actual) == np.sign(predicted)))

def ic(actual, predicted):
    """Information coefficient: Spearman rank correlation."""
    r, p = spearmanr(predicted, actual)
    return float(r), float(p)

def eval_regression(actual, predicted, label=""):
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mae  = float(mean_absolute_error(actual, predicted))
    DA   = da(actual, predicted)
    IC, ic_p = ic(actual, predicted)
    if label:
        print(f"    {label:12s} RMSE={rmse:.5f}  MAE={mae:.5f}  "
              f"DA={DA*100:.1f}%  IC={IC:.4f}(p={ic_p:.3f})")
    return {"rmse": rmse, "mae": mae, "da": DA, "ic": IC, "ic_pval": ic_p}

def eval_classification(actual, prob_pred, label=""):
    pred_class = (prob_pred >= 0.5).astype(int)
    acc   = float(accuracy_score(actual, pred_class))
    f1    = float(f1_score(actual, pred_class, zero_division=0))
    try:
        auc = float(roc_auc_score(actual, prob_pred))
    except Exception:
        auc = 0.5
    if label:
        print(f"    {label:12s} Acc={acc*100:.1f}%  F1={f1:.3f}  AUC={auc:.3f}")
    return {"accuracy": acc, "f1": f1, "auc": auc}

# ─────────────────────────────────────────────
# BUILD FEATURE MATRIX FOR ONE STOCK
# ─────────────────────────────────────────────

def build_feature_matrix(stock: str) -> pd.DataFrame:
    """
    Assembles the full feature matrix for one stock:
      Group 1: Technical features from feature_engineering.py
      Group 2: Regime label + agreement from Stage 10
      Group 3: Idiosyncratic return lags from Stage 9 PCA
      Group 4: ARIMA/VAR forecast from Stage 11
      Group 5: Cross-sectional features
    Returns a DataFrame with targets included (target columns named *_target_*).
    """
    stock_cols = [c for c in feat_df.columns if c.startswith(f"{stock}_")]
    df = feat_df[stock_cols].copy()

    # ── Group 2: Regime features ─────────────────────────
    reg_aligned = regimes.reindex(df.index).ffill()
    df["regime_code"]      = reg_aligned["sector_regime_code"].fillna(1)
    df["regime_agreement"] = reg_aligned["agreement"].fillna(0.5)

    # ── Group 3: Idiosyncratic return lags ───────────────
    if stock in idio.columns:
        idio_s = idio[stock].reindex(df.index).ffill()
        df["idio_return_lag1"] = idio_s.shift(1)
        df["idio_return_lag2"] = idio_s.shift(2)

    # ── Group 4: Statistical forecast as feature ─────────
    stat_fc = stat_fore_dict.get(stock, 0.0)
    df["stat_arima_forecast"] = stat_fc

    # ── Group 5: Cross-sectional features ────────────────
    if "sector_mean_return" in feat_df.columns:
        df["sector_mean_return"] = feat_df["sector_mean_return"].reindex(df.index)

    return df

# ─────────────────────────────────────────────
# PURGED WALK-FORWARD SPLIT GENERATOR
# ─────────────────────────────────────────────

def purged_wf_splits(n: int, n_train0: int,
                     step: int, embargo: int):
    """
    Yields (train_idx, test_idx) tuples for walk-forward CV.
    Purging: last `embargo` rows of train are removed to prevent
    feature-window overlap with the test period.
    """
    t = n_train0
    while t < n:
        test_end   = min(t + step, n)
        train_end  = t - embargo
        train_idx  = np.arange(0, max(0, train_end))
        test_idx   = np.arange(t, test_end)
        if len(train_idx) >= MIN_TRAIN and len(test_idx) > 0:
            yield train_idx, test_idx
        t = test_end

# ─────────────────────────────────────────────
# BAYESIAN HYPERPARAMETER TUNING
# ─────────────────────────────────────────────

def tune_xgb_regressor(X_tr, y_tr, X_val, y_val):

    def objective(trial):
        params = {
            "n_estimators":    trial.suggest_int("n_estimators", 100, 400),
            "max_depth":       trial.suggest_int("max_depth", 3, 7),
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample":       trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
            "reg_lambda":      trial.suggest_float("reg_lambda", 0.5, 10.0),
            "random_state": 42, "verbosity": 0,
        }
        model = XGBRegressor(**params)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        pred = model.predict(X_val)
        return float(np.sqrt(mean_squared_error(y_val, pred)))

    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=42))
    study.optimize(objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    return study.best_params


def tune_lgb_regressor(X_tr, y_tr, X_val, y_val):

    def objective(trial):
        params = {
            "n_estimators":    trial.suggest_int("n_estimators", 100, 400),
            "max_depth":       trial.suggest_int("max_depth", 3, 7),
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves":      trial.suggest_int("num_leaves", 15, 63),
            "subsample":       trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
            "random_state": 42, "verbosity": -1,
        }
        m = LGBMRegressor(**params)
        m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[])
        pred = m.predict(X_val)
        return float(np.sqrt(mean_squared_error(y_val, pred)))

    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=42))
    study.optimize(objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    return study.best_params


# ══════════════════════════════════════════════════════════════
#  MAIN LOOP — PER STOCK
# ══════════════════════════════════════════════════════════════

hdr("ML FORECASTING — PER STOCK")

all_ml_forecasts   = {}
model_compare_rows = []

for stock in STOCKS:
    print(f"\n{'─'*60}")
    print(f"  STOCK: {STOCK_FULL[stock].upper()}")
    print(f"{'─'*60}")

    # ── Load pre-selected features for this stock ──────────────
    if stock not in selected_feature_dict:
        print(f"  [SKIP] No pre-selected features found for {stock}. "
              f"Re-run Stage 7.")
        continue

    selected_feats = selected_feature_dict[stock]
    print(f"  Using {len(selected_feats)} pre-selected features from Stage 7.")

    # ── Build full feature matrix ──────────────────────────────
    full_df = build_feature_matrix(stock)

    target_ret_col = f"{stock}_target_return"
    target_dir_col = f"{stock}_target_direction"

    # All feature columns available in the matrix (excluding targets/raw OHLCV)
    all_feat_cols = [
        c for c in full_df.columns
        if "_target_" not in c
        and not any(c.endswith(f"_{x}")
                    for x in ["open","high","low","close","volume"])
    ]

    # Intersect pre-selected features with what actually exists in this matrix.
    # Some selected features may include cross-stock or regime columns added
    # during build_feature_matrix; keep only those present.
    selected_feats = [f for f in selected_feats if f in full_df.columns]

    if not selected_feats:
        print(f"  [SKIP] No selected features overlap with built matrix.")
        continue

    # Drop rows with NaN in selected features or targets
    keep_cols = selected_feats + [target_ret_col, target_dir_col]
    clean     = full_df[keep_cols].copy()
    clean.replace([np.inf, -np.inf], np.nan, inplace=True)
    clean.dropna(inplace=True)

    if len(clean) < MIN_TRAIN + 50:
        print(f"  Insufficient data ({len(clean)} rows). Skipping.")
        continue

    X_sel   = clean[selected_feats].values
    y_ret   = clean[target_ret_col].values
    y_dir   = clean[target_dir_col].values
    dates   = clean.index
    n       = len(clean)
    n_train0 = max(MIN_TRAIN, int(n * TRAIN_RATIO))

    # Validation split for hyperparameter tuning
    val_cut  = int(n_train0 * 0.85)
    X_tr_t   = X_sel[:val_cut]
    X_val_t  = X_sel[val_cut:n_train0]
    y_tr_t   = y_ret[:val_cut]
    y_val_t  = y_ret[val_cut:n_train0]

    print(f"  Tuning XGBoost ({N_OPTUNA_TRIALS} trials) ...")
    xgb_params = tune_xgb_regressor(X_tr_t, y_tr_t, X_val_t, y_val_t)

    print(f"  Tuning LightGBM ({N_OPTUNA_TRIALS} trials) ...")
    lgb_params = tune_lgb_regressor(X_tr_t, y_tr_t, X_val_t, y_val_t)

    # RF uses default but sensible params (less overfit prone)
    rf_params = {
        "n_estimators": 200, "max_depth": 6,
        "min_samples_leaf": 5, "random_state": 42, "n_jobs": -1
    }

    # ── Walk-Forward Forecasting ───────────────────────────────
    print(f"  Walk-forward forecasting ...")

    preds = {m: [] for m in ["xgb","lgb","rf"]}
    probs = {m: [] for m in ["xgb","lgb","rf"]}
    act_ret_list = []
    act_dir_list = []
    wf_dates     = []

    models_reg  = {}
    models_cls  = {}
    last_fit_t  = -999

    splits = list(purged_wf_splits(n, n_train0, RETRAIN_STEP, EMBARGO_DAYS))

    for train_idx, test_idx in splits:

        t = test_idx[0]

        if t - last_fit_t >= RETRAIN_STEP:
            Xt = X_sel[train_idx]
            yr = y_ret[train_idx]
            yd = y_dir[train_idx].astype(int)

            # Regression models
            models_reg["xgb"] = XGBRegressor(**xgb_params,
                random_state=42, verbosity=0)
            models_reg["xgb"].fit(Xt, yr)

            models_reg["lgb"] = LGBMRegressor(**lgb_params,
                random_state=42, verbosity=-1)
            models_reg["lgb"].fit(Xt, yr)

            models_reg["rf"]  = RandomForestRegressor(**rf_params)
            models_reg["rf"].fit(Xt, yr)

            # Classification models
            xgb_cls_p = {k: v for k, v in xgb_params.items()}
            models_cls["xgb"] = XGBClassifier(**xgb_cls_p,
                eval_metric="logloss", use_label_encoder=False,
                random_state=42, verbosity=0)
            models_cls["xgb"].fit(Xt, yd)

            lgb_cls_p = {k: v for k, v in lgb_params.items()}
            models_cls["lgb"] = LGBMClassifier(**lgb_cls_p,
                random_state=42, verbosity=-1)
            models_cls["lgb"].fit(Xt, yd)

            models_cls["rf"]  = RandomForestClassifier(**rf_params)
            models_cls["rf"].fit(Xt, yd)

            last_fit_t = t

        X_test = X_sel[test_idx]
        for m_name in ["xgb","lgb","rf"]:
            if np.isinf(X_test).any():
                rows, cols = np.where(np.isinf(X_test))
                print("\n===== INF DETECTED =====")
                for r, c in zip(rows[:20], cols[:20]):
                    print(
                        f"row={r}, col={c}, "
                        f"feature={selected_feats[c]}, "
                        f"value={X_test[r,c]}"
                    )
                raise ValueError("Infinity detected in X_test")
            preds[m_name].extend(models_reg[m_name].predict(X_test).tolist())
            probs[m_name].extend(
                models_cls[m_name].predict_proba(X_test)[:, 1].tolist()
            )

        act_ret_list.extend(y_ret[test_idx].tolist())
        act_dir_list.extend(y_dir[test_idx].astype(int).tolist())
        wf_dates.extend(dates[test_idx].tolist())

    if not act_ret_list:
        print(f"  No walk-forward predictions produced. Skipping.")
        continue

    act_r = np.array(act_ret_list)
    act_d = np.array(act_dir_list)

    # ── Evaluate all 3 models ─────────────────────────────────
    print(f"  Evaluation:")
    model_metrics = {}
    for m_name in ["xgb","lgb","rf"]:
        p_r = np.array(preds[m_name])
        p_p = np.array(probs[m_name])
        reg_m = eval_regression(act_r, p_r, label=m_name)
        cls_m = eval_classification(act_d, p_p, label=m_name)
        model_metrics[m_name] = {**reg_m, **cls_m}

    # ── Pick best model per stock (by IC + AUC combined score) ─
    def composite_score(m_name):
        mm = model_metrics[m_name]
        return 0.5 * max(mm["ic"], 0) + 0.5 * mm["auc"]

    best_model_name = max(["xgb","lgb","rf"], key=composite_score)
    best_preds_ret  = np.array(preds[best_model_name])
    best_preds_prob = np.array(probs[best_model_name])

    print(f"  Best model: {best_model_name.upper()} "
          f"(IC={model_metrics[best_model_name]['ic']:.4f}, "
          f"AUC={model_metrics[best_model_name]['auc']:.3f})")

    report["stocks"][stock] = {
        "best_model":        best_model_name,
        "selected_features": selected_feats,
        "n_features":        len(selected_feats),
        "n_test":            len(act_r),
        "metrics":           model_metrics,
    }
    report["best_models"][stock] = best_model_name

    model_compare_rows.append({
        "stock":    stock,
        "xgb_ic":  model_metrics["xgb"]["ic"],
        "lgb_ic":  model_metrics["lgb"]["ic"],
        "rf_ic":   model_metrics["rf"]["ic"],
        "xgb_auc": model_metrics["xgb"]["auc"],
        "lgb_auc": model_metrics["lgb"]["auc"],
        "rf_auc":  model_metrics["rf"]["auc"],
        "best":    best_model_name,
    })

    # ── Save per-stock forecast CSV ───────────────────────────
    fc_df = pd.DataFrame({
        "date":               wf_dates,
        "actual_return":      act_r,
        "predicted_return":   best_preds_ret,
        "predicted_prob_up":  best_preds_prob,
        "predicted_direction":["UP" if p >= 0.5 else "DOWN"
                               for p in best_preds_prob],
        "actual_direction":   ["UP" if v == 1 else "DOWN" for v in act_d],
        "correct":            [(p >= 0.5) == (v == 1)
                               for p, v in zip(best_preds_prob, act_d)],
    }).set_index("date")

    fc_df.to_csv(f"{ML_FORECAST_DIR}/{stock}_ml_forecasts.csv")
    all_ml_forecasts[stock] = fc_df

    # ─────────────────────────────────────────────────────────
    # WALK-FORWARD CHART
    # ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(16, 9))
    fig.suptitle(
        f"ML Walk-Forward Results — {STOCK_FULL[stock]} "
        f"[Best: {best_model_name.upper()}]",
        fontsize=12, fontweight="bold"
    )

    ax = axes[0]
    ax.plot(fc_df.index, fc_df["actual_return"] * 100,
            color="black", lw=0.8, alpha=0.7, label="Actual")
    ax.plot(fc_df.index, fc_df["predicted_return"] * 100,
            color=COLORS[stock], lw=1.2, alpha=0.85, label="Predicted")
    ax.axhline(0, color="gray", lw=0.6, linestyle="--")
    ax.set_ylabel("Log Return (%)")
    ax.set_title(
        f"Predicted vs Actual Return | "
        f"DA={model_metrics[best_model_name]['da']*100:.1f}%  "
        f"IC={model_metrics[best_model_name]['ic']:.4f}"
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.plot(fc_df.index, fc_df["predicted_prob_up"],
             color=COLORS[stock], lw=1.0, alpha=0.7)
    ax2.axhline(0.5, color="black", lw=1.0, linestyle="--", label="0.5 threshold")
    correct_up = fc_df[(fc_df["correct"]) & (fc_df["actual_direction"] == "UP")]
    correct_dn = fc_df[(fc_df["correct"]) & (fc_df["actual_direction"] == "DOWN")]
    wrong      = fc_df[~fc_df["correct"]]
    ax2.scatter(correct_up.index, correct_up["predicted_prob_up"],
                color="green", s=8, alpha=0.5, label="Correct ↑")
    ax2.scatter(correct_dn.index, correct_dn["predicted_prob_up"],
                color="blue",  s=8, alpha=0.5, label="Correct ↓")
    ax2.scatter(wrong.index, wrong["predicted_prob_up"],
                color="red",   s=8, alpha=0.3, label="Wrong")
    ax2.set_ylabel("P(UP)")
    ax2.set_title(f"Direction Probability | AUC={model_metrics[best_model_name]['auc']:.3f}")
    ax2.legend(fontsize=8, ncol=4)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    savefig(f"01_walkforward_{stock}")

    # ─────────────────────────────────────────────────────────
    # SHAP — FULL DEPTH
    # ─────────────────────────────────────────────────────────
    print(f"  Computing SHAP values ...")

    X_full_train = X_sel[:n_train0]
    y_full_train = y_ret[:n_train0]

    if best_model_name == "xgb":
        shap_model = XGBRegressor(**xgb_params, random_state=42, verbosity=0)
    elif best_model_name == "lgb":
        shap_model = LGBMRegressor(**lgb_params, random_state=42, verbosity=-1)
    else:
        shap_model = RandomForestRegressor(**rf_params)

    shap_model.fit(X_full_train, y_full_train)

    X_test_shap     = X_sel[n_train0:]
    feat_names_short = [f.replace(f"{stock}_", "") for f in selected_feats]

    explainer   = shap.TreeExplainer(shap_model)
    shap_values = explainer(
        pd.DataFrame(X_test_shap, columns=feat_names_short)
    )

    # ── SHAP Level 1: Global importance ──────────────────────
    fig, ax = plt.subplots(figsize=(10, max(5, len(selected_feats) * 0.35)))
    shap.plots.bar(shap_values, max_display=20, show=False, ax=ax)
    ax.set_title(
        f"SHAP Global Feature Importance — {STOCK_FULL[stock]}\n"
        f"(mean |SHAP value| = average impact on prediction)",
        fontweight="bold"
    )
    plt.tight_layout()
    savefig(f"02_shap_global_{stock}")

    # ── SHAP Level 2: Local explanation (latest prediction) ──
    fig, ax = plt.subplots(figsize=(10, 5))
    shap.plots.waterfall(shap_values[-1], max_display=15, show=False)
    plt.title(
        f"SHAP Local Explanation — {STOCK_FULL[stock]}\n"
        f"Most recent prediction breakdown",
        fontweight="bold"
    )
    plt.tight_layout()
    savefig(f"03_shap_local_{stock}")

    # ── SHAP Level 3: Feature stability across rolling windows ─
    n_test   = len(X_test_shap)
    win_size = max(30, n_test // N_SHAP_WINDOWS)
    stability_records = []

    for w in range(N_SHAP_WINDOWS):
        start = w * win_size
        end   = min(start + win_size, n_test)
        if end - start < 10:
            break
        X_win  = X_test_shap[start:end]
        sv_win = explainer.shap_values(
            pd.DataFrame(X_win, columns=feat_names_short)
        )
        stability_records.append(np.abs(sv_win).mean(axis=0))

    if len(stability_records) > 2:
        stab_df  = pd.DataFrame(stability_records, columns=feat_names_short)
        top_feats = stab_df.mean().nlargest(10).index

        fig, ax = plt.subplots(figsize=(14, 5))
        for feat in top_feats:
            ax.plot(stab_df[feat], marker="o", markersize=3,
                    label=feat, lw=1.5)
        ax.set_title(
            f"SHAP Feature Importance Stability — {STOCK_FULL[stock]}\n"
            f"(Stable = reliable signal | Volatile = regime-dependent or noise)",
            fontweight="bold"
        )
        ax.set_xlabel("Rolling Window Index")
        ax.set_ylabel("Mean |SHAP Value|")
        ax.legend(fontsize=7, ncol=5, loc="upper right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        savefig(f"04_shap_stability_{stock}")

    # ── SHAP Level 4: Regime-conditional SHAP ────────────────
    reg_test    = regimes["sector_regime"].reindex(
        clean.index[n_train0:]
    ).ffill()
    regime_list = reg_test.dropna().unique()
    regime_shap = {}

    for regime in regime_list:
        mask_r = (reg_test == regime).values
        if mask_r.sum() < 10:
            continue
        X_r  = X_test_shap[mask_r]
        sv_r = explainer.shap_values(
            pd.DataFrame(X_r, columns=feat_names_short)
        )
        regime_shap[regime] = np.abs(sv_r).mean(axis=0)

    if len(regime_shap) >= 2:
        shap_regime_df = pd.DataFrame(regime_shap, index=feat_names_short)
        top12 = shap_regime_df.max(axis=1).nlargest(12).index
        shap_regime_df = shap_regime_df.loc[top12]

        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(
            shap_regime_df, ax=ax,
            annot=True, fmt=".4f", cmap="YlOrRd",
            linewidths=0.5,
            cbar_kws={"label": "Mean |SHAP|"}
        )
        ax.set_title(
            f"Regime-Conditional SHAP — {STOCK_FULL[stock]}\n"
            f"(Which features matter in which regime?)",
            fontweight="bold"
        )
        ax.set_xlabel("Market Regime")
        ax.set_ylabel("Feature")
        plt.tight_layout()
        savefig(f"05_shap_regime_{stock}")

    # ── Selected features bar chart ───────────────────────────
    fig, ax = plt.subplots(figsize=(10, max(4, len(selected_feats) * 0.3)))
    mean_importance = np.abs(shap_values.values).mean(axis=0)
    sorted_idx      = np.argsort(mean_importance)[::-1]
    ax.barh(
        [feat_names_short[i] for i in sorted_idx],
        mean_importance[sorted_idx],
        color=[COLORS[stock]] * len(selected_feats), alpha=0.75
    )
    ax.set_title(
        f"Selected Features (from Stage 7) — {STOCK_FULL[stock]}\n"
        f"Ordered by mean |SHAP value| on test set",
        fontweight="bold"
    )
    ax.set_xlabel("Mean |SHAP Value|")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    savefig(f"06_feature_selection_{stock}")

    print(f"  SHAP analysis complete.")


# ══════════════════════════════════════════════════════════════
#  MODEL COMPARISON CHART
# ══════════════════════════════════════════════════════════════

hdr("MODEL COMPARISON — XGBoost vs LightGBM vs Random Forest")

if model_compare_rows:
    comp_df = pd.DataFrame(model_compare_rows).set_index("stock")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Model Comparison: IC and AUC per Stock",
                 fontsize=13, fontweight="bold")

    x = np.arange(len(comp_df))
    w = 0.25

    for ax, metric, title, ylabel in zip(
        axes,
        [("xgb_ic","lgb_ic","rf_ic"), ("xgb_auc","lgb_auc","rf_auc")],
        ["Information Coefficient (IC)\n(higher = better signal quality)",
         "ROC-AUC — Direction Classification\n(higher = better, 0.5 = random)"],
        ["IC", "AUC"]
    ):
        ax.bar(x - w, comp_df[metric[0]], w, label="XGBoost",  color="#2196F3", alpha=0.8)
        ax.bar(x,     comp_df[metric[1]], w, label="LightGBM", color="#FF9800", alpha=0.8)
        ax.bar(x + w, comp_df[metric[2]], w, label="RF",       color="#4CAF50", alpha=0.8)
        ax.axhline(0.5 if "auc" in metric[0] else 0,
                   color="red", lw=1.2, linestyle="--", label="Random baseline")
        ax.set_xticks(x)
        ax.set_xticklabels([STOCK_FULL[s] for s in comp_df.index], rotation=20)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    savefig("07_model_comparison")

    print(f"\n  {'Stock':12s}  {'Best Model':10s}  "
          f"{'XGB IC':>8s}  {'LGB IC':>8s}  {'RF IC':>8s}")
    for _, row in comp_df.reset_index().iterrows():
        print(f"  {STOCK_FULL[row['stock']]:12s}  {row['best'].upper():10s}  "
              f"{row['xgb_ic']:>8.4f}  {row['lgb_ic']:>8.4f}  {row['rf_ic']:>8.4f}")


# ══════════════════════════════════════════════════════════════
#  NEXT-DAY RANKING — COMBINED ML OUTPUT
# ══════════════════════════════════════════════════════════════

hdr("NEXT-DAY RANKING — COMBINED ML FORECAST")

ranking_rows = []
for stock in STOCKS:
    if stock not in all_ml_forecasts:
        continue
    fc   = all_ml_forecasts[stock]
    last = fc.iloc[-1]
    bm   = report["best_models"].get(stock, "xgb")
    mm   = report["stocks"].get(stock, {}).get("metrics", {}).get(bm, {})

    ranking_rows.append({
        "stock":                stock,
        "stock_name":           STOCK_FULL[stock],
        "best_model":           bm.upper(),
        "predicted_return_pct": round(float(last["predicted_return"]) * 100, 4),
        "prob_up":              round(float(last["predicted_prob_up"]), 4),
        "direction":            last["predicted_direction"],
        "ic":                   round(mm.get("ic", 0), 4),
        "auc":                  round(mm.get("auc", 0.5), 4),
        "da_pct":               round(mm.get("da", 0.5) * 100, 2),
    })

ranking_rows.sort(key=lambda x: x["predicted_return_pct"], reverse=True)
for i, r in enumerate(ranking_rows):
    r["rank"] = i + 1

ranking_df = pd.DataFrame(ranking_rows)
ranking_df.to_csv(f"{ML_FORECAST_DIR}/combined_ml_ranking.csv", index=False)

print(f"\n  {'Rank':>4}  {'Stock':12s}  {'Model':6s}  "
      f"{'Pred Ret%':>10s}  {'P(UP)':>7s}  {'Dir':>6s}  "
      f"{'IC':>7s}  {'AUC':>6s}  {'DA%':>6s}")
for _, row in ranking_df.iterrows():
    print(f"  {row['rank']:>4}  {row['stock_name']:12s}  "
          f"{row['best_model']:6s}  "
          f"{row['predicted_return_pct']:>+10.4f}  "
          f"{row['prob_up']:>7.4f}  {row['direction']:>6s}  "
          f"{row['ic']:>7.4f}  {row['auc']:>6.3f}  "
          f"{row['da_pct']:>5.1f}%")

# Ranking bar chart
fig, ax = plt.subplots(figsize=(12, 5))
colors = ["#4CAF50" if r > 0 else "#F44336"
          for r in ranking_df["predicted_return_pct"]]
bars = ax.bar(ranking_df["stock_name"],
              ranking_df["predicted_return_pct"],
              color=colors, alpha=0.8)
ax.errorbar(
    ranking_df["stock_name"],
    ranking_df["predicted_return_pct"],
    fmt="none", color="black", capsize=5, lw=1.5
)
ax.axhline(0, color="black", lw=1.0)
for bar, row in zip(bars, ranking_df.itertuples()):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005 * np.sign(bar.get_height()),
            f"Rank {row.rank}\n{row.best_model}",
            ha="center", va="bottom", fontsize=8)
ax.set_title(
    "ML Next-Day Return Forecast Ranking\n"
    "(Green=UP | Red=DOWN | Label shows rank and best model)",
    fontweight="bold"
)
ax.set_ylabel("Predicted Return (%)")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
savefig("08_ml_ranking")

# ─────────────────────────────────────────────
# SAVE REPORT
# ─────────────────────────────────────────────
with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*60}")
print(f"  Report          → {REPORT_PATH}")
print(f"  Figures         → {FIG_DIR}/")
print(f"  Stock forecasts → {ML_FORECAST_DIR}/")
print(f"{'═'*60}")
print("\nML Forecasting completed successfully.")   