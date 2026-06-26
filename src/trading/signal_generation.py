"""
signal_generation.py  —  Stage 16
Quantitative Renewable-Sector Forecasting Pipeline — Trading Layer

Converts ensemble forecasts + rankings → actionable trading signals.

Three threshold methods (best selected per stock by walk-forward Sharpe):
  1. Fixed           — constant entry/exit threshold
  2. Regime-adaptive — different threshold per HMM regime
  3. Vol-scaled      — threshold widens with GARCH volatility

Position sizing:
  Fractional Kelly (half-Kelly × regime scale × signal strength)
  Capped by max drawdown tolerance (Ernie Chan book principle)

Stop-loss:
  Mean-reversion signals → TIME stop (2 × half-life)   [no P&L stop]
  Momentum signals       → ATR-based P&L stop
  Always                 → profit target at 1.5 × risk

Signal output:
  BUY/SELL/HOLD + position % + stop_price + target_price
"""

import os, json, random, warnings
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1.  SEED + DEVICE
# ─────────────────────────────────────────────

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

# ─────────────────────────────────────────────
# 2.  CONFIG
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

ENS_DIR    = "data/ensemble_forecasts"
RANK_DIR   = "data/rankings"
FEAT_PATH  = "data/processed/features_data.csv"
REGIME_PATH= "data/processed/regime_labels.csv"
PREP_PATH  = "data/processed/preprocessed_data.csv"

SIGNAL_DIR = "data/signals"
FIG_DIR    = "reports/figures/signals"
REPORT     = "reports/signal_generation_report.json"

Path(SIGNAL_DIR).mkdir(parents=True, exist_ok=True)
Path(FIG_DIR).mkdir(parents=True, exist_ok=True)

# ── Kelly / position sizing ──────────────────
HALF_KELLY_FACTOR = 0.5       # always use half-Kelly
MAX_SINGLE_POS    = 0.20      # max 20% in any one stock
MAX_DAILY_LOSS    = 0.05      # tolerate 5% portfolio loss per day

REGIME_KELLY_SCALE = {
    "Bull":     1.00,
    "Bear":     0.80,
    "High-Vol": 0.50,
    "Sideways": 0.90,
}

# ── Regime-adaptive base thresholds ─────────
REGIME_THRESH = {
    "Bull":     {"entry": 0.0020, "prob": 0.54},
    "Bear":     {"entry": 0.0050, "prob": 0.57},
    "High-Vol": {"entry": 0.0080, "prob": 0.60},
    "Sideways": {"entry": 0.0030, "prob": 0.55},
}
FIXED_THRESH = {"entry": 0.0030, "prob": 0.55}

# ── Stop-loss ────────────────────────────────
ATR_MULT          = 2.0       # 2 × ATR for momentum stop
REWARD_RISK_RATIO = 1.5       # profit target = 1.5 × stop distance
DEFAULT_HALF_LIFE = 10        # fallback if no cointegration half-life

# ── Walk-forward ─────────────────────────────
TRAIN_RATIO  = 0.65
RETRAIN_STEP = 21
MIN_TRAIN    = 100
EMBARGO      = 5

# ── Neural classifier ────────────────────────
NC_EPOCHS   = 80
NC_LR       = 3e-4
NC_PATIENCE = 12
NC_BATCH    = 64

def savefig(name):
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

def hdr(t):
    print(f"\n{'═'*58}\n  {t}\n{'═'*58}")

# ─────────────────────────────────────────────
# 3.  LOAD DATA
# ─────────────────────────────────────────────

hdr("LOADING DATA")

# Ensemble forecasts (Stage 14)
def load_ensemble(stock: str) -> pd.DataFrame | None:
    p = f"{ENS_DIR}/{stock}_ensemble_forecasts.csv"
    if not Path(p).exists():
        return None
    # df = pd.read_csv(p, parse_dates=["Date"], index_col="Date")
    df = pd.read_csv(p)

    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    return df

# Daily ranking scores (Stage 15)
rank_df = None
rp = f"{RANK_DIR}/daily_opportunity_ranking.csv"
if Path(rp).exists():
    rank_df = pd.read_csv(rp, parse_dates=["date"])
    rank_df["date"] = pd.to_datetime(rank_df["date"])
    print(f"  Rankings loaded: {len(rank_df)} rows")

# Feature data (for ATR and vol)
feat_df = None
if Path(FEAT_PATH).exists():
    feat_df = pd.read_csv(FEAT_PATH, parse_dates=["Date"], index_col="Date")

# Regime labels
regimes = pd.read_csv(REGIME_PATH, parse_dates=["Date"], index_col="Date")

# Half-life from cointegration report
half_lives: dict = {}
hl_path = "reports/cointegration_report.json"
if Path(hl_path).exists():
    with open(hl_path) as f:
        coint_rep = json.load(f)
    for pair_key, info in coint_rep.get("pairs", {}).items():
        hl = info.get("half_life_days")
        if hl and np.isfinite(hl):
            for stock in STOCKS:
                if stock in pair_key:
                    half_lives[stock] = min(
                        half_lives.get(stock, 999), float(hl)
                    )

for stock in STOCKS:
    if stock not in half_lives:
        half_lives[stock] = float(DEFAULT_HALF_LIFE)

print(f"  Half-lives: { {s: round(v,1) for s,v in half_lives.items()} }")

# ─────────────────────────────────────────────
# 4.  KELLY POSITION SIZING
# ─────────────────────────────────────────────

def kelly_position(
    mean_ret:   float,
    var_ret:    float,
    regime:     str,
    signal_str: float,
    worst_1day: float,
) -> float:
    """
    Returns final position size as fraction of equity.

    Steps (book-exact):
      1. Full Kelly = mean / variance
      2. Half Kelly = Full Kelly × 0.5
      3. Regime scale = reduce in High-Vol, normal in Bull
      4. Signal strength scale = reduce when model is uncertain
      5. Cap by drawdown tolerance and single-stock max

    worst_1day: most negative 1-day return in backtest history
                (used to compute max safe leverage)
    """
    if var_ret < 1e-10 or mean_ret <= 0:
        return 0.0

    full_kelly = float(mean_ret / var_ret)
    half_kelly = full_kelly * HALF_KELLY_FACTOR
    regime_adj = half_kelly * REGIME_KELLY_SCALE.get(regime, 1.0)
    signal_adj = regime_adj * float(signal_str)

    # Cap by max drawdown tolerance (Ernie Chan principle)
    if worst_1day < 0:
        max_lev = MAX_DAILY_LOSS / abs(worst_1day)
        signal_adj = min(signal_adj, max_lev)

    return round(float(np.clip(signal_adj, 0.0, MAX_SINGLE_POS)), 4)


# ─────────────────────────────────────────────
# 5.  STOP-LOSS & TARGET CALCULATION
# ─────────────────────────────────────────────

def compute_stops(
    entry_price: float,
    direction:   str,       # "LONG" or "SHORT"
    atr:         float,
    is_momentum: bool,
    half_life:   float,
) -> dict:
    """
    Returns stop_price, target_price, stop_type, max_hold_days.

    Mean-reversion (most trades):
      → NO P&L stop (book: stop-loss kills mean-reversion edge)
      → TIME stop: exit after 2 × half_life days
      → Target: natural spread convergence

    Momentum (Bull regime, high IC):
      → ATR stop: entry ± 2 × ATR
      → Target: entry ± 3 × ATR  (1.5:1 reward-risk)
    """
    max_hold = int(2 * max(half_life, 3))

    if is_momentum:
        stop_dist = ATR_MULT * atr
        if direction == "LONG":
            stop    = entry_price - stop_dist
            target  = entry_price + stop_dist * REWARD_RISK_RATIO
        else:
            stop    = entry_price + stop_dist
            target  = entry_price - stop_dist * REWARD_RISK_RATIO
        stop_type = "ATR"
    else:
        # Mean-reversion: time stop only
        # Target = 1 × ATR move as a loose profit guide
        stop_dist = atr * REWARD_RISK_RATIO
        if direction == "LONG":
            stop   = entry_price - stop_dist * 2   # wide, rarely hit
            target = entry_price + stop_dist
        else:
            stop   = entry_price + stop_dist * 2
            target = entry_price - stop_dist
        stop_type = "TIME"

    return {
        "stop_price":    round(stop,    4),
        "target_price":  round(target,  4),
        "stop_dist_pct": round(abs(entry_price - stop) / entry_price * 100, 3),
        "stop_type":     stop_type,
        "max_hold_days": max_hold,
    }


# ─────────────────────────────────────────────
# 6.  THREE THRESHOLD METHODS
# ─────────────────────────────────────────────

def apply_fixed_threshold(pred_ret, prob_up):
    θ, θp = FIXED_THRESH["entry"], FIXED_THRESH["prob"]
    if pred_ret > θ and prob_up > θp:
        return "BUY"
    if pred_ret < -θ and prob_up < (1 - θp):
        return "SELL"
    return "HOLD"


def apply_regime_threshold(pred_ret, prob_up, regime):
    t  = REGIME_THRESH.get(regime, REGIME_THRESH["Sideways"])
    θ, θp = t["entry"], t["prob"]
    if pred_ret > θ and prob_up > θp:
        return "BUY"
    if pred_ret < -θ and prob_up < (1 - θp):
        return "SELL"
    return "HOLD"


def apply_vol_scaled_threshold(pred_ret, prob_up, current_vol, long_run_vol):
    """
    Scale threshold proportionally to current / long-run vol ratio.
    High vol → wider threshold → fewer trades.
    """
    if long_run_vol < 1e-8:
        return apply_fixed_threshold(pred_ret, prob_up)
    scale = float(np.clip(current_vol / long_run_vol, 0.5, 3.0))
    θ  = FIXED_THRESH["entry"] * scale
    θp = FIXED_THRESH["prob"]
    if pred_ret > θ and prob_up > θp:
        return "BUY"
    if pred_ret < -θ and prob_up < (1 - θp):
        return "SELL"
    return "HOLD"


# ─────────────────────────────────────────────
# 7.  NEURAL SIGNAL CLASSIFIER  (PyTorch)
#     Learns threshold implicitly from data.
#     3-class: BUY=0, HOLD=1, SELL=2
# ─────────────────────────────────────────────

class SignalNet(nn.Module):
    def __init__(self, input_dim: int = 6, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 16),
            nn.GELU(),
            nn.Linear(16, 3),    # [P(BUY), P(HOLD), P(SELL)]
        )

    def forward(self, x):
        return self.net(x)   # logits (B, 3)


def make_signal_label(actual_ret: float, threshold: float) -> int:
    """BUY=0 if ret > +σ, SELL=2 if ret < −σ, HOLD=1 otherwise."""
    if actual_ret > threshold:
        return 0
    if actual_ret < -threshold:
        return 2
    return 1


def train_signal_net(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
) -> SignalNet:
    """Trains signal classifier with early stopping."""
    seed_everything(GLOBAL_SEED)
    model  = SignalNet(input_dim=X_train.shape[1]).to(DEVICE)
    opt    = optim.AdamW(model.parameters(), lr=NC_LR, weight_decay=1e-4)
    sch    = optim.lr_scheduler.CosineAnnealingLR(opt, NC_EPOCHS, NC_LR*0.05)
    crit   = nn.CrossEntropyLoss()
    amp_sc = torch.cuda.amp.GradScaler(enabled=(DEVICE.type=="cuda"))

    ds  = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    # ldr = DataLoader(ds, batch_size=NC_BATCH, shuffle=True, num_workers=0)
    ldr = DataLoader(
    ds,
    batch_size=min(NC_BATCH, len(ds)),
    shuffle=True,
    drop_last=True,
    num_workers=0
)

    Xv = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
    yv = torch.tensor(y_val, dtype=torch.long).to(DEVICE)

    best_val, best_w, wait = float("inf"), deepcopy(model.state_dict()), 0

    for _ in range(NC_EPOCHS):
        model.train()
        for xb, yb in ldr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast(device_type=DEVICE.type,
                                    enabled=(DEVICE.type=="cuda")):
                loss = crit(model(xb), yb)
            if DEVICE.type == "cuda":
                amp_sc.scale(loss).backward()
                amp_sc.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),1.0)
                amp_sc.step(opt); amp_sc.update()
            else:
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        sch.step()
        model.eval()
        with torch.no_grad():
            vl = crit(model(Xv), yv).item()
        if vl < best_val - 1e-7:
            best_val, best_w, wait = vl, deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= NC_PATIENCE: break

    model.load_state_dict(best_w)
    return model


@torch.no_grad()
def predict_signal_net(model: SignalNet, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns predicted classes (0/1/2) and max probability."""
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    with torch.amp.autocast(device_type=DEVICE.type, enabled=(DEVICE.type=="cuda")):
        logits = model(Xt)
    probs  = torch.softmax(logits, dim=-1).cpu().numpy()
    labels = probs.argmax(axis=1)
    return labels, probs.max(axis=1)


# ─────────────────────────────────────────────
# 8.  SIGNAL EVALUATION HELPERS
# ─────────────────────────────────────────────

SIGNAL_MAP = {"BUY": 1, "HOLD": 0, "SELL": -1}

def evaluate_signals(df: pd.DataFrame) -> dict:
    """
    Computes signal-level metrics on a signal DataFrame.
    df must have: signal, actual_ret
    """
    active = df[df["signal"] != "HOLD"].copy()
    if len(active) < 5:
        return {"n_signals": 0}

    active["trade_ret"] = (
        active["actual_ret"] * active["signal"].map(SIGNAL_MAP)
    )
    wins   = active["trade_ret"] > 0
    wins_r = active.loc[wins,  "trade_ret"]
    loss_r = active.loc[~wins, "trade_ret"]

    win_rate    = float(wins.mean())
    avg_win     = float(wins_r.mean())  if len(wins_r) else 0.0
    avg_loss    = float(loss_r.mean())  if len(loss_r) else -1e-8
    profit_factor = abs(wins_r.sum() / (loss_r.sum() + 1e-10))

    ret_series  = active["trade_ret"].values
    sharpe      = (float(ret_series.mean()) /
                   float(ret_series.std() + 1e-10) * np.sqrt(252))

    ic, _ = spearmanr(
        active["signal"].map(SIGNAL_MAP).values,
        active["actual_ret"].values
    )

    return {
        "n_signals":      int(len(active)),
        "win_rate":       round(win_rate, 4),
        "avg_win_pct":    round(avg_win * 100, 4),
        "avg_loss_pct":   round(avg_loss * 100, 4),
        "win_loss_ratio": round(abs(avg_win / (avg_loss + 1e-10)), 3),
        "profit_factor":  round(float(profit_factor), 3),
        "signal_sharpe":  round(float(sharpe), 4),
        "signal_ic":      round(float(ic), 4),
    }


def select_best_threshold(results: dict) -> str:
    """Pick threshold method with highest signal Sharpe."""
    best, best_sh = "fixed", -np.inf
    for method, metrics in results.items():
        sh = metrics.get("signal_sharpe", -np.inf)
        if sh > best_sh:
            best_sh, best = sh, method
    return best


# ─────────────────────────────────────────────
# 9.  MAIN SIGNAL GENERATION LOOP
# ─────────────────────────────────────────────

hdr("GENERATING SIGNALS")

all_signals   = []
report_data   = {"generated_at": datetime.utcnow().isoformat()+"Z",
                 "device": str(DEVICE), "stocks": {}}

for stock in STOCKS:

    print(f"\n  {'─'*52}")
    print(f"  {STOCK_FULL[stock].upper()}")

    ens = load_ensemble(stock)
    if ens is None or len(ens) < 60:
        print(f"  Skipping — no ensemble data.")
        continue

    # ── Build signal feature matrix ───────────────────────────
    # Columns needed: best_ret, best_prob, actual_ret, regime
    needed = ["best_ret","best_prob","actual_ret","actual_dir","regime"]
    for c in needed:
        if c not in ens.columns:
            ens[c] = np.nan

    # Merge ranking score
    if rank_df is not None:
        stock_rank = rank_df[rank_df["stock"] == stock][
            ["date","ranking_score","dir_conf","risk_adj"]
        ].set_index("date")
        
        ens = ens.join(stock_rank, how="left") 
        for c in ["ranking_score","dir_conf","risk_adj"]:
            if c not in ens.columns:
                ens[c] = 0.5
        ens[["ranking_score","dir_conf","risk_adj"]] = (
            ens[["ranking_score","dir_conf","risk_adj"]]
            .ffill()
            .fillna(0.5)
        )
    else:
        ens["ranking_score"]  = 0.5
        ens["dir_conf"] = 0.0
        ens["risk_adj"] = 0.0

    # Volatility from features (rolling 10-day)
    vol_col = f"{stock}_vol_cc_10"
    if feat_df is not None and vol_col in feat_df.columns:
        ens["rolling_vol"] = feat_df[vol_col].reindex(ens.index).ffill()
    else:
        ens["rolling_vol"] = ens["best_ret"].rolling(10).std().ffill()

    ens["long_run_vol"] = ens["rolling_vol"].expanding().mean()

    # ATR from features
    atr_col = f"{stock}_natr_14"
    if feat_df is not None and atr_col in feat_df.columns:
        ens["atr"] = feat_df[atr_col].reindex(ens.index).ffill() * ens.get("close", 1.0)
    else:
        ens["atr"] = ens["rolling_vol"] * 10   # rough approximation

    # Close price from preprocessed (for stop calculation)
    close_col = f"{stock}_close"
    prep_df   = None
    if Path(PREP_PATH).exists():
        if prep_df is None:
            prep_df = pd.read_csv(PREP_PATH, parse_dates=["Date"], index_col="Date")
        if close_col in prep_df.columns:
            ens["close"] = prep_df[close_col].reindex(ens.index).ffill()
        else:
            ens["close"] = 100.0
    else:
        ens["close"] = 100.0

    ens["atr"] = ens["atr"].fillna(ens["rolling_vol"].fillna(0.01) * ens["close"])

    ens.dropna(subset=["best_ret","best_prob","actual_ret"], inplace=True)

    n        = len(ens)
    n_train0 = max(MIN_TRAIN, int(n * TRAIN_RATIO))
    dates_   = ens.index

    # IC stats for Kelly
    ic_path = "reports/ml_forecasting_report.json"
    ic_mean, ic_var = 0.0002, 0.0001   # defaults
    if Path(ic_path).exists():
        with open(ic_path) as f:
            ml_r = json.load(f)
        m = ml_r.get("stocks",{}).get(stock,{}).get("metrics",{})
        best_m = ml_r.get("stocks",{}).get(stock,{}).get("best_model","xgb")
        m = m.get(best_m, m) if isinstance(m, dict) else {}
        ic_mean = abs(m.get("ic", 0.0002))
        ic_var  = max(m.get("rmse", 0.001)**2, 1e-8)

    # ── Walk-forward signal loop ───────────────────────────────
    current_nc    = None
    current_sc    = StandardScaler()
    last_retrain  = -RETRAIN_STEP
    threshold_evals = {"fixed": [], "regime": [], "vol_scaled": [], "neural": []}

    for t_idx in range(n_train0, n):
        row     = ens.iloc[t_idx]
        date    = dates_[t_idx]
        regime  = str(row.get("regime", "Sideways"))
        pred_r  = float(row["best_ret"])
        prob_up = float(row["best_prob"])
        act_r   = float(row["actual_ret"])
        act_d   = int(row["actual_dir"]) if not pd.isna(row.get("actual_dir",np.nan)) else int(pred_r>0)
        rv      = float(row.get("rolling_vol",  0.01))
        lrv     = float(row.get("long_run_vol", 0.01))
        rank_s  = float(row.get("ranking_score", 0.5))
        dir_c   = float(row.get("dir_conf", 0.0))
        risk_a  = float(row.get("risk_adj", 0.0))
        atr_v   = float(row.get("atr", 0.01))
        close_p = float(row.get("close", 100.0))

        # ── Retrain neural classifier every RETRAIN_STEP ──────
        if t_idx - last_retrain >= RETRAIN_STEP:
            te = max(0, t_idx - EMBARGO)
            tr_data = ens.iloc[:int(te * 0.85)]
            vl_data = ens.iloc[int(te * 0.85):te]

            if len(tr_data) >= MIN_TRAIN // 2:
                # Features for neural classifier
                nc_feat_cols = ["best_ret","best_prob","ranking_score",
                                "dir_conf","risk_adj","rolling_vol"]
                thresh_lbl   = float(tr_data["actual_ret"].std())

                Xtr = tr_data[nc_feat_cols].ffill().fillna(0).values.astype(np.float32)
                ytr = np.array([make_signal_label(r, thresh_lbl)
                                for r in tr_data["actual_ret"].values])
                Xvl = vl_data[nc_feat_cols].ffill().fillna(0).values.astype(np.float32)
                yvl = np.array([make_signal_label(r, thresh_lbl)
                                for r in vl_data["actual_ret"].values])

                current_sc.fit(Xtr)
                Xtr_sc = current_sc.transform(Xtr)
                Xvl_sc = current_sc.transform(Xvl)

                if len(Xvl_sc) >= 4:
                    seed_everything(GLOBAL_SEED + t_idx)
                    current_nc = train_signal_net(Xtr_sc, ytr, Xvl_sc, yvl)
                    last_retrain = t_idx

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

        # ── Signal strength ────────────────────────────────────
        signal_strength = float(np.clip(
            0.40 * dir_c + 0.40 * rank_s + 0.20 * min(abs(risk_a), 1.0),
            0.0, 1.0
        ))

        # ── Apply all three threshold methods ─────────────────
        sig_fixed    = apply_fixed_threshold(pred_r, prob_up)
        sig_regime   = apply_regime_threshold(pred_r, prob_up, regime)
        sig_vol      = apply_vol_scaled_threshold(pred_r, prob_up, rv, lrv)

        # Neural
        sig_neural = "HOLD"
        if current_nc is not None:
            x_row = np.array([[pred_r, prob_up, rank_s, dir_c, risk_a, rv]],
                             dtype=np.float32)
            x_sc  = current_sc.transform(x_row)
            nc_cls, nc_conf = predict_signal_net(current_nc, x_sc)
            sig_neural = ["BUY","HOLD","SELL"][int(nc_cls[0])]

        # Store per-method for evaluation
        for method, sig in [("fixed",sig_fixed),("regime",sig_regime),
                             ("vol_scaled",sig_vol),("neural",sig_neural)]:
            threshold_evals[method].append({
                "signal": sig, "actual_ret": act_r,
                "pred_ret": pred_r
            })

    # ── Evaluate all methods, pick best ───────────────────────
    method_metrics = {}
    for method, rows in threshold_evals.items():
        df_m = pd.DataFrame(rows)
        method_metrics[method] = evaluate_signals(df_m)

    best_method = select_best_threshold(
        {m: v for m, v in method_metrics.items() if v.get("n_signals",0) > 0}
    )
    print(f"  Best threshold: {best_method.upper()}")
    for method, met in method_metrics.items():
        sh = met.get("signal_sharpe", 0)
        n  = met.get("n_signals", 0)
        pf = met.get("profit_factor", 0)
        wr = met.get("win_rate", 0)
        print(f"    {method:12s}  signals={n:3d}  "
              f"Sharpe={sh:+.3f}  PF={pf:.2f}  WR={wr*100:.1f}%")

    # ── Re-generate final signals using best method ────────────
    print("\nFINAL SIGNAL STOCK =", stock)
    worst_1day = float(ens["actual_ret"].quantile(0.01))
    hl         = half_lives.get(stock, DEFAULT_HALF_LIFE)

    for t_idx in range(n_train0, len(ens)):

        row     = ens.iloc[t_idx]
        date    = dates_[t_idx]

        regime  = str(row.get("regime", "Sideways"))
        pred_r  = float(row["best_ret"])
        prob_up = float(row["best_prob"])
        act_r   = float(row["actual_ret"])

        rv      = float(row.get("rolling_vol", 0.01))
        lrv     = float(row.get("long_run_vol", 0.01))

        rank_s  = float(row.get("ranking_score", 0.5))
        dir_c   = float(row.get("dir_conf", 0.0))
        risk_a  = float(row.get("risk_adj", 0.0))

        atr_v   = float(row.get("atr", 0.01))
        close_p = float(row.get("close", 100.0))

        if best_method == "fixed":
            sig = apply_fixed_threshold(pred_r, prob_up)

        elif best_method == "regime":
            sig = apply_regime_threshold(pred_r, prob_up, regime)

        elif best_method == "vol_scaled":
            sig = apply_vol_scaled_threshold(pred_r, prob_up, rv, lrv)

        elif best_method == "neural" and current_nc is not None:

            x_row = np.array([[pred_r, prob_up, rank_s,
                            dir_c, risk_a, rv]], dtype=np.float32)

            x_sc = current_sc.transform(x_row)

            nc_cls, _ = predict_signal_net(current_nc, x_sc)

            sig = ["BUY", "HOLD", "SELL"][int(nc_cls[0])]

        else:
            sig = "HOLD"

        direction = (
            "LONG" if sig == "BUY"
            else "SHORT" if sig == "SELL"
            else "FLAT"
        )

        is_momentum = (
            regime == "Bull"
            and pred_r > 0
            and rank_s > 0.7
        )

        strength = float(np.clip(
            0.40 * dir_c +
            0.40 * rank_s +
            0.20 * min(abs(risk_a), 1.0),
            0.0,
            1.0
        ))

        pos = 0.0

        if sig != "HOLD":
            pos = kelly_position(
                ic_mean,
                ic_var,
                regime,
                strength,
                worst_1day
            )

        stops = compute_stops(
            close_p,
            direction,
            atr_v,
            is_momentum,
            hl
        )

        all_signals.append({
            "date": date,
            "stock": stock,
            "stock_name": STOCK_FULL[stock],
            "signal": sig,
            "direction": direction,
            "signal_strength": round(strength, 4),
            "position_pct": round(pos * 100, 4),
            "entry_price": round(close_p, 2),
            "stop_price": stops["stop_price"],
            "target_price": stops["target_price"],
            "stop_dist_pct": stops["stop_dist_pct"],
            "stop_type": stops["stop_type"],
            "max_hold_days": stops["max_hold_days"],
            "pred_ret_pct": round(pred_r * 100, 4),
            "prob_up": round(prob_up, 4),
            "regime": regime,
            "threshold_method": best_method,
            "actual_ret_pct": round(act_r * 100, 4),
        })        

        report_data["stocks"][stock] = {
            "best_threshold_method": best_method,
            "method_metrics":        method_metrics,
            "half_life_days":        round(hl, 1),
            "worst_1day_return":     round(worst_1day * 100, 3),
        }

# ─────────────────────────────────────────────
# 10.  SAVE SIGNAL FILES
# ─────────────────────────────────────────────

hdr("SAVING OUTPUTS") 
print("\nDEBUG")
print("Total signals collected:", len(all_signals))

if len(all_signals) > 0:
    print("First signal:")
    print(all_signals[0])
# sig_df = pd.DataFrame(all_signals)
sig_df = pd.DataFrame(all_signals)
print("SIG_DF SHAPE:", sig_df.shape)
print("SIG_DF COLUMNS:", sig_df.columns.tolist())
if sig_df.empty:
    print("\nNo signals generated.")
    exit()

sig_df.to_csv(f"{SIGNAL_DIR}/combined_signals.csv", index=False) 
for stock in STOCKS:
    sub = sig_df[sig_df["stock"] == stock]
    if not sub.empty:
        sub.to_csv(f"{SIGNAL_DIR}/{stock}_signals.csv", index=False)

# Next-day signals (last available date)
if not sig_df.empty:
    last_d   = sig_df["date"].max()
    nd_sigs  = sig_df[sig_df["date"] == last_d].copy()
    nd_sigs.to_csv(f"{SIGNAL_DIR}/next_day_signals.csv", index=False)

    hdr("NEXT-DAY SIGNALS")
    print(f"\n  {'Stock':12s}  {'Signal':5s}  {'Pos%':>6s}  "
          f"{'Str':>5s}  {'Stop%':>7s}  {'Type':>5s}  "
          f"{'MaxHold':>8s}  {'Regime':>10s}")
    for _, r in nd_sigs.sort_values("signal_strength", ascending=False).iterrows():
        emoji = "🟢" if r["signal"]=="BUY" else ("🔴" if r["signal"]=="SELL" else "⚪")
        print(f"  {r['stock_name']:12s}  {emoji}{r['signal']:4s}  "
              f"{r['position_pct']:>6.2f}%  {r['signal_strength']:>5.3f}  "
              f"{r['stop_dist_pct']:>6.2f}%  {r['stop_type']:>5s}  "
              f"{r['max_hold_days']:>8d}d  {r['regime']:>10s}")

# ─────────────────────────────────────────────
# 11.  FIGURES
# ─────────────────────────────────────────────

# Fig 1: Signal history for each stock (price + BUY/SELL markers)
if not sig_df.empty:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Trading Signal History", fontsize=13, fontweight="bold")

    for ax, stock in zip(axes.flat, STOCKS):
        sub = sig_df[sig_df["stock"] == stock].copy()
        if sub.empty:
            ax.set_visible(False)
            continue

        sub["date"] = pd.to_datetime(sub["date"])
        buys  = sub[sub["signal"] == "BUY"]
        sells = sub[sub["signal"] == "SELL"]

        ax.plot(sub["date"], sub["pred_ret_pct"],
                color="gray", lw=0.8, alpha=0.6, label="Pred ret%")
        ax.scatter(buys["date"],  buys["pred_ret_pct"],
                   marker="^", color="green", s=25, alpha=0.8, label="BUY")
        ax.scatter(sells["date"], sells["pred_ret_pct"],
                   marker="v", color="red",   s=25, alpha=0.8, label="SELL")
        ax.axhline(0, color="black", lw=0.6, linestyle="--")

        n_buy  = len(buys)
        n_sell = len(sells)
        ax.set_title(
            f"{STOCK_FULL[stock]}\n"
            f"BUY={n_buy}  SELL={n_sell}  "
            f"Method={sub['threshold_method'].iloc[-1] if len(sub) else '-'}",
            fontsize=9
        )
        ax.legend(fontsize=7, ncol=3)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    savefig("01_signal_history")
    print(f"\n  Saved: 01_signal_history.png")

# Fig 2: Position sizing over time (one stock example)
example_stock = STOCKS[0]
sub_ex = sig_df[sig_df["stock"] == example_stock].copy()
if not sub_ex.empty:
    sub_ex["date"] = pd.to_datetime(sub_ex["date"])
    active = sub_ex[sub_ex["signal"] != "HOLD"]

    fig, ax = plt.subplots(figsize=(14, 5))
    pcolors = ["green" if s == "BUY" else "red" for s in active["signal"]]
    ax.bar(active["date"], active["position_pct"],
           color=pcolors, alpha=0.7, width=1)
    ax.set_title(
        f"Kelly Position Sizes — {STOCK_FULL[example_stock]}\n"
        f"Green=LONG | Red=SHORT | Height=% of portfolio",
        fontweight="bold"
    )
    ax.set_ylabel("Position Size (% of portfolio)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    savefig("02_position_sizing")
    print(f"  Saved: 02_position_sizing.png")

# Fig 3: Threshold comparison bar chart
if report_data["stocks"]:
    methods = ["fixed","regime","vol_scaled","neural"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Threshold Method Comparison (Signal Sharpe | Win Rate | Profit Factor)",
                 fontsize=11, fontweight="bold")

    stock_labels = [STOCK_FULL[s] for s in STOCKS
                    if s in report_data["stocks"]]
    pal = {"fixed":"#90A4AE","regime":"#4CAF50",
           "vol_scaled":"#FF9800","neural":"#2196F3"}

    for ax, metric, title in zip(
        axes,
        ["signal_sharpe","win_rate","profit_factor"],
        ["Signal Sharpe","Win Rate","Profit Factor"],
    ):
        x = np.arange(len(stock_labels))
        w = 0.20
        for j, method in enumerate(methods):
            vals = []
            for stock in STOCKS:
                if stock not in report_data["stocks"]:
                    continue
                mm = report_data["stocks"][stock]["method_metrics"]
                vals.append(mm.get(method, {}).get(metric, 0))
            if vals:
                ax.bar(x + j*w, vals, w, label=method,
                       color=pal[method], alpha=0.8)
        ax.set_xticks(x + w * 1.5)
        ax.set_xticklabels(stock_labels, rotation=20, fontsize=8)
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    savefig("03_threshold_comparison")
    print(f"  Saved: 03_threshold_comparison.png")

# ─────────────────────────────────────────────
# 12.  SAVE REPORT
# ─────────────────────────────────────────────

with open(REPORT, "w") as f:
    json.dump(report_data, f, indent=2, default=str)

print(f"\n{'═'*58}")
print(f"  Report    → {REPORT}")
print(f"  Signals   → {SIGNAL_DIR}/")
print(f"  Figures   → {FIG_DIR}/")
print(f"{'═'*58}")
print("\nSignal Generation (Stage 16) completed successfully.")