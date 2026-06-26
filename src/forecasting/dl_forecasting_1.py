"""
dl_forecasting.py  —  Stage 13  (Part 1 of 2)
Quantitative Renewable-Sector Forecasting Pipeline

Models : LSTM | GRU | Temporal Fusion Transformer (TFT)
Tasks  : Regression (return) + Classification (direction)
Device : CUDA GPU if available, else CPU
Tuning : Optuna — sequence length + architecture per stock
Extra  : Previous hidden states as features (stateful context)

Part 1 covers:
  - Seeding + device setup
  - Feature matrix builder (matches Stage 12 + hidden state features)
  - Sequence dataset
  - LSTM model
  - GRU model
  - TFT model (lightweight, practical version)
  - Optuna objective (seq_len + hidden_dim + n_layers + dropout)

Part 2 covers:
  - Walk-forward training loop
  - Evaluation (RMSE, MAE, R², DA, IC, AUC)
  - SHAP-equivalent: gradient-based feature attribution
  - Per-stock best model selection
  - Combined next-day ranking output
  - All figure generation + report saving
"""

import os
import json
import random
import warnings
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error,
    roc_auc_score, accuracy_score, r2_score,
)
from scipy.stats import spearmanr
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 1.  REPRODUCIBILITY — seed everything
# ─────────────────────────────────────────────────────────────

GLOBAL_SEED = 42

def seed_everything(seed: int = GLOBAL_SEED):
    """
    Seed Python, NumPy, PyTorch (CPU + GPU) and CUDA.
    Call once at startup. Re-call before each model init
    to guarantee same weight initialisation per trial.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Makes CUDA deterministic (small speed cost)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    os.environ["PYTHONHASHSEED"] = str(seed)

seed_everything(GLOBAL_SEED)

# ─────────────────────────────────────────────────────────────
# 2.  DEVICE SETUP
# ─────────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device : {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU  : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ─────────────────────────────────────────────────────────────
# 3.  CONFIG
# ─────────────────────────────────────────────────────────────

STOCKS = ["tata", "ntpc", "nhpc", "sjvn", "jsw", "suzlon"]
STOCK_FULL = {
    "tata": "Tata Power", "ntpc": "NTPC",    "nhpc": "NHPC",
    "sjvn": "SJVN",       "jsw":  "JSW Energy", "suzlon": "Suzlon",
}
COLORS = {
    "tata": "#2196F3", "ntpc": "#FF9800", "nhpc": "#4CAF50",
    "sjvn": "#9C27B0", "jsw":  "#F44336", "suzlon": "#00BCD4",
}

# Paths
FEATURES_PATH  = "data/processed/features_data.csv"
REGIME_PATH    = "data/processed/regime_labels.csv"
IDIO_PATH      = "data/processed/idiosyncratic_returns.csv"
STAT_FORE_PATH = "data/forecasts/combined_forecast_ranking.csv"

DL_FORECAST_DIR = "data/dl_forecasts"
FIG_DIR         = "reports/figures/dl_forecasting"
REPORT_PATH     = "reports/dl_forecasting_report.json"

Path(DL_FORECAST_DIR).mkdir(parents=True, exist_ok=True)
Path(FIG_DIR).mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(exist_ok=True)

# Walk-forward config
TRAIN_RATIO   = 0.70
RETRAIN_STEP  = 63       # retrain every ~21 trading days
MIN_TRAIN     = 300       # minimum training rows before first predict
EMBARGO_DAYS  = 10        # purge buffer (longer than Stage 12 due to seq)

# Optuna
N_OPTUNA_TRIALS = 5      # trials per stock per model

# Training
BATCH_SIZE    = 32
MAX_EPOCHS    = 20       # with early stopping
PATIENCE      = 12       # early stopping patience
LR            = 3e-4

# Sequence search space (Optuna will pick from this range)
SEQ_LEN_MIN   = 15
SEQ_LEN_MAX   = 45

# ─────────────────────────────────────────────────────────────
# 4.  LOAD DATA
# ─────────────────────────────────────────────────────────────

print("\nLoading data ...")

feat_df = pd.read_csv(FEATURES_PATH, parse_dates=["Date"], index_col="Date")
regimes = pd.read_csv(REGIME_PATH,   parse_dates=["Date"], index_col="Date")
idio    = pd.read_csv(IDIO_PATH,     parse_dates=["Date"], index_col="Date")

try:
    stat_fore = pd.read_csv(STAT_FORE_PATH)
    stat_fore_dict = {
        row["stock"]: float(row["ensemble_predicted_return_pct"]) / 100
        for _, row in stat_fore.iterrows()
    }
except Exception:
    stat_fore_dict = {}
    print("  [WARN] Stage 11 forecasts not found — skipping as feature.")

print(f"  Features : {feat_df.shape}")
print(f"  Dates    : {feat_df.index[0].date()} → {feat_df.index[-1].date()}")

# Report container
report = {
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "device": str(DEVICE),
    "seed":   GLOBAL_SEED,
    "stocks": {},
    "best_models": {},
}

# ─────────────────────────────────────────────────────────────
# 5.  FEATURE MATRIX BUILDER
#     Identical groups to Stage 12 PLUS hidden-state lag
# ─────────────────────────────────────────────────────────────

def build_feature_matrix(stock: str) -> pd.DataFrame:
    """
    Returns a DataFrame with:
      - Technical features (from feature_engineering.py)
      - Regime code + agreement
      - Idiosyncratic return lags
      - Statistical forecast from Stage 11
      - Cross-sectional features
      - Target columns (named *_target_*)

    Hidden-state features are added later inside the sequence
    dataset once a model has produced them.
    """
    stock_cols = [c for c in feat_df.columns if c.startswith(f"{stock}_")]
    df = feat_df[stock_cols].copy()

    # Regime
    reg = regimes.reindex(df.index).ffill()
    df["regime_code"]      = reg.get("sector_regime_code", pd.Series(1, index=df.index)).fillna(1)
    df["regime_agreement"] = reg.get("agreement",          pd.Series(0.5, index=df.index)).fillna(0.5)

    # Idiosyncratic return lags (stock-specific alpha, Stage 9)
    if stock in idio.columns:
        idio_s = idio[stock].reindex(df.index).ffill()
        df["idio_return_lag1"] = idio_s.shift(1)
        df["idio_return_lag2"] = idio_s.shift(2)

    # Statistical forecast (Stage 11) — scalar broadcast
    df["stat_arima_forecast"] = stat_fore_dict.get(stock, 0.0)

    # Sector mean return
    if "sector_mean_return" in feat_df.columns:
        df["sector_mean_return"] = feat_df["sector_mean_return"].reindex(df.index)

    return df


# ─────────────────────────────────────────────────────────────
# 6.  SEQUENCE DATASET
# ─────────────────────────────────────────────────────────────

class SequenceDataset(Dataset):
    """
    Converts a flat feature matrix into overlapping sequences.

    Each sample:
      X : (seq_len, n_features)  — input window
      y_reg  : scalar             — next-day log return (regression)
      y_cls  : scalar int         — next-day direction (classification)

    hidden_states (optional): per-day vector appended to features
    to give the model memory of its own recent predictions.
    """

    def __init__(
        self,
        X: np.ndarray,        # (T, F)
        y_ret: np.ndarray,    # (T,)
        y_dir: np.ndarray,    # (T,) — 0/1
        seq_len: int,
        hidden_states: np.ndarray | None = None,  # (T, H)
    ):
        self.seq_len = seq_len

        if hidden_states is not None:
            X = np.concatenate([X, hidden_states], axis=1)

        self.X     = torch.tensor(X,     dtype=torch.float32)
        self.y_ret = torch.tensor(y_ret, dtype=torch.float32)
        self.y_dir = torch.tensor(y_dir, dtype=torch.long)

    def __len__(self):
        return max(0, len(self.X) - self.seq_len)

    def __getitem__(self, idx):
        x_seq  = self.X[idx : idx + self.seq_len]          # (seq_len, F)
        y_r    = self.y_ret[idx + self.seq_len]
        y_c    = self.y_dir[idx + self.seq_len]
        return x_seq, y_r, y_c


# ─────────────────────────────────────────────────────────────
# 7.  LSTM MODEL
# ─────────────────────────────────────────────────────────────

class LSTMForecaster(nn.Module):
    """
    Stacked LSTM with:
      - Variational dropout between layers (different mask per step)
      - Dual output heads: regression + binary classification
      - Returns hidden state for use as next-input feature

    Architecture:
      Input(seq_len, F) → LSTM stack → last hidden → FC → [ret_pred, dir_prob]
    """

    def __init__(
        self,
        input_dim:  int,
        hidden_dim: int = 128,
        n_layers:   int = 2,
        dropout:    float = 0.3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers   = n_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.bn      = nn.LayerNorm(hidden_dim)

        # Regression head — predict next-day log return
        self.head_reg = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Classification head — P(return > 0)
        self.head_cls = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),   # logits for [DOWN, UP]
        )

    def forward(self, x, return_hidden: bool = False):
        """
        x : (batch, seq_len, features)
        Returns ret_pred (B,1), cls_logits (B,2)
        Optionally returns last hidden state (B, hidden_dim)
        """
        out, (h_n, _) = self.lstm(x)
        # Use last time-step hidden state
        last = self.bn(self.dropout(out[:, -1, :]))  # (B, H)

        ret_pred  = self.head_reg(last).squeeze(-1)  # (B,)
        cls_logit = self.head_cls(last)               # (B, 2)

        if return_hidden:
            return ret_pred, cls_logit, h_n[-1]      # last layer hidden
        return ret_pred, cls_logit


# ─────────────────────────────────────────────────────────────
# 8.  GRU MODEL
# ─────────────────────────────────────────────────────────────

class GRUForecaster(nn.Module):
    """
    GRU variant — same interface as LSTM.
    GRU has fewer parameters (no cell state) — faster, less overfit risk
    on smaller datasets. Often beats LSTM on financial time series.
    """

    def __init__(
        self,
        input_dim:  int,
        hidden_dim: int = 128,
        n_layers:   int = 2,
        dropout:    float = 0.3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.bn      = nn.LayerNorm(hidden_dim)

        self.head_reg = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.head_cls = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, x, return_hidden: bool = False):
        out, h_n = self.gru(x)
        last     = self.bn(self.dropout(out[:, -1, :]))

        ret_pred  = self.head_reg(last).squeeze(-1)
        cls_logit = self.head_cls(last)

        if return_hidden:
            return ret_pred, cls_logit, h_n[-1]
        return ret_pred, cls_logit


# ─────────────────────────────────────────────────────────────
# 9.  TEMPORAL FUSION TRANSFORMER (TFT)
#     Lightweight practical version — key mechanisms preserved
# ─────────────────────────────────────────────────────────────

class GatedResidualNetwork(nn.Module):
    """
    Core TFT building block.
    GRN(x) = LayerNorm(x + Gate(ELU(Linear(x))))
    Gate controls how much of the transformation to keep.
    """

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1     = nn.Linear(dim, dim)
        self.fc2     = nn.Linear(dim, dim)
        self.gate    = nn.Linear(dim, dim)
        self.sigmoid = nn.Sigmoid()
        self.elu     = nn.ELU()
        self.drop    = nn.Dropout(dropout)
        self.ln      = nn.LayerNorm(dim)

    def forward(self, x):
        h    = self.elu(self.fc1(x))
        h    = self.drop(self.fc2(h))
        gate = self.sigmoid(self.gate(x))
        return self.ln(x + gate * h)


class VariableSelectionNetwork(nn.Module):
    """
    TFT variable selection: learns which features matter at each timestep.
    Returns weighted sum of feature embeddings + selection weights (for explainability).
    """

    def __init__(self, n_features: int, dim: int, dropout: float = 0.1):
        super().__init__()
        # One GRN per feature to embed individually
        self.feature_grns = nn.ModuleList(
            [GatedResidualNetwork(dim, dropout) for _ in range(n_features)]
        )
        # Single GRN on flattened input → softmax weights
        self.selector = nn.Sequential(
            nn.Linear(n_features, n_features),
            nn.Softmax(dim=-1),
        )
        self.input_proj = nn.Linear(1, dim)

    def forward(self, x):
        # x : (B, seq_len, n_features)
        B, T, F = x.shape

        # Embed each feature independently
        embeddings = []
        for i, grn in enumerate(self.feature_grns):
            feat = x[:, :, i:i+1]                    # (B, T, 1)
            proj = self.input_proj(feat)              # (B, T, dim)
            emb  = grn(proj)                          # (B, T, dim)
            embeddings.append(emb)

        stacked = torch.stack(embeddings, dim=-2)     # (B, T, F, dim)

        # Selection weights from raw features
        flat    = x.mean(dim=1)                       # (B, F) — time-avg as context
        weights = self.selector(flat)                 # (B, F)
        weights = weights.unsqueeze(1).unsqueeze(-1)  # (B, 1, F, 1)

        out = (stacked * weights).sum(dim=-2)         # (B, T, dim)
        return out, weights.squeeze()                 # also return weights


class TFTForecaster(nn.Module):
    """
    Temporal Fusion Transformer — practical lightweight version.

    Key mechanisms:
      1. Variable Selection Network  — which features matter?
      2. LSTM encoder                — temporal processing
      3. Multi-head self-attention   — long-range dependencies
      4. GRN + skip connections      — non-linear transformations
      5. Dual output heads           — regression + classification

    This keeps the essential TFT innovations while being
    trainable on ~2000 samples without overfitting.
    """

    def __init__(
        self,
        input_dim:   int,
        hidden_dim:  int = 64,
        n_heads:     int = 4,
        n_layers:    int = 2,
        dropout:     float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Variable selection (per time step)
        self.vsn = VariableSelectionNetwork(input_dim, hidden_dim, dropout)

        # LSTM encoder processes selected feature embeddings
        self.encoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        # Multi-head self-attention over encoder outputs
        self.attn   = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.attn_grn = GatedResidualNetwork(hidden_dim, dropout)

        # Post-attention GRN + layer norm
        self.post_grn = GatedResidualNetwork(hidden_dim, dropout)
        self.ln_final = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)

        # Output heads
        self.head_reg = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.head_cls = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

    def forward(self, x, return_hidden: bool = False):
        # x : (B, seq_len, F)

        # 1. Variable selection
        vsn_out, _ = self.vsn(x)                      # (B, T, H)

        # 2. LSTM encoding
        enc_out, (h_n, _) = self.encoder(vsn_out)     # (B, T, H)

        # 3. Self-attention
        attn_out, _ = self.attn(enc_out, enc_out, enc_out)
        attn_out    = self.attn_grn(attn_out)

        # 4. Post-processing on last token
        last = attn_out[:, -1, :]                     # (B, H)
        last = self.post_grn(last)
        last = self.ln_final(last)
        last = self.dropout(last)

        ret_pred  = self.head_reg(last).squeeze(-1)
        cls_logit = self.head_cls(last)

        if return_hidden:
            return ret_pred, cls_logit, h_n[-1]
        return ret_pred, cls_logit


# ─────────────────────────────────────────────────────────────
# 10.  COMBINED LOSS  (regression + classification jointly)
# ─────────────────────────────────────────────────────────────

class CombinedLoss(nn.Module):
    """
    Loss = α × MSE(ret_pred, ret_true) + (1-α) × CrossEntropy(cls, dir)

    α = 0.6 weights regression slightly more because:
    - Direction accuracy flows directly from good return magnitude
    - Return magnitude matters for position sizing (Kelly)
    """

    def __init__(self, alpha: float = 0.6):
        super().__init__()
        self.alpha = alpha
        self.mse   = nn.MSELoss()
        self.ce    = nn.CrossEntropyLoss()

    def forward(
        self,
        ret_pred:  torch.Tensor,   # (B,)
        ret_true:  torch.Tensor,   # (B,)
        cls_logit: torch.Tensor,   # (B, 2)
        cls_true:  torch.Tensor,   # (B,) long
    ) -> torch.Tensor:
        loss_reg = self.mse(ret_pred, ret_true)
        loss_cls = self.ce(cls_logit, cls_true)
        return self.alpha * loss_reg + (1 - self.alpha) * loss_cls


# ─────────────────────────────────────────────────────────────
# 11.  TRAINING UTILITIES
# ─────────────────────────────────────────────────────────────

def make_model(model_name: str, input_dim: int, params: dict) -> nn.Module:
    """Instantiate model by name with given hyperparameters."""
    seed_everything(GLOBAL_SEED)   # deterministic init every time
    if model_name == "LSTM":
        return LSTMForecaster(
            input_dim=input_dim,
            hidden_dim=params["hidden_dim"],
            n_layers=params["n_layers"],
            dropout=params["dropout"],
        ).to(DEVICE)
    elif model_name == "GRU":
        return GRUForecaster(
            input_dim=input_dim,
            hidden_dim=params["hidden_dim"],
            n_layers=params["n_layers"],
            dropout=params["dropout"],
        ).to(DEVICE)
    elif model_name == "TFT":
        return TFTForecaster(
            input_dim=input_dim,
            hidden_dim=params["hidden_dim"],
            n_heads=params.get("n_heads", 4),
            n_layers=params["n_layers"],
            dropout=params["dropout"],
        ).to(DEVICE)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def train_one_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    optimizer: optim.Optimizer,
    criterion: CombinedLoss,
    scaler_amp,                   # torch.cuda.amp.GradScaler
) -> float:
    """One full pass over training data. Returns mean loss."""
    model.train()
    total_loss = 0.0

    for x_seq, y_ret, y_cls in loader:
        x_seq = x_seq.to(DEVICE, non_blocking=True)
        y_ret = y_ret.to(DEVICE, non_blocking=True)
        y_cls = y_cls.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
            ret_pred, cls_logit = model(x_seq)
            loss = criterion(ret_pred, y_ret, cls_logit, y_cls)

        if DEVICE.type == "cuda":
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(
    model:  nn.Module,
    loader: DataLoader,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns: predicted_returns, predicted_probs_up, actual_returns, actual_dirs
    All as numpy arrays.
    """
    model.eval()
    preds_ret, preds_prob, acts_ret, acts_dir = [], [], [], []

    for x_seq, y_ret, y_cls in loader:
        x_seq = x_seq.to(DEVICE, non_blocking=True)
        ret_pred, cls_logit = model(x_seq)

        probs = torch.softmax(cls_logit, dim=-1)[:, 1]  # P(UP)

        preds_ret.extend(ret_pred.cpu().numpy())
        preds_prob.extend(probs.cpu().numpy())
        acts_ret.extend(y_ret.numpy())
        acts_dir.extend(y_cls.numpy())

    return (
        np.array(preds_ret),
        np.array(preds_prob),
        np.array(acts_ret),
        np.array(acts_dir),
    )


def train_model(
    model:       nn.Module,
    X_train:     np.ndarray,
    y_ret_train: np.ndarray,
    y_dir_train: np.ndarray,
    X_val:       np.ndarray,
    y_ret_val:   np.ndarray,
    y_dir_val:   np.ndarray,
    seq_len:     int,
    hidden_states_train: np.ndarray | None = None,
    hidden_states_val:   np.ndarray | None = None,
) -> tuple[nn.Module, list[float]]:
    """
    Full training with early stopping on validation loss.
    Returns best model weights + loss history.
    """
    train_ds = SequenceDataset(X_train, y_ret_train, y_dir_train,
                               seq_len, hidden_states_train)
    val_ds   = SequenceDataset(X_val,   y_ret_val,   y_dir_val,
                               seq_len, hidden_states_val)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        pin_memory=(DEVICE.type == "cuda"), num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        pin_memory=(DEVICE.type == "cuda"), num_workers=0,
    )

    optimizer  = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=LR * 0.05
    )
    criterion  = CombinedLoss(alpha=0.6).to(DEVICE)
    scaler_amp = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    best_val_loss = float("inf")
    best_weights  = deepcopy(model.state_dict())
    patience_ctr  = 0
    loss_history  = []

    for epoch in range(MAX_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer,
                                     criterion, scaler_amp)
        scheduler.step()

        # Validation loss
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x_seq, y_ret, y_cls in val_loader:
                x_seq = x_seq.to(DEVICE)
                y_ret = y_ret.to(DEVICE)
                y_cls = y_cls.to(DEVICE)
                with torch.amp.autocast(device_type=DEVICE.type,
                                        enabled=(DEVICE.type == "cuda")):
                    rp, cl = model(x_seq)
                    vl = criterion(rp, y_ret, cl, y_cls)
                val_losses.append(vl.item())

        val_loss = np.mean(val_losses)
        loss_history.append({"epoch": epoch, "train": train_loss,
                              "val": val_loss})

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_weights  = deepcopy(model.state_dict())
            patience_ctr  = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                break

    model.load_state_dict(best_weights)
    return model, loss_history


# ─────────────────────────────────────────────────────────────
# 12.  OPTUNA OBJECTIVE — tunes seq_len + hidden + layers + dropout
# ─────────────────────────────────────────────────────────────

def make_optuna_objective(
    model_name: str,
    X_tr:       np.ndarray,
    y_ret_tr:   np.ndarray,
    y_dir_tr:   np.ndarray,
    X_val:      np.ndarray,
    y_ret_val:  np.ndarray,
    y_dir_val:  np.ndarray,
    input_dim:  int,
):
    """
    Returns an Optuna objective function.
    Tunable params:
      seq_len    : sequence lookback window (15–60 days)
      hidden_dim : LSTM/GRU/TFT hidden size (64–256)
      n_layers   : stacked layers (1–3)
      dropout    : regularisation (0.1–0.5)
      n_heads    : TFT attention heads (2/4/8) — TFT only
    Metric: validation loss (minimise).
    """

    def objective(trial: optuna.Trial) -> float:
        seq_len    = trial.suggest_int("seq_len",    SEQ_LEN_MIN, SEQ_LEN_MAX)
        hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128,])
        n_layers   = trial.suggest_int("n_layers",   1, 3)
        dropout    = trial.suggest_float("dropout",  0.1, 0.5)

        params = {"hidden_dim": hidden_dim, "n_layers": n_layers, "dropout": dropout}
        if model_name == "TFT":
            params["n_heads"] = trial.suggest_categorical("n_heads", [2, 4, 8])

        # Guard: need enough training rows for sequence
        if len(X_tr) - seq_len < BATCH_SIZE * 2:
            return float("inf")
        if len(X_val) - seq_len < 4:
            return float("inf")

        model = make_model(model_name, input_dim, params)

        # Quick training (fewer epochs for Optuna speed)
        train_ds = SequenceDataset(X_tr, y_ret_tr, y_dir_tr, seq_len)
        val_ds   = SequenceDataset(X_val, y_ret_val, y_dir_val, seq_len)

        if len(train_ds) < BATCH_SIZE:
            return float("inf")

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                                  shuffle=True, num_workers=0)
        val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                                  shuffle=False, num_workers=0)

        optimizer  = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        criterion  = CombinedLoss(alpha=0.6).to(DEVICE)
        scaler_amp = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

        best_val = float("inf")

        for epoch in range(10):   # shorter for tuning
            model.train()
            for x_seq, y_ret, y_cls in train_loader:
                x_seq = x_seq.to(DEVICE)
                y_ret = y_ret.to(DEVICE)
                y_cls = y_cls.to(DEVICE)
                optimizer.zero_grad()
                with torch.amp.autocast(device_type=DEVICE.type,
                                        enabled=(DEVICE.type == "cuda")):
                    rp, cl = model(x_seq)
                    loss = criterion(rp, y_ret, cl, y_cls)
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

            model.eval()
            vls = []
            with torch.no_grad():
                for x_seq, y_ret, y_cls in val_loader:
                    x_seq = x_seq.to(DEVICE)
                    y_ret = y_ret.to(DEVICE)
                    y_cls = y_cls.to(DEVICE)
                    rp, cl = model(x_seq)
                    vls.append(criterion(rp, y_ret, cl, y_cls).item())
            vl = np.mean(vls)
            if vl < best_val:
                best_val = vl

            trial.report(vl, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        return best_val

    return objective


print("\nPart 1 loaded — models defined, utilities ready.")
print("Run Part 2 (dl_forecasting_part2.py) to execute training.")