"""dl_forecasting_part2.py  —  Stage 13  (Part 2 of 2)
Quantitative Renewable-Sector Forecasting Pipeline

Requires: dl_forecasting_part1.py (run first — defines all models/utils)

Part 2 covers:
  - Metrics  (RMSE, MAE, R², DA, IC, AUC)
  - Gradient-based feature attribution  (SHAP-equivalent for RNNs)
  - Purged walk-forward training loop   (per stock, per model)
  - Hidden-state feature augmentation  (stateful context)
  - Best model selection per stock     (composite IC + AUC score)
  - Loss curve plots
  - Walk-forward predicted vs actual   plots
  - Attribution heatmaps
  - Next-day combined ranking          output
  - Full report JSON                   save
"""

# ── import everything from Part 1 ────────────────────────────
# from forecasting.dl_forecasting_1 import *   # noqa: F401, F403
from dl_forecasting_1 import *
import json
# additional imports needed only in Part 2
import torch.nn.functional as F
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# 1.  METRICS
# ─────────────────────────────────────────────────────────────

def compute_metrics(
    act_ret:  np.ndarray,
    pred_ret: np.ndarray,
    act_dir:  np.ndarray,
    pred_prob: np.ndarray,
    label:    str = "",
) -> dict:
    """
    Full evaluation suite:
      Regression  : RMSE, MAE, R²
      Direction   : DA, IC (Spearman), IC t-stat
      Classification: Accuracy, AUC

    R² note: negative R² is common and meaningful in finance.
      R² = 0   → model as good as predicting the mean every day
      R² > 0   → model explains some variance (rare in daily returns)
      R² < 0   → model worse than predicting mean (overfit or noise)
    """
    rmse_  = float(np.sqrt(mean_squared_error(act_ret, pred_ret)))
    mae_   = float(mean_absolute_error(act_ret, pred_ret))
    r2_    = float(r2_score(act_ret, pred_ret))

    # Directional accuracy
    da_    = float(np.mean(np.sign(act_ret) == np.sign(pred_ret)))

    # Information Coefficient (Spearman rank correlation)
    ic_, ic_p_ = spearmanr(pred_ret, act_ret)
    ic_    = float(ic_)
    ic_p_  = float(ic_p_)

    # IC t-statistic: IC / SE(IC),  SE ≈ 1/√N
    n = len(act_ret)
    ic_tstat = ic_ * np.sqrt(n) / np.sqrt(1 - ic_**2 + 1e-9)

    # Classification
    pred_cls = (pred_prob >= 0.5).astype(int)
    acc_  = float(accuracy_score(act_dir, pred_cls))
    try:
        auc_ = float(roc_auc_score(act_dir, pred_prob))
    except ValueError:
        auc_ = 0.5

    metrics = {
        "rmse": round(rmse_, 6),
        "mae":  round(mae_,  6),
        "r2":   round(r2_,   4),
        "da":   round(da_,   4),
        "ic":   round(ic_,   4),
        "ic_pval":   round(ic_p_,    4),
        "ic_tstat":  round(ic_tstat, 3),
        "accuracy":  round(acc_,  4),
        "auc":       round(auc_,  4),
    }

    if label:
        print(
            f"    {label:6s}  RMSE={rmse_:.5f}  MAE={mae_:.5f}  "
            f"R²={r2_:+.3f}  DA={da_*100:.1f}%  "
            f"IC={ic_:.4f}(t={ic_tstat:.2f})  AUC={auc_:.3f}"
        )
    return metrics


# ─────────────────────────────────────────────────────────────
# 2.  GRADIENT-BASED FEATURE ATTRIBUTION
#     SHAP-equivalent for recurrent models
# ─────────────────────────────────────────────────────────────

def gradient_attribution(
    model:       nn.Module,
    X_sample:    np.ndarray,    # (seq_len, n_features) — one sequence
    feature_names: list[str],
) -> np.ndarray:
    """
    Integrated Gradients approximation for RNN/Transformer:

    Attributions = ∂(output) / ∂(input) × input

    Steps:
      1. Create a baseline (zeros — "no information" state)
      2. Interpolate 50 steps from baseline to actual input
      3. Average gradients across all steps
      4. Multiply by (input − baseline)

    Returns: attribution per feature (averaged over seq_len).
    This tells you: which feature dimension pushed the prediction
    most, in which direction.
    """
    model.eval()

    x_tensor   = torch.tensor(X_sample, dtype=torch.float32,
                               device=DEVICE).unsqueeze(0)  # (1, T, F)
    baseline   = torch.zeros_like(x_tensor)                 # (1, T, F)

    n_steps    = 50
    integrated = torch.zeros_like(x_tensor)

    for alpha in np.linspace(0, 1, n_steps):
        x_interp = baseline + alpha * (x_tensor - baseline)
        x_interp = x_interp.requires_grad_(True)

        with torch.amp.autocast(device_type=DEVICE.type,
                                enabled=(DEVICE.type == "cuda")):
            ret_pred, _ = model(x_interp)

        # Gradient of scalar output w.r.t. input
        ret_pred.sum().backward()
        integrated += x_interp.grad.detach()

    # Final attribution = avg_gradient × (input − baseline)
    attr = (integrated / n_steps) * (x_tensor - baseline)
    attr = attr.squeeze(0).abs().mean(dim=0).cpu().numpy()  # (F,) — per feature

    return attr   # shape: (n_features,)


@torch.no_grad()
def batch_gradient_attribution(
    model:         nn.Module,
    X_test:        np.ndarray,   # (T, F) — full test set
    seq_len:       int,
    feature_names: list[str],
    n_samples:     int = 50,     # use subset for speed
) -> np.ndarray:
    """
    Compute gradient attributions for n_samples random test sequences.
    Returns mean |attribution| per feature.
    """
    T = len(X_test) - seq_len
    if T <= 0:
        return np.zeros(len(feature_names))

    indices = np.random.choice(T, size=min(n_samples, T), replace=False)
    attrs   = []

    for idx in indices:
        x_seq = X_test[idx : idx + seq_len]   # (seq_len, F)
        try:
            attr = gradient_attribution(model, x_seq, feature_names)
            attrs.append(attr)
        except Exception:
            pass

    if not attrs:
        return np.zeros(len(feature_names))

    return np.array(attrs).mean(axis=0)   # mean |attr| per feature


# ─────────────────────────────────────────────────────────────
# 3.  PURGED WALK-FORWARD SPLIT GENERATOR
# ─────────────────────────────────────────────────────────────

def purged_wf_splits(n: int, n_train0: int, step: int, embargo: int):
    """
    Yields (train_indices, test_indices).
    Embargo = purge buffer between training end and test start.
    Train always grows (expanding window).
    """
    t = n_train0
    while t < n:
        test_end  = min(t + step, n)
        train_end = t - embargo
        if train_end > MIN_TRAIN and test_end > t:
            yield np.arange(0, train_end), np.arange(t, test_end)
        t = test_end


# ─────────────────────────────────────────────────────────────
# 4.  FIGURE HELPERS
# ─────────────────────────────────────────────────────────────

def plot_loss_curve(loss_history: list[dict], stock: str, model_name: str):
    epochs = [d["epoch"] for d in loss_history]
    train  = [d["train"] for d in loss_history]
    val    = [d["val"]   for d in loss_history]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(epochs, train, label="Train loss", color=COLORS[stock], lw=1.5)
    ax.plot(epochs, val,   label="Val loss",   color="red",          lw=1.5,
            linestyle="--")
    ax.set_title(
        f"Training Curve — {STOCK_FULL[stock]} [{model_name}]\n"
        f"Best val loss: {min(val):.5f}  |  Stopped at epoch {epochs[-1]}",
        fontweight="bold"
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Combined Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/loss_{stock}_{model_name}.png",
                dpi=150, bbox_inches="tight")
    plt.close()


def plot_walkforward(
    fc_df:      pd.DataFrame,
    stock:      str,
    model_name: str,
    metrics:    dict,
):
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
    fig.suptitle(
        f"Walk-Forward Results — {STOCK_FULL[stock]} [{model_name}]\n"
        f"R²={metrics['r2']:+.3f}  DA={metrics['da']*100:.1f}%  "
        f"IC={metrics['ic']:.4f}(t={metrics['ic_tstat']:.2f})  "
        f"AUC={metrics['auc']:.3f}",
        fontsize=12, fontweight="bold"
    )

    # Panel 1: return prediction vs actual
    ax = axes[0]
    ax.plot(fc_df.index, fc_df["actual_ret"] * 100,
            color="black", lw=0.8, alpha=0.7, label="Actual")
    ax.plot(fc_df.index, fc_df["pred_ret"] * 100,
            color=COLORS[stock], lw=1.2, alpha=0.85, label="Predicted")
    ax.axhline(0, color="gray", lw=0.6, linestyle="--")
    ax.set_ylabel("Log Return (%)")
    ax.set_title("Predicted vs Actual Return")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # Panel 2: UP probability with correct/wrong scatter
    ax2 = axes[1]
    ax2.plot(fc_df.index, fc_df["prob_up"],
             color=COLORS[stock], lw=0.8, alpha=0.6)
    ax2.axhline(0.5, color="black", lw=1.0, linestyle="--", label="0.5 threshold")
    correct = fc_df[fc_df["correct"]]
    wrong   = fc_df[~fc_df["correct"]]
    ax2.scatter(correct.index, correct["prob_up"],
                color="green", s=6, alpha=0.5, label="Correct")
    ax2.scatter(wrong.index,   wrong["prob_up"],
                color="red",   s=6, alpha=0.3, label="Wrong")
    ax2.set_ylabel("P(UP)")
    ax2.set_title("Direction Probability")
    ax2.legend(fontsize=8, ncol=3)
    ax2.grid(alpha=0.3)

    # Panel 3: cumulative return (strategy vs buy-and-hold)
    ax3 = axes[2]
    sign_pred  = np.sign(fc_df["pred_ret"])
    strat_ret  = fc_df["actual_ret"] * sign_pred
    cum_strat  = (1 + strat_ret).cumprod()
    cum_bah    = (1 + fc_df["actual_ret"]).cumprod()
    ax3.plot(fc_df.index, cum_strat, color=COLORS[stock], lw=1.5,
             label="Strategy (predicted direction)")
    ax3.plot(fc_df.index, cum_bah,   color="gray", lw=1.0, linestyle="--",
             label="Buy-and-Hold")
    ax3.axhline(1.0, color="black", lw=0.6, linestyle=":")
    ax3.set_ylabel("Cumulative Return")
    ax3.set_title("Cumulative Return: Strategy vs Buy-and-Hold")
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/walkforward_{stock}_{model_name}.png",
                dpi=150, bbox_inches="tight")
    plt.close()


def plot_attribution(
    attr_vals:     np.ndarray,
    feature_names: list[str],
    stock:         str,
    model_name:    str,
):
    """Horizontal bar chart of gradient attribution per feature."""
    # Shorten feature names for display
    short_names = [f.replace(f"{stock}_", "") for f in feature_names]

    sorted_idx = np.argsort(attr_vals)[::-1][:20]   # top 20
    vals  = attr_vals[sorted_idx]
    names = [short_names[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(10, max(4, len(vals) * 0.35)))
    bar_colors = [COLORS[stock]] * len(vals)
    ax.barh(names, vals, color=bar_colors, alpha=0.8)
    ax.set_title(
        f"Gradient Attribution — {STOCK_FULL[stock]} [{model_name}]\n"
        f"Mean |∂output/∂input × input|  (higher = more influence)",
        fontweight="bold"
    )
    ax.set_xlabel("Mean |Attribution|")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/attribution_{stock}_{model_name}.png",
                dpi=150, bbox_inches="tight")
    plt.close()


def plot_model_comparison(compare_rows: list[dict]):
    """Bar chart comparing IC and AUC across models and stocks."""
    df_c = pd.DataFrame(compare_rows)
    stocks_in = df_c["stock"].unique()
    models_in = ["LSTM", "GRU", "TFT"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Deep Learning Model Comparison — IC and AUC",
                 fontsize=13, fontweight="bold")

    x   = np.arange(len(stocks_in))
    w   = 0.25
    pal = {"LSTM": "#2196F3", "GRU": "#FF9800", "TFT": "#4CAF50"}

    for ax, metric, title, baseline in zip(
        axes,
        ["ic",  "auc"],
        ["Information Coefficient (IC)\nhigher = better signal quality",
         "ROC-AUC — Direction\nhigher = better, 0.5 = random"],
        [0.0, 0.5],
    ):
        for j, m in enumerate(models_in):
            vals = [
                df_c[df_c["stock"] == s][f"{m.lower()}_{metric}"].values[0]
                if f"{m.lower()}_{metric}" in df_c.columns
                and len(df_c[df_c["stock"] == s]) > 0
                else 0
                for s in stocks_in
            ]
            ax.bar(x + j * w, vals, w, label=m,
                   color=pal[m], alpha=0.8)

        ax.axhline(baseline, color="red", lw=1.2, linestyle="--",
                   label="Random baseline")
        ax.set_xticks(x + w)
        ax.set_xticklabels(
            [STOCK_FULL.get(s, s) for s in stocks_in], rotation=20
        )
        ax.set_title(title)
        ax.set_ylabel(metric.upper())
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/model_comparison.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: model_comparison.png")


def plot_ranking(ranking_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5))
    colors  = [
        "#4CAF50" if v > 0 else "#F44336"
        for v in ranking_df["pred_ret_pct"]
    ]
    bars = ax.bar(
        ranking_df["stock_name"], ranking_df["pred_ret_pct"],
        color=colors, alpha=0.85
    )
    ax.axhline(0, color="black", lw=1.0)
    for bar, row in zip(bars, ranking_df.itertuples()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005 * np.sign(bar.get_height() + 1e-9),
            f"Rank {row.rank}\n{row.best_model}",
            ha="center", va="bottom", fontsize=8
        )
    ax.set_title(
        "DL Next-Day Return Forecast Ranking\n"
        "Green = UP | Red = DOWN | Label = rank & best model",
        fontweight="bold"
    )
    ax.set_ylabel("Predicted Return (%)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/dl_ranking.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: dl_ranking.png")


# ─────────────────────────────────────────────────────────────
# 5.  MAIN LOOP — PER STOCK
# ─────────────────────────────────────────────────────────────

MODEL_NAMES  = ["LSTM", "GRU", "TFT"]
all_fc       = {}       # stock → best model forecast df
compare_rows = []       # for comparison chart

for stock in STOCKS:

    print(f"\n{'═'*62}")
    print(f"  STOCK: {STOCK_FULL[stock].upper()}")
    print(f"{'═'*62}")

    # ── Build full feature matrix ──────────────────────────────
    full_df = build_feature_matrix(stock)

    target_ret = f"{stock}_target_return"
    target_dir = f"{stock}_target_direction"
    with open(
        "data/processed/selected_features.json",
        "r"
    ) as f:
        selected_feature_dict = json.load(f)

    feat_cols = selected_feature_dict[stock]
    missing = [
        c for c in feat_cols
        if c not in full_df.columns
    ]

    if missing:
        print("\nMissing features:")
        print(missing)

    feat_cols = [
        c for c in feat_cols
        if c in full_df.columns
    ]

    print(
        f"Using {len(feat_cols)} selected features "
        f"for {stock.upper()}"
    )

    keep = feat_cols + [target_ret, target_dir]
    # Fix inf values before scaling
    clean = (
        full_df[keep]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    # Debug
    inf_count = np.isinf(clean[feat_cols].values).sum()
    nan_count = np.isnan(clean[feat_cols].values).sum()

    # print(f"Inf count after cleaning : {inf_count}")
    # print(f"NaN count after cleaning : {nan_count}")

    if len(clean) < MIN_TRAIN + 80:
        print(f"  Only {len(clean)} rows — skipping {stock}.")
        continue

    n        = len(clean)
    n_train0 = max(MIN_TRAIN, int(n * TRAIN_RATIO))

    # Standardise features (fit on training only)
    scaler   = StandardScaler()
    X_all    = scaler.fit_transform(
        clean[feat_cols].iloc[:n_train0]
    )
    # Transform entire dataset with training scaler
    bad_cols = []

    for col in feat_cols:
        if np.isinf(full_df[col]).any():
            bad_cols.append(col)

    if bad_cols:
        print("\nColumns containing INF:")
        for c in bad_cols:
            print(c)
    X_full   = scaler.transform(clean[feat_cols].values)

    y_ret_all = clean[target_ret].values.astype(np.float32)
    y_dir_all = clean[target_dir].values.astype(np.int64)
    dates_all = clean.index

    input_dim  = X_full.shape[1]
    feat_names = feat_cols

    # Validation split inside training set (last 15%)
    val_cut = int(n_train0 * 0.85)

    X_tr,  y_ret_tr,  y_dir_tr  = (X_full[:val_cut],
                                    y_ret_all[:val_cut],
                                    y_dir_all[:val_cut])
    X_val, y_ret_val, y_dir_val = (X_full[val_cut:n_train0],
                                   y_ret_all[val_cut:n_train0],
                                   y_dir_all[val_cut:n_train0])

    # ── Per-model storage ─────────────────────────────────────
    stock_results = {}   # model_name → metrics + forecast df

    # Hidden-state tensor (starts as zeros, updated after each WF fold)
    # Shape: (T, hidden_dim) — we don't know hidden_dim until after tuning
    hidden_states_full = None
    hidden_dim_used    = None

    for model_name in MODEL_NAMES:

        print(f"\n  [{model_name}] Optuna tuning ({N_OPTUNA_TRIALS} trials) ...")

        # ── Bayesian tuning ────────────────────────────────────
        objective = make_optuna_objective(
            model_name, X_tr, y_ret_tr, y_dir_tr,
            X_val, y_ret_val, y_dir_val, input_dim
        )

        # MedianPruner stops bad trials early
        sampler = optuna.samplers.TPESampler(seed=GLOBAL_SEED)
        pruner  = optuna.pruners.MedianPruner(n_warmup_steps=5)
        study   = optuna.create_study(
            direction="minimize", sampler=sampler, pruner=pruner
        )
        study.optimize(objective, n_trials=N_OPTUNA_TRIALS,
                       show_progress_bar=False)

        best_p   = study.best_params
        seq_len  = best_p.pop("seq_len")   # extract seq_len from params

        print(
            f"  Best: seq_len={seq_len}  "
            + "  ".join(f"{k}={v}" for k, v in best_p.items())
        )

        # ── Walk-forward forecasting ───────────────────────────
        print(f"  Walk-forward ...")

        preds_ret_wf  = []
        preds_prob_wf = []
        acts_ret_wf   = []
        acts_dir_wf   = []
        wf_dates_wf   = []

        # For stateful hidden features: accumulate after each fold
        # We keep a running array of last-hidden per timestep
        hidden_acc    = np.zeros((n, best_p.get("hidden_dim", 128)))

        last_model    = None
        last_loss_hist = []
        fold_count    = 0

        splits = list(purged_wf_splits(
            n, n_train0, RETRAIN_STEP, EMBARGO_DAYS
        ))

        for train_idx, test_idx in splits:

            # Augment features with hidden states from previous folds
            # (zeros for first fold — no prior hidden state available)
            hs_train =  None
            hs_test  =  None

            Xt = X_full[train_idx]
            yt_ret = y_ret_all[train_idx]
            yt_dir = y_dir_all[train_idx]

            # Validation slice within this fold's training data
            vcut = int(len(Xt) * 0.85)
            Xv   = Xt[vcut:]
            yv_r = yt_ret[vcut:]
            yv_d = yt_dir[vcut:]
            Xt   = Xt[:vcut]
            yt_ret = yt_ret[:vcut]
            yt_dir = yt_dir[:vcut]

            hs_v =  None
            hs_t =  None

            # Re-instantiate model each fold for clean weights
            seed_everything(GLOBAL_SEED + fold_count)
            model = make_model(model_name, input_dim, best_p)

            model, loss_hist = train_model(
                model, Xt, yt_ret, yt_dir, Xv, yv_r, yv_d,
                seq_len, hs_t, hs_v
            )

            # Keep last fold's model for attribution + final prediction
            last_model     = deepcopy(model)
            last_loss_hist = loss_hist

            # Predict test fold
            hs_test_aug = hs_test if fold_count > 0 else None
            test_ds  = SequenceDataset(
                X_full[test_idx], y_ret_all[test_idx],
                y_dir_all[test_idx], seq_len, hs_test_aug
            )
            if len(test_ds) == 0:
                fold_count += 1
                continue
            test_ldr = DataLoader(test_ds, batch_size=BATCH_SIZE,
                                  shuffle=False, num_workers=0)

            p_ret, p_prob, a_ret, a_dir = evaluate(model, test_ldr)

            preds_ret_wf.extend(p_ret.tolist())
            preds_prob_wf.extend(p_prob.tolist())
            acts_ret_wf.extend(a_ret.tolist())
            acts_dir_wf.extend(a_dir.tolist())

            # Map predictions back to correct time positions
            # (seq_len offset because first seq_len rows can't be predicted)
            valid_test = test_idx[seq_len:]
            for k, idx in enumerate(valid_test[:len(p_ret)]):
                wf_dates_wf.append(dates_all[idx])

            # ── Collect hidden states for next fold ───────────
            # Forward pass entire fold with return_hidden=True
            # model.eval()
            # with torch.no_grad():
            #     try:
            #         all_seq_ds = SequenceDataset(
            #             X_full[test_idx], y_ret_all[test_idx],
            #             y_dir_all[test_idx], seq_len, hs_test_aug
            #         )
            #         all_seq_ldr = DataLoader(
            #             all_seq_ds, batch_size=BATCH_SIZE,
            #             shuffle=False, num_workers=0
            #         )
            #         batch_hidden = []
            #         for x_seq, _, _ in all_seq_ldr:
            #             x_seq = x_seq.to(DEVICE)
            #             with torch.amp.autocast(
            #                 device_type=DEVICE.type,
            #                 enabled=(DEVICE.type == "cuda")
            #             ):
            #                 _, _, h = model(x_seq, return_hidden=True)
            #             batch_hidden.append(h.cpu().numpy())

            #         if batch_hidden:
            #             all_h = np.concatenate(batch_hidden, axis=0)
            #             h_dim = all_h.shape[1]
            #             if hidden_acc.shape[1] != h_dim:
            #                 hidden_acc = np.zeros((n, h_dim))
            #             # Fill hidden_acc at test positions
            #             for k, idx in enumerate(
            #                 test_idx[seq_len:seq_len + len(all_h)]
            #             ):
            #                 hidden_acc[idx] = all_h[k]

            #     except Exception:
            #         pass   # hidden state collection is best-effort

            fold_count += 1

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

        if not acts_ret_wf:
            print(f"  No walk-forward predictions. Skipping {model_name}.")
            continue

        # ── Evaluate ──────────────────────────────────────────
        act_r  = np.array(acts_ret_wf)
        act_d  = np.array(acts_dir_wf)
        pred_r = np.array(preds_ret_wf)
        pred_p = np.array(preds_prob_wf)

        # Align lengths (sequence offset may cause mismatch)
        min_len = min(len(act_r), len(pred_r), len(wf_dates_wf))
        act_r  = act_r[:min_len]
        act_d  = act_d[:min_len]
        pred_r = pred_r[:min_len]
        pred_p = pred_p[:min_len]
        wf_dates_wf = wf_dates_wf[:min_len]

        print(f"  Metrics:")
        m = compute_metrics(act_r, pred_r, act_d, pred_p, label=model_name)

        # ── Build forecast DataFrame ───────────────────────────
        fc_df = pd.DataFrame({
            "actual_ret":  act_r,
            "pred_ret":    pred_r,
            "prob_up":     pred_p,
            "actual_dir":  ["UP" if v == 1 else "DOWN" for v in act_d],
            "pred_dir":    ["UP" if v >= 0.5 else "DOWN" for v in pred_p],
            "correct":     [
                (p >= 0.5) == (v == 1)
                for p, v in zip(pred_p, act_d)
            ],
        }, index=pd.DatetimeIndex(wf_dates_wf))

        stock_results[model_name] = {"metrics": m, "fc_df": fc_df}

        # ── Loss curve plot ────────────────────────────────────
        if last_loss_hist:
            plot_loss_curve(last_loss_hist, stock, model_name)

        # ── Walk-forward plot ──────────────────────────────────
        plot_walkforward(fc_df, stock, model_name, m)

        # ── Gradient attribution ───────────────────────────────
        if last_model is not None:
            print(f"  Computing gradient attribution ...")
            X_test_attr = X_full[n_train0:]
            attr_vals   = batch_gradient_attribution(
                last_model, X_test_attr, seq_len, feat_names
            )
            plot_attribution(attr_vals, feat_names, stock, model_name)

            # Store top-5 attributed features in report
            top5_idx = np.argsort(attr_vals)[::-1][:5]
            m["top5_attributed_features"] = [
                feat_names[i] for i in top5_idx
            ]

        compare_rows.append({
            "stock":          stock,
            f"lstm_ic":       stock_results.get("LSTM", {}).get("metrics", {}).get("ic",  0),
            f"gru_ic":        stock_results.get("GRU",  {}).get("metrics", {}).get("ic",  0),
            f"tft_ic":        stock_results.get("TFT",  {}).get("metrics", {}).get("ic",  0),
            f"lstm_auc":      stock_results.get("LSTM", {}).get("metrics", {}).get("auc", 0.5),
            f"gru_auc":       stock_results.get("GRU",  {}).get("metrics", {}).get("auc", 0.5),
            f"tft_auc":       stock_results.get("TFT",  {}).get("metrics", {}).get("auc", 0.5),
        })

    if not stock_results:
        continue

    # ── Pick best model for this stock ────────────────────────
    def composite(mn):
        mm = stock_results[mn]["metrics"]
        return 0.5 * max(mm["ic"], 0) + 0.5 * mm["auc"]

    available     = [m for m in MODEL_NAMES if m in stock_results]
    best_model_nm = max(available, key=composite)
    best_fc       = stock_results[best_model_nm]["fc_df"]
    best_metrics  = stock_results[best_model_nm]["metrics"]

    print(
        f"\n  Best model: {best_model_nm}  "
        f"IC={best_metrics['ic']:.4f}  R²={best_metrics['r2']:+.3f}  "
        f"AUC={best_metrics['auc']:.3f}"
    )

    # Save best model forecasts
    best_fc.to_csv(f"{DL_FORECAST_DIR}/{stock}_dl_forecasts.csv")
    all_fc[stock] = {"df": best_fc, "model": best_model_nm,
                     "metrics": best_metrics}

    report["stocks"][stock] = {
        "best_model": best_model_nm,
        "all_model_metrics": {
            mn: stock_results[mn]["metrics"]
            for mn in available
        },
    }
    report["best_models"][stock] = best_model_nm


# ─────────────────────────────────────────────────────────────
# 6.  MODEL COMPARISON CHART
# ─────────────────────────────────────────────────────────────

if compare_rows:
    # De-duplicate: keep last row per stock (after all models done)
    seen  = {}
    for row in compare_rows:
        seen[row["stock"]] = row
    plot_model_comparison(list(seen.values()))


# ─────────────────────────────────────────────────────────────
# 7.  NEXT-DAY RANKING — COMBINED DL OUTPUT
# ─────────────────────────────────────────────────────────────

print(f"\n{'═'*62}")
print("  NEXT-DAY FORECAST RANKING")
print(f"{'═'*62}")

ranking_rows = []
for stock in STOCKS:
    if stock not in all_fc:
        continue
    entry  = all_fc[stock]
    fc_df  = entry["df"]
    bm     = entry["model"]
    mm     = entry["metrics"]
    last   = fc_df.iloc[-1]

    ranking_rows.append({
        "stock":      stock,
        "stock_name": STOCK_FULL[stock],
        "best_model": bm,
        "pred_ret_pct":  round(float(last["pred_ret"]) * 100, 4),
        "prob_up":       round(float(last["prob_up"]), 4),
        "direction":     last["pred_dir"],
        "r2":            round(mm["r2"],  4),
        "ic":            round(mm["ic"],  4),
        "ic_tstat":      round(mm["ic_tstat"], 3),
        "auc":           round(mm["auc"], 4),
        "da_pct":        round(mm["da"] * 100, 2),
    })

ranking_rows.sort(key=lambda x: x["pred_ret_pct"], reverse=True)
for i, r in enumerate(ranking_rows):
    r["rank"] = i + 1

ranking_df = pd.DataFrame(ranking_rows)

if not ranking_df.empty:
    ranking_df.to_csv(
        f"{DL_FORECAST_DIR}/combined_dl_ranking.csv", index=False
    )

    print(
        f"\n  {'Rk':>3}  {'Stock':12s}  {'Mdl':5s}  "
        f"{'Ret%':>8s}  {'P(UP)':>6s}  {'Dir':>5s}  "
        f"{'R²':>6s}  {'IC':>7s}  {'t':>5s}  {'AUC':>6s}"
    )
    for _, row in ranking_df.iterrows():
        print(
            f"  {row['rank']:>3}  {row['stock_name']:12s}  "
            f"{row['best_model']:5s}  "
            f"{row['pred_ret_pct']:>+8.4f}  "
            f"{row['prob_up']:>6.4f}  {row['direction']:>5s}  "
            f"{row['r2']:>+6.3f}  {row['ic']:>7.4f}  "
            f"{row['ic_tstat']:>5.2f}  {row['auc']:>6.3f}"
        )

    plot_ranking(ranking_df)


# ─────────────────────────────────────────────────────────────
# 8.  SAVE REPORT
# ─────────────────────────────────────────────────────────────

report["ranking"] = ranking_df.to_dict(orient="records") if not ranking_df.empty else []

with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'═'*62}")
print(f"  Report   → {REPORT_PATH}")
print(f"  Forecasts → {DL_FORECAST_DIR}/")
print(f"  Figures  → {FIG_DIR}/")
print(f"{'═'*62}")
print("\nDL Forecasting (Stage 13) completed successfully.")