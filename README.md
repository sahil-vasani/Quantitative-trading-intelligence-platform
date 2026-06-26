# Quantitative Trading Intelligence Platform

> A full-stack, institutional-grade quantitative research and automated paper trading system targeting India's NSE renewable-energy sector (Tata Power, NTPC, NHPC, SJVN, JSW Energy, Suzlon).

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Pipeline Stages](#pipeline-stages)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
  - [Full Daily Pipeline](#full-daily-pipeline)
  - [Paper Trading Only](#paper-trading-only)
  - [Interactive Dashboard](#interactive-dashboard)
  - [Replaying a Historical Date](#replaying-a-historical-date)
- [Modules](#modules)
  - [Data Layer](#data-layer)
  - [Exploratory Data Analysis](#exploratory-data-analysis)
  - [Statistical Analysis & Econometrics](#statistical-analysis--econometrics)
  - [Forecasting Suite](#forecasting-suite)
  - [Trading Logic](#trading-logic)
  - [Portfolio & Risk](#portfolio--risk)
  - [Validation & Backtesting](#validation--backtesting)
  - [Execution — Paper Trading Engine](#execution--paper-trading-engine)
  - [Final System & Dashboard](#final-system--dashboard)
- [Data Directory](#data-directory)
- [Reports & Figures](#reports--figures)
- [Scheduling (Windows Task Scheduler)](#scheduling-windows-task-scheduler)
- [Tech Stack](#tech-stack)
- [Contributing](#contributing)
- [Disclaimer](#disclaimer)

---

## Overview

This platform implements a **23-stage quantitative research pipeline** that ingests live NSE market data, engineers features, runs multi-model forecasts (statistical, ML, and deep learning), generates alpha signals, constructs risk-adjusted portfolios, and executes those decisions in a fully automated paper trading engine — all orchestrated from a single command.

Key capabilities:

- **Multi-model forecasting** — ARIMA-GARCH, XGBoost, LightGBM, LSTM, GRU, and Temporal Fusion Transformer (TFT) models, combined via a stacked ensemble.
- **Econometric analysis** — Engle-Granger cointegration, Kalman-filter dynamic hedge ratios, regime detection via HMM and CUSUM.
- **Statistical arbitrage** — Z-score signal generation on cointegrated pairs with rolling Kalman-filtered hedge ratios.
- **Advanced evaluation** — Bootstrap Sharpe CI, CPCV cross-validation, concept drift detection, regime-conditional performance attribution.
- **Paper trading engine** — SQLite-backed, fully automated order lifecycle (entry, exit, mark-to-market, daily HTML report), with Windows Task Scheduler integration for 15:45 IST post-market execution.
- **Interactive Streamlit dashboard** — All 22+ stage outputs surfaced in a single unified research report.

---

## Architecture

```
run_daily.py
    └─► daily_runner.py  (Stage 26 — Automation Engine)
            │
            ├── Research Pipeline (Stages 1–16)
            │       ├── collect_data.py          → yfinance → raw OHLCV
            │       ├── MergeDataset.py          → merged market dataset
            │       ├── preprocess.py            → cleaned + normalised data
            │       ├── feature_engineering.py   → 100+ engineered features
            │       ├── Ensemble_part1.py        → trains/scores all models
            │       ├── Ensemble_part2.py        → stacked ensemble + ranking
            │       └── signal_generation.py     → BUY/SELL/HOLD signals
            │
            └── Paper Trading Pipeline (Stages 24–27)
                    ├── TradeManager             → reads signals, sizes orders
                    ├── PortfolioStateEngine     → mark-to-market, P&L
                    ├── PaperTradingEngine       → order execution, ledger
                    └── generate_daily_report    → HTML report output
```

---

## Pipeline Stages

| Stage | Module | Description |
|-------|--------|-------------|
| 1 | `collect_data.py` | Live OHLCV data ingestion via yfinance |
| 2 | `MergeDataset.py` | Sector-wide dataset merge and alignment |
| 3 | `preprocess.py` | Cleaning, normalisation, outlier handling |
| 4 | `EDA.py` | Return distributions, ACF/PACF, PCA, drawdown analysis |
| 5 | `statistical_validation.py` | ADF, KPSS, Ljung-Box, normality tests |
| 6 | `feature_engineering.py` | RSI, MACD, Bollinger Bands, rolling moments, cross-asset lags |
| 7 | `feature_relationship.py` | Pearson, mutual information, Granger causality, VIF |
| 8 | `cointegration_and_mean_reversion.py` | Engle-Granger cointegration, Kalman hedge ratios, Z-score signals |
| 9 | `econometric_modeling.py` | ARIMA, GARCH, VAR/VECM, regime-switching models |
| 10 | `regime_detection.py` | HMM, CUSUM, and structural break detection (ruptures) |
| 11 | `econometric_forecasting.py` | ARIMA-GARCH rolling walk-forward forecasts |
| 12 | `ml_forecasting.py` | XGBoost, LightGBM with SHAP attribution + Optuna tuning |
| 13 | `dl_forecasting_1.py` | LSTM and GRU walk-forward forecasts with attribution maps |
| 14 | `dl_forecasting_2.py` | Temporal Fusion Transformer (TFT) forecasts |
| 15 | `Ensemble_part1.py` | Model scoring, reliability diagrams, uncertainty quantification |
| 16 | `Ensemble_part2.py` | Stacked ensemble, final cross-stock opportunity ranking |
| 17 | `opportunity_ranking.py` | Multi-factor alpha score ranking |
| 18 | `signal_generation.py` | BUY/SELL/HOLD signal generation with position sizing guidance |
| 19 | `statistical_arbitrage.py` | Pairs trading, stat-arb signal generation |
| 20 | `portfolio.py` | Mean-variance optimisation, Kelly sizing, Black-Litterman |
| 21 | `risk_modeling.py` | VaR, CVaR, stress testing, factor risk decomposition |
| 22 | `backtesting.py` | Full historical backtest with transaction cost sensitivity |
| 22b | `advance_evalution.py` | Bootstrap Sharpe, CPCV, rolling regime performance |
| 22c | `oos_drift_testing.py` | Out-of-sample concept drift and statistical robustness |
| 23 | `final_system.py` | Unified report + Streamlit dashboard |
| 24–27 | Paper Trading Engine | Order lifecycle, SQLite persistence, daily HTML reporting |

---

## Project Structure

```
Quantitative-trading-intelligence-platform/
│
├── run_daily.py                        # Single entry point — runs everything
│
├── requirements.txt                    # All pinned dependencies
│
├── src/
│   ├── data/
│   │   ├── collect_data.py             # Stage 1 — data ingestion
│   │   ├── MergeDataset.py             # Stage 2 — dataset merge
│   │   └── preprocess.py              # Stage 3 — preprocessing
│   │
│   ├── eda/
│   │   └── EDA.py                     # Stage 4 — exploratory analysis
│   │
│   ├── statistical_analysis/
│   │   ├── statistical_validation.py  # Stage 5 — hypothesis testing
│   │   └── feature_relationship.py    # Stage 7 — feature correlation analysis
│   │
│   ├── feature_engineering/
│   │   └── feature_engineering.py     # Stage 6 — feature construction
│   │
│   ├── econometrics/
│   │   ├── cointegration_and_mean_reversion.py
│   │   ├── econotmetric_modeling.py
│   │   └── regime_detection.py
│   │
│   ├── forecasting/
│   │   ├── econometric_forecasting.py # ARIMA-GARCH walk-forward
│   │   ├── ml_forecasting.py          # XGBoost / LightGBM + SHAP
│   │   ├── dl_forecasting_1.py        # LSTM / GRU
│   │   ├── dl_forecasting_2.py        # Temporal Fusion Transformer
│   │   ├── Ensemble_part1.py          # Model scoring & uncertainty
│   │   └── Ensemble_part2.py          # Stacked ensemble & ranking
│   │
│   ├── trading/
│   │   ├── opportunity_ranking.py     # Alpha scoring
│   │   ├── signal_generation.py       # BUY / SELL / HOLD signals
│   │   └── statistical_arbitrage.py   # Pairs / stat-arb signals
│   │
│   ├── portfolio/
│   │   ├── portfolio.py               # Portfolio optimisation
│   │   └── risk_modeling.py           # VaR, CVaR, factor risk
│   │
│   ├── validation/
│   │   ├── backtesting.py             # Historical backtest engine
│   │   ├── advance_evalution.py       # Bootstrap, CPCV evaluation
│   │   └── oos_drift_testing.py       # OOS drift & robustness tests
│   │
│   ├── final/
│   │   └── final_system.py            # Stage 23 — unified system
│   │
│   └── execution/
│       └── paper_trading/
│           ├── automation/
│           │   └── daily_runner.py    # Stage 26 — pipeline orchestrator
│           ├── core/
│           │   ├── order_types.py
│           │   ├── paper_engine.py    # Stage 27 — order execution
│           │   ├── portfolio_state.py # Stage 25 — MTM & P&L
│           │   └── trade_manager.py   # Stage 24 — signal → order
│           ├── dashboard/
│           │   └── paper_trading_tab.py
│           ├── reports/
│           │   └── daily_report.py    # HTML daily report generator
│           └── storage/
│               ├── db_manager.py      # SQLite initialisation
│               ├── portfolio_ledger.py
│               └── trade_ledger.py
│
├── data/
│   ├── processed/                     # Cleaned features and price data
│   ├── forecasts/                     # ARIMA-GARCH forecast CSVs
│   ├── ml_forecasts/                  # XGBoost / LightGBM forecast CSVs
│   ├── dl_forecasts/                  # LSTM / GRU / TFT forecast CSVs
│   ├── ensemble_forecasts/            # Stacked ensemble forecast CSVs
│   ├── backtest/                      # Equity curve outputs
│   ├── portfolio/                     # Portfolio weights and allocations
│   ├── metadata/                      # Data quality and pipeline reports
│   └── paper_trading.db               # SQLite paper trading database
│
├── reports/
│   ├── *.json                         # Stage-level JSON reports
│   ├── daily/                         # Per-day HTML trading reports
│   └── figures/                       # All generated charts and plots
│       ├── backtest/
│       ├── cointegration/
│       ├── dl_forecasting/
│       ├── eda/
│       ├── ensemble/
│       ├── evaluation/
│       ├── feature_analysis/
│       ├── forecasting/
│       └── ml_forecasting/
│
└── logs/
    └── daily_runner.log               # Execution log (appended daily)
```

---

## Prerequisites

- Python **3.11** (tested; 3.10+ should work)
- **pip** package manager
- Internet access for live data via `yfinance`
- *(Optional)* NVIDIA GPU + CUDA 12.1 for faster PyTorch deep learning training

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-org>/Quantitative-trading-intelligence-platform.git
cd Quantitative-trading-intelligence-platform

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) GPU support — replace cu121 with your CUDA version
pip install torch==2.5.1+cu121 --find-links https://download.pytorch.org/whl/torch_stable.html
```

---

## Usage

### Full Daily Pipeline

Runs all 23+ research stages (data → features → forecasts → signals → paper trading):

```bash
python run_daily.py
```

### Paper Trading Only

Skip research stages (1–16) and only update paper trading with existing signals:

```bash
python run_daily.py --no-research
```

### Interactive Dashboard

Launch the Streamlit dashboard with all stage outputs visualised:

```bash
streamlit run src/final/final_system.py
```

Open your browser at `http://localhost:8501`.

### Replaying a Historical Date

Override today's date for backtesting or replaying a prior trading day:

```bash
python run_daily.py --date 2026-06-14
```

---

## Modules

### Data Layer

| File | Purpose |
|------|---------|
| `collect_data.py` | Downloads OHLCV data for all 6 stocks via `yfinance`, writes to `data/processed/` |
| `MergeDataset.py` | Aligns multi-stock price series into a single wide-format DataFrame |
| `preprocess.py` | Handles missing values, outlier winsorisation, return computation, and normalisation |

### Exploratory Data Analysis

`EDA.py` generates 11 publication-quality charts covering return distributions, Q-Q plots, rolling correlations, rolling volatility, ACF/PACF, PCA variance decomposition, and drawdown analysis. All outputs are saved to `reports/figures/eda/`.

### Statistical Analysis & Econometrics

- **`statistical_validation.py`** — ADF, KPSS, Ljung-Box autocorrelation, Jarque-Bera normality, and ARCH-LM heteroskedasticity tests.
- **`feature_relationship.py`** — Pearson correlations, mutual information scores, Granger causality matrix, VIF multicollinearity checks, and feature-target scatter analysis.
- **`cointegration_and_mean_reversion.py`** — Engle-Granger pair testing, dynamic Kalman-filter hedge ratios, rolling Z-score mean-reversion signals, and full pair dashboards (NTPC/NHPC, Tata/JSW).
- **`econometric_modeling.py`** — ARIMA identification, GARCH volatility clustering, VAR/VECM impulse-response analysis.
- **`regime_detection.py`** — Hidden Markov Models for bull/bear/sideways regime classification, CUSUM structural break detection via `ruptures`.

### Forecasting Suite

| Model | File | Notes |
|-------|------|-------|
| ARIMA-GARCH | `econometric_forecasting.py` | Rolling walk-forward, AIC/BIC selection |
| XGBoost | `ml_forecasting.py` | Optuna hyperparameter search, SHAP attribution |
| LightGBM | `ml_forecasting.py` | Same pipeline as XGBoost |
| LSTM | `dl_forecasting_1.py` | Sequence-to-one, walk-forward retraining |
| GRU | `dl_forecasting_1.py` | Gated recurrent unit variant |
| TFT | `dl_forecasting_2.py` | Temporal Fusion Transformer with attention |
| Stacked Ensemble | `Ensemble_part1/2.py` | Meta-learner over all model forecasts |

All forecast outputs are saved per-stock as CSVs in the respective `data/*_forecasts/` directories, with combined cross-stock opportunity rankings.

### Trading Logic

- **`opportunity_ranking.py`** — Combines forecast signals, momentum, and risk factors into a unified alpha score ranked across all 6 stocks.
- **`signal_generation.py`** — Translates alpha scores into actionable BUY/SELL/HOLD signals with suggested position sizes.
- **`statistical_arbitrage.py`** — Pairs trading on cointegrated pairs, Z-score entry/exit thresholds, dollar-neutral portfolio construction.

### Portfolio & Risk

- **`portfolio.py`** — Mean-variance optimisation (Markowitz), Kelly criterion sizing, Black-Litterman views integration, next-day allocation weights.
- **`risk_modeling.py`** — Parametric and historical VaR/CVaR, Monte Carlo simulation, factor risk decomposition, stress test scenarios.

### Validation & Backtesting

- **`backtesting.py`** — Event-driven historical backtest with configurable transaction costs; outputs equity curves, Sharpe, Sortino, max drawdown.
- **`advance_evalution.py`** — Bootstrap confidence intervals for Sharpe ratio, Combinatorial Purged Cross-Validation (CPCV), rolling performance attribution, regime-conditional validation.
- **`oos_drift_testing.py`** — Out-of-sample concept drift detection, population stability index, statistical regime robustness scoring.

### Execution — Paper Trading Engine

The paper trading engine is a fully modular, SQLite-backed system:

| Component | Responsibility |
|-----------|----------------|
| `TradeManager` | Reads signal CSV → creates order objects |
| `PaperTradingEngine` | Executes orders, updates positions, writes to ledger |
| `PortfolioStateEngine` | Daily mark-to-market, unrealised/realised P&L |
| `DBManager` | SQLite schema initialisation and connection pooling |
| `TradeLedger` / `PortfolioLedger` | Persistent storage for all trades and snapshots |
| `DailyReportGenerator` | Produces per-day HTML performance reports to `reports/daily/` |

### Final System & Dashboard

`src/final/final_system.py` (Stage 23) aggregates all JSON reports and data artefacts from every preceding stage and exposes them through:

1. **Script mode** — `python final_system.py` → prints next-day trading decision + writes `reports/QUANT_RESEARCH_REPORT.html`
2. **Dashboard mode** — `streamlit run src/final/final_system.py` → full interactive multi-tab dashboard

---

## Data Directory

| Path | Contents |
|------|----------|
| `data/processed/merged_market_data.csv` | Aligned OHLCV for all 6 stocks |
| `data/processed/preprocessed_data.csv` | Cleaned, normalised returns |
| `data/processed/features_data.csv` | 100+ engineered features |
| `data/processed/selected_features.json` | Per-stock selected feature sets |
| `data/forecasts/` | ARIMA-GARCH rolling forecasts |
| `data/ml_forecasts/` | XGBoost / LightGBM forecasts |
| `data/dl_forecasts/` | LSTM / GRU / TFT forecasts |
| `data/ensemble_forecasts/` | Stacked ensemble forecasts |
| `data/backtest/equity_curves.csv` | Strategy equity curve |
| `data/portfolio/weights.csv` | Historical portfolio weights |
| `data/paper_trading.db` | SQLite paper trading database |
| `data/metadata/*.json` | Pipeline quality / audit reports |

> **Note:** Large data files (`features_data.csv`, `preprocessed_data.csv`, `paper_trading.db`, etc.) are excluded from version control via `.gitignore`. Generate them by running the pipeline.

---

## Reports & Figures

All stage-level JSON reports are written to `reports/`. Visual outputs are organised under `reports/figures/`:

| Subfolder | Contents |
|-----------|---------|
| `eda/` | Return distributions, rolling volatility, PCA, drawdown charts |
| `cointegration/` | Engle-Granger heatmap, Kalman hedge ratio, Z-score signal plots |
| `dl_forecasting/` | Walk-forward forecasts, training loss curves, attribution maps |
| `ensemble/` | Combined ranking, reliability diagrams, uncertainty bands |
| `evaluation/` | Bootstrap Sharpe distribution, CPCV, rolling performance, regime validation |
| `feature_analysis/` | Pearson/MI scores, Granger matrix, VIF plots, selected feature sets |
| `backtest/` | Performance dashboard, TC sensitivity, gross vs net return comparison |

---

## Scheduling (Windows Task Scheduler)

To automate daily execution at 15:45 IST (after NSE market close):

1. Open **Task Scheduler** → Create Basic Task
2. **Trigger:** Daily at 15:45
3. **Action:** Start a program
   - Program: `C:\...\Quantitative-trading-intelligence-platform\.venv\Scripts\python.exe`
   - Arguments: `run_daily.py`
   - Start in: `C:\...\Quantitative-trading-intelligence-platform\`

For research-only updates (re-run models without paper trading):
```
Arguments: run_daily.py --no-research
```

---

## Tech Stack

| Category | Libraries |
|----------|-----------|
| Data & APIs | `pandas`, `numpy`, `yfinance` |
| Scientific | `scipy`, `pykalman` |
| Econometrics | `statsmodels`, `arch`, `pmdarima`, `hmmlearn`, `ruptures` |
| Machine Learning | `scikit-learn`, `xgboost`, `lightgbm`, `shap`, `optuna` |
| Deep Learning | `torch` (PyTorch 2.5.1, CUDA optional) |
| Visualisation | `matplotlib`, `seaborn`, `plotly` |
| Dashboard | `streamlit` |
| Storage | SQLite (via Python `sqlite3`) |

---

## Contributing

1. Fork the repository and create a feature branch: `git checkout -b feature/your-feature`
2. Ensure all new pipeline stages follow the existing numbered stage pattern and write their outputs to `reports/` and `data/`.
3. Add or update the corresponding entry in the `RESEARCH_PIPELINE` list in `daily_runner.py` if the stage should run automatically.
4. Submit a pull request with a clear description of the change and any new dependencies added to `requirements.txt`.

---

## Disclaimer

This platform is built for **research and educational purposes only**. All trades executed are simulated paper trades with no real capital at risk. Nothing in this codebase constitutes financial advice. Past backtest performance does not guarantee future results. Always conduct your own due diligence before making any investment decisions.